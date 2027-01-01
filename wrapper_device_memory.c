/*
 * Device memory -- dma-buf only.
 *
 * The wrapper owns the CPU side of host-visible memory so that it can give the
 * application what the driver can not: VK_EXT_map_memory_placed (a mapping at an
 * address the application picks) and, on the cached heap, memory the CPU can
 * read at full speed.
 *
 *   vkAllocateMemory   host-visible type, no import / export structure
 *                      1. allocate a dma-buf from a dma-heap (or legacy ION)
 *                      2. import it into the driver (VK_EXT_external_memory_dma_buf)
 *                      3. remember dma-buf fd + driver handle in a hash table
 *   vkMapMemory*       the wrapper maps the fd itself: placed mappings with
 *                      MAP_FIXED, ordinary ones once per allocation (kept after
 *                      vkUnmapMemory and reused), never through the driver
 *   vkFlush / vkInvalidateMappedMemoryRanges
 *                      CPU cache maintenance on the range when the memory is
 *                      cached and not coherent (dc cvac / dc civac from EL0)
 *   vkFreeMemory       unmap, free the driver's import, close the fd
 *
 * Every other allocation -- device-local, a swapchain image, anything imported
 * or exported, an allocation the dma-buf route could not do -- is the driver's.
 * AHardwareBuffer and opaque-fd backed allocations no longer exist: a dma-buf is
 * the only backend.
 *
 * Locking: memory_mutex covers the hash table and the list, nothing else, and is
 * never held across a system call or a driver call. The CPU mapping of one
 * allocation has its own lock, so threads working on different allocations never
 * wait for each other.
 */

#include "wrapper_private.h"
#include "wrapper_config.h"
#include "wrapper_log.h"
#include "wrapper_entrypoints.h"
#include "util/os_file.h"
#include "vk_util.h"

#include <sys/mman.h>
#include <sys/ioctl.h>
#include <linux/dma-heap.h>
#include <fcntl.h>
#include <errno.h>
#include <time.h>
#include <unistd.h>

#define MEM_STAT_ADD(dev, field, n) \
   __atomic_fetch_add(&(dev)->memory_stats.field, (uint64_t)(n), __ATOMIC_RELAXED)

/* Diagnostics only: keep the largest value seen (no ordering needed). */
#define MEM_STAT_MAX(dev, field, v)                                              \
   do {                                                                          \
      uint64_t _new = (uint64_t)(v);                                             \
      uint64_t _old = __atomic_load_n(&(dev)->memory_stats.field, __ATOMIC_RELAXED); \
      while (_new > _old &&                                                      \
             !__atomic_compare_exchange_n(&(dev)->memory_stats.field, &_old, _new, \
                                          true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) \
         ;                                                                       \
   } while (0)

static int
safe_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;

   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

   return ret;
}

static int
dma_heap_alloc(int heap_fd, size_t size) {
   struct dma_heap_allocation_data alloc_data = {
      .len = size,
      .fd_flags = O_RDWR | O_CLOEXEC,
   };
   if (safe_ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &alloc_data) < 0)
      return -1;

   return alloc_data.fd;
}

/* ------------------------------------------------------------ legacy ION */

// https://cs.android.com/android/kernel/superproject/+/common-android-4.9:common/drivers/staging/android/uapi/ion.h
struct ion_allocation_data_1 {
	size_t len;
	size_t align;
	unsigned int heap_id_mask;
	unsigned int flags;
	__u32 handle;
};

struct ion_fd_data_1 {
	__u32 handle;
	int fd;
};

struct ion_handle_data_1 {
	__u32 handle;
};

#define ION_IOC_MAGIC       'I'
#define ION_IOC_ALLOC_1       _IOWR(ION_IOC_MAGIC, 0, struct ion_allocation_data_1)
#define ION_IOC_FREE_1        _IOWR(ION_IOC_MAGIC, 1, struct ion_handle_data_1)
#define ION_IOC_MAP_1         _IOWR(ION_IOC_MAGIC, 2, struct ion_fd_data_1)
#define ION_IOC_SHARE_1		   _IOWR(ION_IOC_MAGIC, 4, struct ion_fd_data_1)

// https://cs.android.com/android/kernel/superproject/+/common-android-4.14:common/drivers/staging/android/uapi/ion.h
struct ion_allocation_data_2 {
   __u64 len;
   __u32 heap_id_mask;
   __u32 flags;
   __u32 fd;
   __u32 unused;
};

struct ion_heap_query_2 {
	__u32 cnt; /* Total number of heaps to be copied */
	__u32 reserved0; /* align to 64bits */
	__u64 heaps; /* buffer to be populated */
	__u32 reserved1;
	__u32 reserved2;
};

#define ION_IOC_ALLOC_2       _IOWR(ION_IOC_MAGIC, 0, struct ion_allocation_data_2)
#define ION_IOC_HEAP_QUERY_2     _IOWR(ION_IOC_MAGIC, 8, struct ion_heap_query_2)

static int
ion_heap_alloc_2(int heap_fd, size_t size) {
   struct ion_allocation_data_2 alloc_data = {
      .len = size,
      /* ION_HEAP_SYSTEM | ION_SYSTEM_HEAP_ID (Qcom) */
      .heap_id_mask = (1U << 0) | (1U << 25),
      .flags = 0,
   };

   if (safe_ioctl(heap_fd, ION_IOC_ALLOC_2, &alloc_data) < 0) {
      alloc_data.heap_id_mask = 1U;
      if (safe_ioctl(heap_fd, ION_IOC_ALLOC_2, &alloc_data) < 0) {
         return -1;
      }
   }

   return alloc_data.fd;
}

static int
ion_heap_alloc(int heap_fd, size_t size) {
   static int ion_iface = 0;
   if (!ion_iface) {
      // See https://github.com/mirror/mesa/blob/e24dc5bd1e7fe6101bdc866fb16a15a8fcae1aae/src/freedreno/vulkan/tu_knl_kgsl.cc#L1789
      struct ion_handle_data_1 probe = { .handle = 0 };
      if (safe_ioctl(heap_fd, ION_IOC_FREE_1, &probe) >= 0 || errno != ENOTTY) {
         ion_iface = 1;
      } else {
         ion_iface = 2;
      }
      /* WRAPPER_LOG() stringifies its first argument, so the quoted "info"/"error"
       * this file used never matched a log level and these messages could not be
       * switched on. */
      WRAPPER_LOG(info, "Picking ion interface: %d", ion_iface);
   }

   if (ion_iface == 2) {
      return ion_heap_alloc_2(heap_fd, size);
   }

   // see https://github.com/mirror/mesa/blob/e24dc5bd1e7fe6101bdc866fb16a15a8fcae1aae/src/freedreno/vulkan/tu_knl_kgsl.cc#L122
   // bo_init_new_ion_legacy
   struct ion_allocation_data_1 alloc_data = {
      .len = size,
      .align = 0,
      .heap_id_mask = (1U << 0) | (1U << 25) /* QCom specific */,
      .flags = 0,
   };

   if (safe_ioctl(heap_fd, ION_IOC_ALLOC_1, &alloc_data) < 0) {
      alloc_data.align = 4096;
      alloc_data.heap_id_mask = 1U;
      if (safe_ioctl(heap_fd, ION_IOC_ALLOC_1, &alloc_data) < 0) {
         return -1;
      }
   }

   struct ion_fd_data_1 fd_data = {
      .handle = alloc_data.handle,
      .fd = -1,
   };
   if (safe_ioctl(heap_fd, ION_IOC_SHARE_1, &fd_data) < 0) {
      int saved_errno = errno;
      struct ion_handle_data_1 free_data = { .handle = alloc_data.handle };
      safe_ioctl(heap_fd, ION_IOC_FREE_1, &free_data);
      WRAPPER_LOG(error, "Failed to share handle, errno=%d", saved_errno);
      errno = saved_errno;
      return -1;
   }

   struct ion_handle_data_1 free_data = { .handle = alloc_data.handle };
   safe_ioctl(heap_fd, ION_IOC_FREE_1, &free_data);

   return fd_data.fd;
}

/* ------------------------------------------------------------- utilities */

static uint64_t
mem_now_us(void)
{
   struct timespec ts;

   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000u + (uint64_t)ts.tv_nsec / 1000u;
}

static size_t
mem_page_size(void)
{
   static size_t page;
   size_t p = __atomic_load_n(&page, __ATOMIC_RELAXED);

   if (!p) {
      long v = sysconf(_SC_PAGESIZE);
      p = v > 0 ? (size_t)v : 4096;
      __atomic_store_n(&page, p, __ATOMIC_RELAXED);
   }
   return p;
}

static size_t
mem_align_up(size_t value, size_t align)
{
   return (value + align - 1) & ~(align - 1);
}

/* Memory from the uncached slot comes from /dev/ion on a kernel without dma-heap. */
static int
mem_heap_alloc(const struct wrapper_physical_device *pdev, int slot, size_t size)
{
   const int heap = pdev->dma_heap_fd[slot];

   if (heap < 0)
      return -1;
   if (pdev->dma_heap_is_ion && slot == WRAPPER_DMA_HEAP_UNCACHED)
      return ion_heap_alloc(heap, size);
   return dma_heap_alloc(heap, size);
}

/* ------------------------------------------------- CPU cache maintenance */

#if defined(__aarch64__)

static size_t
mem_dcache_line(void)
{
   static size_t line;
   size_t l = __atomic_load_n(&line, __ATOMIC_RELAXED);

   if (!l) {
      uint64_t ctr;

      /* CTR_EL0.DminLine: log2 of the smallest data cache line, in words */
      __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
      l = (size_t)4 << ((ctr >> 16) & 0xf);
      __atomic_store_n(&line, l, __ATOMIC_RELAXED);
   }
   return l;
}

/* Write dirty lines back to memory: what the CPU wrote becomes visible to the GPU. */
static void
mem_cache_clean(const void *start, size_t len)
{
   const size_t line = mem_dcache_line();
   const uintptr_t end = (uintptr_t)start + len;
   uintptr_t p = (uintptr_t)start & ~(uintptr_t)(line - 1);

   for (; p < end; p += line)
      __asm__ volatile("dc cvac, %0" : : "r"(p) : "memory");
   __asm__ volatile("dsb sy" : : : "memory");
}

/* Write back and drop the lines: the next CPU read fetches what the GPU wrote.
 * (EL0 may not issue a plain invalidate, "dc ivac"; clean+invalidate is the
 * one EL0 can do and it only differs for lines the CPU left dirty.) */
static void
mem_cache_clean_invalidate(const void *start, size_t len)
{
   const size_t line = mem_dcache_line();
   const uintptr_t end = (uintptr_t)start + len;
   uintptr_t p = (uintptr_t)start & ~(uintptr_t)(line - 1);

   for (; p < end; p += line)
      __asm__ volatile("dc civac, %0" : : "r"(p) : "memory");
   __asm__ volatile("dsb sy" : : : "memory");
}

#else /* not arm64: nothing in the CPU caches the GPU could miss */

static void
mem_cache_clean(const void *start, size_t len)
{
   (void)start;
   (void)len;
   __sync_synchronize();
}

static void
mem_cache_clean_invalidate(const void *start, size_t len)
{
   mem_cache_clean(start, len);
}

#endif

/* ------------------------------------------------------ physical device */

bool
wrapper_memory_init_physical(struct wrapper_physical_device *pdevice)
{
   int *heap = pdevice->dma_heap_fd;

   for (int i = 0; i < WRAPPER_DMA_HEAP_COUNT; i++)
      heap[i] = -1;
   pdevice->dma_heap_is_ion = false;

   /* Write-combined CPU mapping: nothing to maintain, safe for every type. */
   heap[WRAPPER_DMA_HEAP_UNCACHED] = open("/dev/dma_heap/system-uncached", O_RDONLY | O_CLOEXEC);

   /* Cached CPU mapping: only ever used with the maintenance in this file. */
   if (WRAPPER_CONFIG_DMABUF_CACHED_HEAP)
      heap[WRAPPER_DMA_HEAP_CACHED] = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);

   if (heap[WRAPPER_DMA_HEAP_UNCACHED] < 0) {
      int ion = open("/dev/ion", O_RDONLY | O_CLOEXEC);

      if (ion >= 0) {
         heap[WRAPPER_DMA_HEAP_UNCACHED] = ion;
         pdevice->dma_heap_is_ion = true;   /* applies to the uncached slot only */
      }
   }

   WRAPPER_LOG(info, "dma-buf heaps: uncached=%s cached=%s",
               heap[WRAPPER_DMA_HEAP_UNCACHED] < 0 ? "none" :
               pdevice->dma_heap_is_ion ? "/dev/ion" : "system-uncached",
               heap[WRAPPER_DMA_HEAP_CACHED] < 0 ? "none" : "system");

   if (heap[WRAPPER_DMA_HEAP_UNCACHED] < 0) {
      /* Coherent types need the uncached mapping; without it there is nothing
       * the wrapper can safely back. */
      WRAPPER_LOG(info, "No uncached dma-buf heap: host-visible memory stays with the driver");
      return false;
   }

   if (!pdevice->base_supported_extensions.EXT_external_memory_dma_buf ||
       !pdevice->base_supported_extensions.KHR_external_memory_fd) {
      WRAPPER_LOG(info, "Driver can not import dma-bufs: host-visible memory stays with the driver");
      return false;
   }

   return true;
}

void
wrapper_memory_finish_physical(struct wrapper_physical_device *pdevice)
{
   for (int i = 0; i < WRAPPER_DMA_HEAP_COUNT; i++) {
      if (pdevice->dma_heap_fd[i] >= 0)
         close(pdevice->dma_heap_fd[i]);
      pdevice->dma_heap_fd[i] = -1;
   }
}

/* -------------------------------------------------------------- device */

bool
wrapper_memory_init_device(struct wrapper_device *device)
{
   const char *bypass = getenv(WRAPPER_ENV_BYPASS_SWAPCHAIN_PLACED);

   simple_mtx_init(&device->memory_mutex, mtx_plain);
   device->memory_table = _mesa_hash_table_u64_create(NULL);
   device->memory_count = 0;
   device->memory_bypass_wsi = bypass && atoi(bypass) != 0;
   return device->memory_table != NULL;
}

/* One record, found by the driver's handle. The mutex is held for the table
 * operation only. */
static struct wrapper_device_memory *
mem_lookup(struct wrapper_device *device, VkDeviceMemory handle)
{
   struct wrapper_device_memory *mem;

   /* Most calls come for memory the driver owns; skip the lock when the wrapper
    * has no allocation at all. A thread can only be asking about its own
    * allocation, which it made before it asks. */
   if (!device->memory_table || handle == VK_NULL_HANDLE ||
       __atomic_load_n(&device->memory_count, __ATOMIC_ACQUIRE) == 0)
      return NULL;

   simple_mtx_lock(&device->memory_mutex);
   mem = _mesa_hash_table_u64_search(device->memory_table, (uint64_t)handle);
   simple_mtx_unlock(&device->memory_mutex);
   MEM_STAT_ADD(device, lookups, 1);
   return mem;
}

/* vkFreeMemory: the record leaves the table and the list; the caller owns it. */
static struct wrapper_device_memory *
mem_take(struct wrapper_device *device, VkDeviceMemory handle)
{
   struct wrapper_device_memory *mem;

   if (!device->memory_table || handle == VK_NULL_HANDLE ||
       __atomic_load_n(&device->memory_count, __ATOMIC_ACQUIRE) == 0)
      return NULL;

   simple_mtx_lock(&device->memory_mutex);
   mem = _mesa_hash_table_u64_search(device->memory_table, (uint64_t)handle);
   if (mem) {
      _mesa_hash_table_u64_remove(device->memory_table, (uint64_t)handle);
      list_del(&mem->link);
      __atomic_store_n(&device->memory_count, device->memory_count - 1, __ATOMIC_RELEASE);
      device->memory_stats.live_bytes -= mem->alloc_size;
   }
   simple_mtx_unlock(&device->memory_mutex);
   return mem;
}

static void
mem_drop_mapping_locked(struct wrapper_device_memory *mem)
{
   if (mem->map_address) {
      munmap(mem->map_address, mem->map_size);
      mem->map_address = NULL;
   }
   mem->map_size = 0;
   mem->map_offset = 0;
   mem->map_placed = false;
}

/* The record is already out of the table. free_alloc is the allocator of the
 * vkFreeMemory call (NULL at device teardown: the allocation's own is used). */
static void
mem_release(struct wrapper_device *device, struct wrapper_device_memory *mem,
            const VkAllocationCallbacks *free_alloc, bool free_driver_memory)
{
   mem_drop_mapping_locked(mem);   /* freeing memory unmaps it */

   if (free_driver_memory && device->dispatch_handle != VK_NULL_HANDLE &&
       mem->dispatch_handle != VK_NULL_HANDLE)
      device->dispatch_table.FreeMemory(device->dispatch_handle, mem->dispatch_handle, free_alloc);

   if (mem->fd >= 0)
      close(mem->fd);

   simple_mtx_destroy(&mem->lock);
   /* the allocator the record was made with, as the allocation callbacks require */
   vk_free2(&device->vk.alloc, mem->alloc, mem);
}

static void
mem_log_summary(struct wrapper_device *device)
{
   const struct wrapper_memory_stats *s = &device->memory_stats;

   if (!WRAPPER_CONFIG_MEMORY_DIAG_LOG)
      return;
   if (!s->allocs && !s->passthrough && !s->fallbacks && !s->maps && !s->gpu_only)
      return;

   WRAPPER_LOG(info,
      "memory: dma-buf allocations %llu (%llu MiB, peak %llu MiB live), freed %llu, "
      "driver-direct host-visible %llu, dma-buf route failed %llu",
      (unsigned long long)s->allocs, (unsigned long long)(s->alloc_bytes >> 20),
      (unsigned long long)(s->peak_bytes >> 20), (unsigned long long)s->frees,
      (unsigned long long)s->passthrough, (unsigned long long)s->fallbacks);
   WRAPPER_LOG(info,
      "memory: allocate+import %llu us in total (dma-heap %llu us, driver import %llu us), "
      "slowest %llu us, %llu above %u us; %llu device-local-only allocations went straight to the driver",
      (unsigned long long)s->alloc_us, (unsigned long long)s->heap_us,
      (unsigned long long)s->import_us, (unsigned long long)s->slowest_us,
      (unsigned long long)s->slow_allocs, (unsigned)WRAPPER_CONFIG_MEMORY_SLOW_ALLOC_US,
      (unsigned long long)s->gpu_only);
   WRAPPER_LOG(info,
      "memory: maps %llu (%llu reused a kept mapping), unmaps %llu, "
      "flushes %llu (%llu KiB), invalidates %llu (%llu KiB), table lookups %llu",
      (unsigned long long)s->maps, (unsigned long long)s->map_reuse,
      (unsigned long long)s->unmaps,
      (unsigned long long)s->flushes, (unsigned long long)(s->flush_bytes >> 10),
      (unsigned long long)s->invalidates, (unsigned long long)(s->invalidate_bytes >> 10),
      (unsigned long long)s->lookups);
}

/* vkDestroyDevice. Memory the application leaked is freed here, before the
 * driver device goes. */
void
wrapper_device_memory_destroy_all(struct wrapper_device *device)
{
   if (!device->memory_table)
      return;

   for (;;) {
      struct wrapper_device_memory *mem = NULL;

      simple_mtx_lock(&device->memory_mutex);
      if (!list_is_empty(&device->device_memory_list)) {
         mem = list_first_entry(&device->device_memory_list,
                                struct wrapper_device_memory, link);
         _mesa_hash_table_u64_remove(device->memory_table, (uint64_t)mem->dispatch_handle);
         list_del(&mem->link);
         device->memory_count--;
         device->memory_stats.live_bytes -= mem->alloc_size;
      }
      simple_mtx_unlock(&device->memory_mutex);

      if (!mem)
         break;
      mem_release(device, mem, NULL, true);
   }

   mem_log_summary(device);

   _mesa_hash_table_u64_destroy(device->memory_table);
   device->memory_table = NULL;
   simple_mtx_destroy(&device->memory_mutex);
}


/* Removes the first struct of type `sType` from the pNext chain of `alloc_info`
 * (a private copy of the application's VkMemoryAllocateInfo).
 *
 * Taking the head off only changes the copy.  A struct further down the chain
 * can only be removed by editing a structure the application owns, and that edit
 * used to be permanent: an application that reuses one chain for several
 * allocations found the struct missing from the second call on.  So the edit is
 * reported back in *relink_prev / *relink_node (both NULL when nothing outside
 * `alloc_info` was touched) and the caller must undo it with
 * `relink_prev->pNext = relink_node` once the driver call is done. */
static inline void
unlink_memory_alloc_info_pnext(VkMemoryAllocateInfo *alloc_info, VkStructureType sType,
                               VkBaseOutStructure **relink_prev,
                               VkBaseOutStructure **relink_node)
{
   const VkBaseInStructure *head = (const VkBaseInStructure *)alloc_info->pNext;

   *relink_prev = NULL;
   *relink_node = NULL;

   if (head && head->sType == sType) {
      alloc_info->pNext = head->pNext;
      return;
   }

   VkBaseOutStructure *prev = NULL;
   vk_foreach_struct(s, (void *)alloc_info->pNext) {
      if (s->sType == sType) {
         if (prev) {
            *relink_prev = prev;
            *relink_node = s;
            prev->pNext = s->pNext;
         }
         return;
      }
      prev = s;
   }
}

/* ----------------------------------------------------- classification */

/* The heap a host-visible memory type is backed from, and whether the flush /
 * invalidate calls of the type have CPU caches to maintain. */
static bool
mem_classify(const struct wrapper_physical_device *pdev, uint32_t type_index,
             int *slot, bool *maintain)
{
   const VkMemoryPropertyFlags f = pdev->memory_properties.memoryTypes[type_index].propertyFlags;
   const bool coherent = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
   const bool cached = (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0;

   if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
      return false;

   /* Cached CPU memory the application has to flush / invalidate itself. A type
    * that claims to be coherent is only given a cached mapping when the switch
    * says the GPU snoops the CPU caches. */
   if (WRAPPER_CONFIG_DMABUF_CACHED_HEAP && cached &&
       pdev->dma_heap_fd[WRAPPER_DMA_HEAP_CACHED] >= 0 &&
       (!coherent || WRAPPER_CONFIG_DMABUF_CACHED_HEAP_FOR_COHERENT)) {
      *slot = WRAPPER_DMA_HEAP_CACHED;
      *maintain = !coherent;
      return true;
   }

   if (pdev->dma_heap_fd[WRAPPER_DMA_HEAP_UNCACHED] >= 0) {
      *slot = WRAPPER_DMA_HEAP_UNCACHED;
      *maintain = false;
      return true;
   }

   return false;
}

/* The driver memory type the dma-buf is imported as: the type the application
 * asked for whenever the driver accepts the buffer as that type (then the
 * allocation is exactly what the application's resources were sized for), the
 * closest type it does accept otherwise. */
static uint32_t
mem_pick_import_type(const struct wrapper_physical_device *pdev, uint32_t allowed_bits,
                     uint32_t requested)
{
   const VkPhysicalDeviceMemoryProperties *p = &pdev->memory_properties;
   const VkMemoryPropertyFlags want = p->memoryTypes[requested].propertyFlags;
   uint32_t best = UINT32_MAX;
   int best_score = -1;

   if (allowed_bits & (1u << requested))
      return requested;

   for (uint32_t i = 0; i < p->memoryTypeCount; i++) {
      const VkMemoryPropertyFlags f = p->memoryTypes[i].propertyFlags;
      int score = 0;

      if (!(allowed_bits & (1u << i)))
         continue;

      if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
         score += 16;
      if (!((f ^ want) & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
         score += 4;
      if (!((f ^ want) & VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
         score += 4;
      if (!((f ^ want) & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
         score += 2;

      if (score > best_score) {
         best_score = score;
         best = i;
      }
   }

   return best;
}

/* ------------------------------------------- memory types the application sees */

/* Mali has one memory, and the driver's first type is DEVICE_LOCAL |
 * HOST_VISIBLE | HOST_COHERENT.  Whoever asks for plain DEVICE_LOCAL memory (a
 * texture, a render target, a static buffer: DXVK, vkd3d and most engines do)
 * is handed that type, which the wrapper then has to back with a dma-buf
 * because it is host-visible -- a heap allocation plus an import into the
 * driver for every single image, each from a few to several hundred
 * milliseconds, and without the dedicated-allocation hint the driver uses to
 * place render targets.  Nothing ever maps those allocations.
 *
 * So the application is shown that type twice, in the order Vulkan requires
 * (a type whose properties are a subset of another's comes first):
 *
 *    driver type S             app type S      DEVICE_LOCAL            driver allocates
 *                              app type S + 1  DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
 *                                                                      dma-buf (this file)
 *    driver type S + 1 ...     app type S + 2 ...
 *
 * An application that wants to map memory asks for HOST_VISIBLE and finds the
 * second one; everything else finds the first.  The driver only ever sees its
 * own type indices: wrapper_AllocateMemory() maps back, and memoryTypeBits
 * the driver reports are mapped forward by wrapper_memory_bits_to_app(). */

/* The type that can be split: the first device-local type, and only if it is
 * exactly DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT.  Anything else (a
 * different device-local type in front, a cached type first, no free slot for
 * the twin) is left alone, so the order the driver chose is never disturbed. */
static bool
mem_split_candidate(const VkPhysicalDeviceMemoryProperties *p, uint32_t *src)
{
   const VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

   if (p->memoryTypeCount == 0 || p->memoryTypeCount >= VK_MAX_MEMORY_TYPES)
      return false;

   for (uint32_t i = 0; i < p->memoryTypeCount; i++) {
      const VkMemoryPropertyFlags f = p->memoryTypes[i].propertyFlags;

      if (f == want) {
         *src = i;
         return true;
      }
      if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
         return false;
   }
   return false;
}

void
wrapper_memory_plan_split(struct wrapper_physical_device *pdevice)
{
   VkPhysicalDeviceMemoryProperties p;
   uint32_t src = 0;

   pdevice->mem_split = false;
   pdevice->mem_split_src = 0;

   /* Without dma-buf backing nothing is wrapped and there is nothing to avoid. */
   if (!WRAPPER_CONFIG_MEMORY_SPLIT_DEVICE_LOCAL || !pdevice->emulate_map_placed)
      return;

   memset(&p, 0, sizeof(p));
   pdevice->dispatch_table.GetPhysicalDeviceMemoryProperties(pdevice->dispatch_handle, &p);
   if (!mem_split_candidate(&p, &src))
      return;

   pdevice->mem_split = true;
   pdevice->mem_split_src = src;
   WRAPPER_LOG(info, "Memory types: driver type %u is offered as DEVICE_LOCAL only (driver "
                     "allocates it) plus a host-visible twin (type %u, dma-buf); the driver has %u "
                     "types, the application sees %u",
               src, src + 1, p.memoryTypeCount, p.memoryTypeCount + 1);
}

void
wrapper_memory_app_properties(const struct wrapper_physical_device *pdevice,
                              VkPhysicalDeviceMemoryProperties *props)
{
   const uint32_t src = pdevice->mem_split_src;

   if (!pdevice->mem_split || src >= props->memoryTypeCount ||
       props->memoryTypeCount >= VK_MAX_MEMORY_TYPES)
      return;

   for (uint32_t i = props->memoryTypeCount; i > src + 1; i--)
      props->memoryTypes[i] = props->memoryTypes[i - 1];

   props->memoryTypes[src + 1] = props->memoryTypes[src];          /* the twin: as the driver said */
   props->memoryTypes[src].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   props->memoryTypeCount++;
}

uint32_t
wrapper_memory_bits_to_app(const struct wrapper_physical_device *pdevice, uint32_t driver_bits)
{
   const uint32_t src = pdevice->mem_split_src;
   uint32_t low, high;

   if (!pdevice->mem_split || src >= VK_MAX_MEMORY_TYPES - 1)
      return driver_bits;

   low = driver_bits & ((1u << src) - 1u);                 /* types in front of the split one */
   high = driver_bits >> (src + 1);                        /* types behind it */
   return low | ((driver_bits & (1u << src)) ? (3u << src) : 0u) | (high << (src + 2));
}

/* The driver's type for one the application named. *gpu_only is set for the
 * device-local-only half of the split type. An index the application could not
 * have been given stays out of the driver's range, and the driver refuses it. */
static uint32_t
mem_type_to_native(const struct wrapper_physical_device *pdevice, uint32_t app_index,
                   bool *gpu_only)
{
   const uint32_t src = pdevice->mem_split_src;

   *gpu_only = false;
   if (!pdevice->mem_split)
      return app_index;
   if (app_index == src) {
      *gpu_only = true;
      return src;
   }
   if (app_index == src + 1)
      return src;                                          /* the twin */
   if (app_index > src + 1)
      return app_index - 1;
   return app_index;
}

struct mem_request {
   int slot;                                       /* heap */
   bool maintain;                                  /* flush / invalidate need CPU cache work */
   bool host_visible;
   const VkMemoryDedicatedAllocateInfo *dedicated;
   VkExternalMemoryHandleTypeFlags dedicated_types; /* what the dedicated resource was created for */
};

/* Is this allocation one the wrapper backs with a dma-buf? */
static bool
mem_wanted(struct wrapper_device *device, const VkMemoryAllocateInfo *info,
           struct mem_request *rq)
{
   const struct wrapper_physical_device *pdev = device->physical;

   memset(rq, 0, sizeof(*rq));
   rq->slot = -1;

   if (info->memoryTypeIndex >= pdev->memory_properties.memoryTypeCount)
      return false;

   rq->host_visible =
      (pdev->memory_properties.memoryTypes[info->memoryTypeIndex].propertyFlags &
       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;

   if (!device->memory_wrap || !rq->host_visible || info->allocationSize == 0)
      return false;

   if (!mem_classify(pdev, info->memoryTypeIndex, &rq->slot, &rq->maintain))
      return false;

   /* Memory that is imported or exported is somebody else's business (the
    * swapchain's AHardwareBuffer images, shared resources, host pointers). */
   for (const VkBaseInStructure *s = info->pNext; s; s = s->pNext) {
      switch ((int)s->sType) {
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR:
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT:
      case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO:
      case VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID:
         return false;
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO:
         rq->dedicated = (const VkMemoryDedicatedAllocateInfo *)s;
         break;
      default:
         break;
      }
   }

   if (rq->dedicated) {
      const VkMemoryDedicatedAllocateInfo *ded = rq->dedicated;

      if (ded->image != VK_NULL_HANDLE) {
         struct wrapper_image *img = get_wrapper_image_from_handle(device, ded->image);

         if (img) {
            rq->dedicated_types |= img->handle_types;

            /* debugging switch (read once per device): leave swapchain
             * images to the driver */
            if (device->memory_bypass_wsi && img->is_wsi_image) {
               WRAPPER_LOG(info, "Leaving swapchain image memory to the driver");
               return false;
            }
         }
      }

      if (ded->buffer != VK_NULL_HANDLE) {
         struct wrapper_buffer *buf = get_wrapper_buffer_from_handle(device, ded->buffer);

         if (buf)
            rq->dedicated_types |= buf->handle_types;
      }

      /* created for another kind of external memory (an AHardwareBuffer image) */
      if (rq->dedicated_types && !(rq->dedicated_types & VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT))
         return false;
   }

   return true;
}


/* ------------------------------------------------------------ allocation */

static void
mem_note_alloc_failure(const char *what, int err)
{
   static bool once;

   if (__atomic_exchange_n(&once, true, __ATOMIC_RELAXED))
      return;
   WRAPPER_LOG(error, "dma-buf memory: %s failed (%d); host-visible memory goes to the driver "
                      "from now on whenever this happens", what, err);
}

/* Allocates a dma-buf, imports it into the driver and records both. Returns
 * VK_SUCCESS with *pMemory set, or an error. *fallback tells the caller whether
 * the driver can still be asked for the allocation itself (nothing of the
 * dma-buf route is left behind in either case). */
static VkResult
mem_allocate_dmabuf(struct wrapper_device *device, const VkMemoryAllocateInfo *pAllocateInfo,
                    const VkAllocationCallbacks *pAllocator, const struct mem_request *rq,
                    VkDeviceMemory *pMemory, bool *fallback)
{
   struct wrapper_physical_device *pdev = device->physical;
   VkMemoryFdPropertiesKHR fd_props = { .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR };
   VkMemoryAllocateInfo allocate_info = *pAllocateInfo;
   VkBaseOutStructure *relink_prev = NULL, *relink_node = NULL;
   VkImportMemoryFdInfoKHR import_info;
   struct wrapper_device_memory *mem;
   VkDeviceMemory handle = VK_NULL_HANDLE;
   const uint64_t t0 = mem_now_us();
   const size_t len = mem_align_up((size_t)pAllocateInfo->allocationSize, mem_page_size());
   uint64_t t_heap, t_import;
   VkResult result;
   uint32_t type, type_bits;
   int fd, import_fd;

   *fallback = true;

   fd = mem_heap_alloc(pdev, rq->slot, len);
   t_heap = mem_now_us();
   if (fd < 0) {
      mem_note_alloc_failure("dma-buf heap allocation", errno);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   /* What the driver accepts a dma-buf of this heap as does not depend on the
    * buffer: asked once per device and heap, not once per allocation. */
   type_bits = __atomic_load_n(&device->dmabuf_type_bits[rq->slot], __ATOMIC_RELAXED);
   if (!type_bits) {
      result = device->dispatch_table.GetMemoryFdPropertiesKHR(
         device->dispatch_handle, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fd_props);
      if (result != VK_SUCCESS || !fd_props.memoryTypeBits) {
         mem_note_alloc_failure("vkGetMemoryFdPropertiesKHR", (int)result);
         close(fd);
         return result != VK_SUCCESS ? result : VK_ERROR_INVALID_EXTERNAL_HANDLE;
      }
      type_bits = fd_props.memoryTypeBits;
      __atomic_store_n(&device->dmabuf_type_bits[rq->slot], type_bits, __ATOMIC_RELAXED);
   }

   type = mem_pick_import_type(pdev, type_bits, pAllocateInfo->memoryTypeIndex);
   if (type == UINT32_MAX) {
      mem_note_alloc_failure("no memory type accepts the dma-buf", (int)type_bits);
      close(fd);
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   }

   mem = vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*mem), 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!mem) {
      close(fd);
      *fallback = false;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   /* the driver takes ownership of this descriptor when the import succeeds */
   import_fd = os_dupfd_cloexec(fd);
   if (import_fd < 0) {
      mem_note_alloc_failure("dup of the dma-buf descriptor", errno);
      vk_free2(&device->vk.alloc, pAllocator, mem);
      close(fd);
      *fallback = false;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   /* A dedicated-allocation hint for a resource that was not created for
    * external memory, next to an import structure, crashes some mobile drivers
    * (and is invalid usage): the hint goes for this call. */
   if (rq->dedicated && rq->dedicated_types == 0)
      unlink_memory_alloc_info_pnext(&allocate_info,
                                     VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                                     &relink_prev, &relink_node);

   import_info = (VkImportMemoryFdInfoKHR) {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .pNext = allocate_info.pNext,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      .fd = import_fd,
   };
   allocate_info.pNext = &import_info;
   allocate_info.allocationSize = len;      /* the dma-buf is whole pages */
   allocate_info.memoryTypeIndex = type;

   result = device->dispatch_table.AllocateMemory(device->dispatch_handle, &allocate_info,
                                                  pAllocator, &handle);
   t_import = mem_now_us();

   /* the chain belongs to the application: back as it was */
   if (relink_prev)
      relink_prev->pNext = relink_node;

   if (result != VK_SUCCESS) {
      /* the descriptor stayed with us */
      close(import_fd);
      close(fd);
      vk_free2(&device->vk.alloc, pAllocator, mem);
      /* running out of memory is the answer; anything else the driver may still do plainly */
      *fallback = result != VK_ERROR_OUT_OF_DEVICE_MEMORY && result != VK_ERROR_OUT_OF_HOST_MEMORY;
      if (*fallback)
         mem_note_alloc_failure("import into the driver", (int)result);
      return result;
   }

   mem->device = device;
   mem->fd = fd;
   mem->dispatch_handle = handle;
   mem->alloc = pAllocator;
   mem->alloc_size = (size_t)pAllocateInfo->allocationSize;
   mem->cached = rq->slot == WRAPPER_DMA_HEAP_CACHED;
   mem->maintain = rq->maintain;
   mem->type_index = pAllocateInfo->memoryTypeIndex;
   simple_mtx_init(&mem->lock, mtx_plain);

   simple_mtx_lock(&device->memory_mutex);
   _mesa_hash_table_u64_insert(device->memory_table, (uint64_t)handle, mem);
   list_add(&mem->link, &device->device_memory_list);
   __atomic_store_n(&device->memory_count, device->memory_count + 1, __ATOMIC_RELEASE);
   device->memory_stats.live_bytes += mem->alloc_size;
   if (device->memory_stats.live_bytes > device->memory_stats.peak_bytes)
      device->memory_stats.peak_bytes = device->memory_stats.live_bytes;
   simple_mtx_unlock(&device->memory_mutex);

   {
      const uint64_t dt = mem_now_us() - t0;

      MEM_STAT_ADD(device, allocs, 1);
      MEM_STAT_ADD(device, alloc_bytes, mem->alloc_size);
      MEM_STAT_ADD(device, alloc_us, dt);
      MEM_STAT_ADD(device, heap_us, t_heap - t0);
      MEM_STAT_ADD(device, import_us, t_import - t_heap);
      MEM_STAT_MAX(device, slowest_us, dt);
      if (dt > WRAPPER_CONFIG_MEMORY_SLOW_ALLOC_US) {
         MEM_STAT_ADD(device, slow_allocs, 1);
         /* where the time went: the kernel's dma-heap, or the driver's import */
         if (WRAPPER_CONFIG_MEMORY_DIAG_LOG)
            WRAPPER_LOG(info, "memory: %zu B allocation took %llu us (dma-heap %llu us, "
                              "driver import %llu us; %s heap, type %u -> %u)",
                        (size_t)pAllocateInfo->allocationSize, (unsigned long long)dt,
                        (unsigned long long)(t_heap - t0), (unsigned long long)(t_import - t_heap),
                        mem->cached ? "cached" : "uncached", pAllocateInfo->memoryTypeIndex, type);
      }
   }

   *pMemory = handle;
   *fallback = false;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_AllocateMemory(VkDevice _device,
                       const VkMemoryAllocateInfo *pAllocateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkDeviceMemory *pMemory)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   const struct wrapper_physical_device *pdev = device->physical;
   VkMemoryAllocateInfo driver_info;
   bool gpu_only = false;
   struct mem_request rq;
   bool fallback = false;
   VkResult result;

   /* From here on the type index is the driver's own. */
   if (pdev->mem_split) {
      driver_info = *pAllocateInfo;
      driver_info.memoryTypeIndex =
         mem_type_to_native(pdev, pAllocateInfo->memoryTypeIndex, &gpu_only);
      pAllocateInfo = &driver_info;
   }

   /* The device-local-only type: nobody maps it, the driver allocates it as it
    * always did. This is the common case (images, render targets, static
    * buffers) and costs one table read. */
   if (gpu_only) {
      MEM_STAT_ADD(device, gpu_only, 1);
      return device->dispatch_table.AllocateMemory(device->dispatch_handle, pAllocateInfo,
                                                   pAllocator, pMemory);
   }

   if (!mem_wanted(device, pAllocateInfo, &rq)) {
      if (rq.host_visible)
         MEM_STAT_ADD(device, passthrough, 1);
      return device->dispatch_table.AllocateMemory(device->dispatch_handle, pAllocateInfo,
                                                   pAllocator, pMemory);
   }

   result = mem_allocate_dmabuf(device, pAllocateInfo, pAllocator, &rq, pMemory, &fallback);
   if (result == VK_SUCCESS || !fallback)
      return result;

   MEM_STAT_ADD(device, fallbacks, 1);
   return device->dispatch_table.AllocateMemory(device->dispatch_handle, pAllocateInfo,
                                                pAllocator, pMemory);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_FreeMemory(VkDevice _device, VkDeviceMemory _memory,
                   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   struct wrapper_device_memory *mem;

   if (_memory == VK_NULL_HANDLE)
      return;

   mem = mem_take(device, _memory);
   if (!mem) {
      device->dispatch_table.FreeMemory(device->dispatch_handle, _memory, pAllocator);
      return;
   }

   MEM_STAT_ADD(device, frees, 1);
   mem_release(device, mem, pAllocator, true);
}

/* -------------------------------------------------------- map / unmap */

/* `placed` is the address the application chose (VK_EXT_map_memory_placed), or
 * NULL. */
static VkResult
mem_map(struct wrapper_device *device, struct wrapper_device_memory *mem,
        VkDeviceSize offset, VkDeviceSize size, void *placed, void **ppData)
{
   const size_t page = mem_page_size();
   VkResult result = VK_SUCCESS;

   if (offset >= mem->alloc_size)
      return VK_ERROR_MEMORY_MAP_FAILED;
   if (size == VK_WHOLE_SIZE)
      size = mem->alloc_size - offset;
   else if (size == 0 || size > mem->alloc_size - offset)
      return VK_ERROR_MEMORY_MAP_FAILED;

   simple_mtx_lock(&mem->lock);

   if (mem->app_mapped) {
      /* Mapping memory that is mapped is invalid usage. Be forgiving where the
       * answer is unambiguous: same placed address, or an ordinary map again. */
      if ((placed && (placed != mem->map_address || !mem->map_placed)) ||
          (!placed && mem->map_placed) || offset < mem->map_offset) {
         WRAPPER_LOG(error, "vkMapMemory on memory that is already mapped differently");
         result = VK_ERROR_MEMORY_MAP_FAILED;
         goto out;
      }
      *ppData = (char *)mem->map_address + (offset - mem->map_offset);
      goto out;
   }

   if (placed) {
      void *p;
      const size_t len = mem_align_up((size_t)size, page);

      if (((uintptr_t)placed | (uintptr_t)offset) & (page - 1)) {
         WRAPPER_LOG(error, "Placed map address %p / offset %llu not page aligned",
                     placed, (unsigned long long)offset);
         result = VK_ERROR_MEMORY_MAP_FAILED;
         goto out;
      }

      /* a mapping kept from an earlier ordinary vkMapMemory is not the one asked for */
      mem_drop_mapping_locked(mem);

      p = mmap(placed, len, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, mem->fd,
               (off_t)offset);
      if (p == MAP_FAILED) {
         WRAPPER_LOG(error, "Placed mmap of %zu bytes at %p failed: errno %d", len, placed, errno);
         result = VK_ERROR_MEMORY_MAP_FAILED;
         goto out;
      }
      mem->map_address = p;
      mem->map_size = len;
      mem->map_offset = (size_t)offset;
      mem->map_placed = true;
      *ppData = p;
   } else {
      if (!mem->map_address) {
         const size_t len = mem_align_up(mem->alloc_size, page);
         void *p = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, mem->fd, 0);

         if (p == MAP_FAILED) {
            WRAPPER_LOG(error, "mmap of %zu bytes failed: errno %d", len, errno);
            result = VK_ERROR_MEMORY_MAP_FAILED;
            goto out;
         }
         mem->map_address = p;
         mem->map_size = len;
         mem->map_offset = 0;
         mem->map_placed = false;
      } else {
         MEM_STAT_ADD(device, map_reuse, 1);
      }
      *ppData = (char *)mem->map_address + offset;
   }

   mem->app_mapped = true;
   MEM_STAT_ADD(device, maps, 1);

out:
   simple_mtx_unlock(&mem->lock);
   return result;
}

static VkResult
mem_unmap(struct wrapper_device *device, struct wrapper_device_memory *mem,
          VkMemoryUnmapFlagsKHR flags)
{
   VkResult result = VK_SUCCESS;

   simple_mtx_lock(&mem->lock);

   if (!mem->app_mapped)
      goto out;   /* not mapped: nothing to undo */

   if (mem->map_placed) {
      if (flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT) {
         /* the range stays reserved, as anonymous memory nobody can touch */
         void *r = mmap(mem->map_address, mem->map_size, PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);

         if (r == MAP_FAILED) {
            WRAPPER_LOG(error, "Failed to replace the mapping with a reservation, errno %d", errno);
            result = VK_ERROR_MEMORY_MAP_FAILED;
            goto out;   /* still mapped */
         }
         /* the range is the application's reservation now, not our mapping */
         mem->map_address = NULL;
         mem->map_size = 0;
         mem->map_offset = 0;
         mem->map_placed = false;
      } else {
         mem_drop_mapping_locked(mem);
      }
   } else if (!WRAPPER_CONFIG_DMABUF_KEEP_MAPPED) {
      mem_drop_mapping_locked(mem);
   }

   mem->app_mapped = false;
   MEM_STAT_ADD(device, unmaps, 1);

out:
   simple_mtx_unlock(&mem->lock);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_MapMemory(VkDevice _device, VkDeviceMemory memory, VkDeviceSize offset,
                  VkDeviceSize size, VkMemoryMapFlags flags, void **ppData)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   struct wrapper_device_memory *mem = mem_lookup(device, memory);

   if (!mem)
      return device->dispatch_table.MapMemory(device->dispatch_handle, memory, offset, size,
                                              flags, ppData);

   return mem_map(device, mem, offset, size, NULL, ppData);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_MapMemory2KHR(VkDevice _device, const VkMemoryMapInfoKHR *pMemoryMapInfo, void **ppData)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   const VkMemoryMapPlacedInfoEXT *placed_info = NULL;
   struct wrapper_device_memory *mem;

   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT)
      placed_info = vk_find_struct_const(pMemoryMapInfo->pNext, MEMORY_MAP_PLACED_INFO_EXT);

   mem = mem_lookup(device, pMemoryMapInfo->memory);
   if (!mem) {
      /* Memory the driver owns. A driver that has VK_KHR_map_memory2 (and, with
       * it, placed maps) maps it itself: flags and placed address included. */
      if (!device->physical->emulate_map_placed && device->dispatch_table.MapMemory2KHR)
         return device->dispatch_table.MapMemory2KHR(device->dispatch_handle, pMemoryMapInfo,
                                                     ppData);

      if (placed_info) {
         /* Only memory the wrapper owns can be mapped at an address of the
          * application's choosing. */
         WRAPPER_LOG(error, "Placed map of memory that is not wrapper-backed");
         return VK_ERROR_MEMORY_MAP_FAILED;
      }
      return device->dispatch_table.MapMemory(device->dispatch_handle, pMemoryMapInfo->memory,
                                              pMemoryMapInfo->offset, pMemoryMapInfo->size,
                                              0, ppData);
   }

   return mem_map(device, mem, pMemoryMapInfo->offset, pMemoryMapInfo->size,
                  placed_info ? placed_info->pPlacedAddress : NULL, ppData);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_UnmapMemory(VkDevice _device, VkDeviceMemory memory)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   struct wrapper_device_memory *mem = mem_lookup(device, memory);

   if (!mem) {
      device->dispatch_table.UnmapMemory(device->dispatch_handle, memory);
      return;
   }

   mem_unmap(device, mem, 0);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_UnmapMemory2KHR(VkDevice _device, const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   struct wrapper_device_memory *mem = mem_lookup(device, pMemoryUnmapInfo->memory);

   if (!mem) {
      /* Memory the driver owns (see wrapper_MapMemory2KHR). */
      if (!device->physical->emulate_map_placed && device->dispatch_table.UnmapMemory2KHR)
         return device->dispatch_table.UnmapMemory2KHR(device->dispatch_handle, pMemoryUnmapInfo);

      device->dispatch_table.UnmapMemory(device->dispatch_handle, pMemoryUnmapInfo->memory);
      return VK_SUCCESS;
   }

   return mem_unmap(device, mem, pMemoryUnmapInfo->flags);
}

/* ------------------------------------------------ flush / invalidate */

/* CPU cache work for one range of wrapper-backed memory. */
static void
mem_maintain(struct wrapper_device *device, struct wrapper_device_memory *mem,
             const VkMappedMemoryRange *r, bool invalidate)
{
   if (!mem->maintain) {
      /* Write-combined memory has no cached copy to deal with, but its write
       * buffers have to drain before the GPU is told to look. */
      __sync_synchronize();
      return;
   }

   simple_mtx_lock(&mem->lock);
   if (mem->map_address && r->offset >= mem->map_offset) {
      const VkDeviceSize map_end = mem->map_offset + mem->map_size;
      VkDeviceSize end = r->size == VK_WHOLE_SIZE ? mem->alloc_size : r->offset + r->size;

      if (end > map_end)
         end = map_end;

      if (end > r->offset) {
         const char *start = (const char *)mem->map_address + (r->offset - mem->map_offset);
         const size_t len = (size_t)(end - r->offset);

         if (invalidate) {
            mem_cache_clean_invalidate(start, len);
            MEM_STAT_ADD(device, invalidates, 1);
            MEM_STAT_ADD(device, invalidate_bytes, len);
         } else {
            mem_cache_clean(start, len);
            MEM_STAT_ADD(device, flushes, 1);
            MEM_STAT_ADD(device, flush_bytes, len);
         }
      }
   }
   simple_mtx_unlock(&mem->lock);
}

static VkResult
mem_forward_ranges(struct wrapper_device *device, uint32_t count,
                   const VkMappedMemoryRange *ranges, bool invalidate)
{
   return invalidate
      ? device->dispatch_table.InvalidateMappedMemoryRanges(device->dispatch_handle, count, ranges)
      : device->dispatch_table.FlushMappedMemoryRanges(device->dispatch_handle, count, ranges);
}

/* Ranges of wrapper-backed memory are handled here and never reach the driver
 * (it has no CPU mapping of that memory to look at); the others go on as one
 * call. A call without any wrapper-backed range is forwarded untouched. */
static VkResult
mem_sync_ranges(struct wrapper_device *device, uint32_t count,
                const VkMappedMemoryRange *ranges, bool invalidate)
{
   VkMappedMemoryRange small[16];
   VkMappedMemoryRange *fwd = NULL, *heap_fwd = NULL;
   uint32_t nfwd = 0;
   bool any_wrapped = false, per_range = false;
   VkResult result = VK_SUCCESS;

   if (!device->memory_table || __atomic_load_n(&device->memory_count, __ATOMIC_ACQUIRE) == 0)
      return mem_forward_ranges(device, count, ranges, invalidate);

   for (uint32_t i = 0; i < count; i++) {
      struct wrapper_device_memory *mem = mem_lookup(device, ranges[i].memory);

      if (mem) {
         if (!any_wrapped) {
            any_wrapped = true;
            /* everything before this range was the driver's */
            fwd = count <= ARRAY_SIZE(small) ? small
                                             : (heap_fwd = malloc(count * sizeof(*fwd)));
            if (fwd) {
               memcpy(fwd, ranges, i * sizeof(*fwd));
               nfwd = i;
            } else {
               per_range = true;   /* no room for a list: the driver gets them one by one */
               if (i) {
                  VkResult r = mem_forward_ranges(device, i, ranges, invalidate);
                  if (r != VK_SUCCESS)
                     result = r;
               }
            }
         }
         mem_maintain(device, mem, &ranges[i], invalidate);
      } else if (any_wrapped) {
         if (per_range) {
            VkResult r = mem_forward_ranges(device, 1, &ranges[i], invalidate);
            if (r != VK_SUCCESS)
               result = r;
         } else {
            fwd[nfwd++] = ranges[i];
         }
      }
   }

   if (!any_wrapped)
      return mem_forward_ranges(device, count, ranges, invalidate);

   if (!per_range && nfwd) {
      VkResult r = mem_forward_ranges(device, nfwd, fwd, invalidate);
      if (r != VK_SUCCESS)
         result = r;
   }

   free(heap_fwd);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_FlushMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                                const VkMappedMemoryRange *pMemoryRanges)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   return mem_sync_ranges(device, memoryRangeCount, pMemoryRanges, false);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_InvalidateMappedMemoryRanges(VkDevice _device, uint32_t memoryRangeCount,
                                     const VkMappedMemoryRange *pMemoryRanges)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   return mem_sync_ranges(device, memoryRangeCount, pMemoryRanges, true);
}
