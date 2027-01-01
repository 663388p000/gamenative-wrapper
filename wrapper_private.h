#ifndef __WRAPPER_PRIVATE_H
#define __WRAPPER_PRIVATE_H

#include "wrapper_nir.h"

/* viewports the multiViewport emulation can replay */
#define WRAPPER_MV_MAX 16
#include "vulkan/runtime/vk_instance.h"
#include "vulkan/runtime/vk_physical_device.h"
#include "vulkan/runtime/vk_device.h"
#include "vulkan/runtime/vk_queue.h"
#include "vulkan/runtime/vk_image.h"
#include "vulkan/runtime/vk_fence.h"
#include "vulkan/runtime/vk_command_buffer.h"
#include "vulkan/runtime/vk_log.h"
#include "vulkan/runtime/vk_buffer.h"
#include "vulkan/util/vk_dispatch_table.h"
#include "vulkan/wsi/wsi_common.h"
#include "util/simple_mtx.h"
#include "util/hash_table.h"


/* Limit advertised for emulated VK_KHR_push_descriptor. 32 is the common
 * hardware value and comfortably covers what vkd3d/DXVK push. */
#define WRAPPER_MAX_PUSH_DESCRIPTORS 32

/* Private pNext marker used by the Android WSI to request BGRA8 framebuffer
 * emulation. Kept in the wrapper header because it is not a Vulkan registry
 * structure. Value and layout match GameNative/mesa PR #6. */
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EMULATED_B8G8R8A8_CREATE_INFO_EXT 1000701234
typedef struct VkEmulatedB8G8R8A8CreateInfoExt {
   VkStructureType sType;
   const void *pNext;
} VkEmulatedB8G8R8A8CreateInfoExt;

extern const struct vk_instance_extension_table wrapper_instance_extensions;
extern const struct vk_device_extension_table wrapper_wsi_extensions;
extern const struct vk_device_extension_table wrapper_filter_extensions;
extern const struct vk_device_extension_table wrapper_device_extensions;

struct wrapper_instance {
   struct vk_instance vk;

   VkInstance dispatch_handle;
   struct vk_instance_dispatch_table dispatch_table;

   /* Internal validation-log messenger of the driver instance (VK_NULL_HANDLE
    * when none was created).  Per instance, not global: see
    * create_debug_messenger() in wrapper_instance.c. */
   VkDebugUtilsMessengerEXT debug_messenger;
};

VK_DEFINE_HANDLE_CASTS(wrapper_instance, vk.base, VkInstance,
                       VK_OBJECT_TYPE_INSTANCE)

/*
 * Which core features the wrapper implements itself (wrapper_emu.c) because the
 * Mali driver does not report them. The driver is asked first: a feature it
 * reports is never emulated, it is passed through untouched. A feature that is
 * neither native nor emulated stays off -- nothing is ever reported that
 * nothing backs.
 *
 *   clip_distance        ClipDistance lowered to a varying + discard in the
 *                        fragment shader (wrapper_spirv_emu.cpp)
 *   cull_distance        CullDistance lowered to a varying; a geometry shader
 *                        built from the vertex shader's outputs drops the
 *                        primitive when every vertex is negative for a plane
 *   fill_mode            polygonMode LINE / POINT drawn by the same geometry
 *                        shader (triangle -> edges / corners)
 *   depth_clamp          VK_EXT_depth_clip_enable (clip off == clamp); only
 *                        when the driver has no depthClamp itself
 *   multi_viewport       the driver has no usable multiViewport (feature off or
 *                        maxViewports below WRAPPER_CONFIG_NATIVE_MIN_VIEWPORTS): offered with maxViewports raised,
 *                        viewport / scissor counts cut to 1 before the driver
 *   multi_draw_indirect  multi-draw engine (wrapper_multidraw.c): one native
 *                        draw per entry, in order
 *   multi_draw_ext       VK_EXT_multi_draw: vkCmdDrawMultiEXT /
 *                        vkCmdDrawMultiIndexedEXT as a run of native draws
 *   viewport_index_layer VK_EXT_shader_viewport_index_layer advertised on top
 *                        of the Vulkan 1.2 shaderOutputViewportIndex/Layer
 *                        features, SPIR-V capability translated
 */
/* Custom command-buffer entrypoints called by generated trampolines. */
VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                        VkDeviceSize offset, uint32_t drawCount, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                               VkDeviceSize offset, uint32_t drawCount, uint32_t stride);
/* VK_EXT_multi_draw: the driver's own command when it has the extension, a run
 * of native single draws otherwise (wrapper_multidraw.c). */
VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawMultiEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                        const VkMultiDrawInfoEXT *pVertexInfo, uint32_t instanceCount,
                        uint32_t firstInstance, uint32_t stride);
VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                               const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                               uint32_t instanceCount, uint32_t firstInstance,
                               uint32_t stride, const int32_t *pVertexOffset);

struct wrapper_emu {
   bool clip_distance;
   bool cull_distance;
   bool fill_mode;
   bool depth_clamp;
   bool multi_viewport;
   bool multi_draw_indirect;
   bool multi_draw_ext;
   bool viewport_index_layer;
   /* VK_EXT_robustness2. robust_buffer_access2: the driver has robustBufferAccess
    * but not robustBufferAccess2; shaders are rewritten so that a store or an
    * atomic past the end of a storage buffer is dropped (wrapper_spirv_emu.cpp,
    * guard_buffer_writes). robust_image_access2: reported on top of the driver's
    * robustImageAccess; nothing is rewritten. */
   bool robust_buffer_access2;
   bool robust_image_access2;
};

/* The two dma-buf heaps host-visible memory is allocated from. */
enum {
   WRAPPER_DMA_HEAP_UNCACHED,   /* write-combined CPU mapping: no cache maintenance  */
   WRAPPER_DMA_HEAP_CACHED,     /* cached CPU mapping: reads are fast, see Flush/Invalidate */
   WRAPPER_DMA_HEAP_COUNT,
};

struct wrapper_physical_device {
   struct vk_physical_device vk;

   bool is_vkd3d;
   bool is_mali;
   /* The driver's own VK_EXT_multi_draw maxMultiDrawCount; 0 when the driver
    * does not have the extension. The multi-draw engine splits a command above
    * it into legal native calls (wrapper_multidraw.c). */
   uint32_t native_max_multi_draw_count;
   bool emulate_imageless_framebuffer;
   bool emulate_vulkan13;
   /* VK_EXT_map_memory_placed is backed by the wrapper (dma-buf memory the
    * wrapper maps itself) because the driver does not have it. */
   bool emulate_map_placed;
   /* dma-buf sources; -1 when a heap is not available. A legacy /dev/ion fd
    * (kernels without dma-heap) takes the uncached slot. */
   int dma_heap_fd[WRAPPER_DMA_HEAP_COUNT];
   bool dma_heap_is_ion;
   /* The memory types the application sees are the driver's, except that the
    * driver type `mem_split_src` appears twice: first as DEVICE_LOCAL only, then
    * (the "twin", index mem_split_src + 1) with its real, host-visible
    * properties; every later type moves up by one. Allocations of the first are
    * left to the driver, only the twin is backed by a dma-buf. See
    * wrapper_memory_plan_split() in wrapper_device_memory.c. */
   bool mem_split;
   uint32_t mem_split_src;
   VkPhysicalDevice dispatch_handle;
   VkPhysicalDeviceProperties2 properties2;
   VkPhysicalDeviceDriverProperties driver_properties;
   VkPhysicalDeviceMemoryProperties memory_properties;
   struct wsi_device wsi_device;
   struct wrapper_instance *instance;
   struct vk_features base_supported_features;
   struct vk_device_extension_table base_supported_extensions;
   struct vk_physical_device_dispatch_table dispatch_table;
   struct wrapper_emu emu;
};

VK_DEFINE_HANDLE_CASTS(wrapper_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

struct wrapper_queue {
   struct vk_queue vk;

   struct wrapper_device *device;
   VkQueue dispatch_handle;
};

VK_DEFINE_HANDLE_CASTS(wrapper_queue, vk.base, VkQueue,
                       VK_OBJECT_TYPE_QUEUE)

/* Counters of the dma-buf memory path; printed when the device is destroyed
 * (WRAPPER_CONFIG_MEMORY_DIAG_LOG). Plain 64-bit counters updated with relaxed
 * atomics, so the hot paths stay lock free. */
struct wrapper_memory_stats {
   uint64_t allocs;             /* dma-buf backed vkAllocateMemory calls   */
   uint64_t frees;
   uint64_t alloc_bytes;        /* sum over all allocs                      */
   uint64_t live_bytes;         /* now (written under memory_mutex)         */
   uint64_t peak_bytes;
   uint64_t alloc_us;           /* time inside allocate + import            */
   uint64_t slowest_us;
   uint64_t slow_allocs;        /* above WRAPPER_CONFIG_MEMORY_SLOW_ALLOC_US */
   uint64_t passthrough;        /* host-visible, left to the driver         */
   uint64_t gpu_only;           /* device-local-only type: the driver's own, no dma-buf */
   uint64_t heap_us;            /* of alloc_us: the dma-heap allocation      */
   uint64_t import_us;          /* of alloc_us: the import into the driver   */
   uint64_t fallbacks;          /* dma-buf route failed, driver did it      */
   uint64_t maps, unmaps, map_reuse;
   uint64_t flushes, flush_bytes;
   uint64_t invalidates, invalidate_bytes;
   uint64_t lookups;
};

/* Frame timing (WRAPPER_CONFIG_FRAME_STATS_LOG): the calls an application waits
 * in, counted and timed, written out once a second at log level "info". All
 * fields are updated with relaxed atomics; no lock. */
enum wrapper_frame_call {
   WRAPPER_FRAME_PRESENT,
   WRAPPER_FRAME_ACQUIRE,
   WRAPPER_FRAME_SUBMIT,
   WRAPPER_FRAME_WAIT,
   WRAPPER_FRAME_CALL_COUNT,
};

struct wrapper_frame_stats {
   uint64_t window_ns;                              /* start of the current one-second window */
   uint64_t calls[WRAPPER_FRAME_CALL_COUNT];
   uint64_t total_ns[WRAPPER_FRAME_CALL_COUNT];
   uint64_t max_ns[WRAPPER_FRAME_CALL_COUNT];
};

struct wrapper_device {
   struct vk_device vk;

   VkDevice dispatch_handle;
   simple_mtx_t resource_mutex;
   struct list_head command_buffer_list;
   struct list_head device_memory_list;
   struct list_head buffer_list;
   struct list_head image_list;
   struct list_head fence_list;
   /* Emulated host-visible allocations (wrapper_device_memory.c). The table is
    * keyed by the driver's VkDeviceMemory handle and has its own lock, so
    * allocating, mapping and freeing memory never takes resource_mutex. */
   simple_mtx_t memory_mutex;
   struct hash_table_u64 *memory_table;
   uint32_t memory_count;
   /* The wrapper's memory entry points do real work on this device (they are
    * routed to the driver untouched otherwise). */
   bool memory_wrap;
   /* debugging switch (WRAPPER_BYPASS_SWAPCHAIN_PLACED): swapchain image
    * memory stays with the driver */
   bool memory_bypass_wsi;
   /* memoryTypeBits the driver gives a dma-buf of each heap: the answer does not
    * change from one buffer to the next, so it is asked for once (0 = not yet). */
   uint32_t dmabuf_type_bits[WRAPPER_DMA_HEAP_COUNT];
   struct wrapper_memory_stats memory_stats;
   struct wrapper_frame_stats frame_stats;
   struct hash_table_u64 *buffer_table;
   struct hash_table_u64 *image_table;
   struct hash_table_u64 *image_view_table;
   struct hash_table_u64 *imageless_fb_table;
   struct hash_table_u64 *dynamic_pipeline_table;
   struct hash_table_u64 *fence_table;
   struct wrapper_physical_device *physical;
   struct vk_device_dispatch_table dispatch_table;

   bool device_fault_enabled;
   bool emulate_null_descriptor;
   /* native nullDescriptor, but the driver's null texel buffer reads alpha 1:
    * only VK_NULL_HANDLE buffer views are replaced by the zero view */
   bool null_texel_fixup;
   bool emulate_imageless_framebuffer;
   bool emulate_push_descriptor;
   bool emu_initialized;
   uint32_t max_push_descriptors;

   /* Private queue and command buffer used to emulate host query reset. */
   simple_mtx_t query_reset_mutex;
   VkCommandPool query_reset_pool;
   VkCommandBuffer query_reset_cmd;
   VkFence query_reset_fence;
   VkQueue query_reset_queue;
   uint32_t query_reset_queue_family;
   uint32_t query_reset_queue_index;
   bool query_reset_shared_queue;

   /* Push-descriptor emulation state. */
   simple_mtx_t push_mutex;
   struct hash_table_u64 *push_dsl_table;
   struct hash_table_u64 *push_pl_table;
   struct hash_table_u64 *push_template_table;

   VkBuffer null_buffer;
   VkDeviceMemory null_buffer_memory;
   VkBufferView null_buffer_view;      /* RGBA8 view of null_buffer: the null texel buffer */
   VkImage null_image;
   VkDeviceMemory null_image_memory;
   VkImageView null_image_view;
   VkSampler null_sampler;
   /* nullDescriptor emulation: the entries of the descriptor update templates
    * that name a resource (VkDescriptorUpdateTemplate -> struct wrapper_null_template). */
   simple_mtx_t null_template_mutex;
   struct hash_table_u64 *null_template_table;

   /* BCn -> ASTC compute transcode state. */
   simple_mtx_t bcn_gpu_mutex;
   int bcn_gpu_state;
   VkShaderModule bcn_shader;
   VkDescriptorSetLayout bcn_set_layout;
   VkPipelineLayout bcn_pipe_layout;
   VkPipeline bcn_pipeline;
   VkDeviceSize bcn_gpu_inflight;

   /* Feature emulation (wrapper_emu.c). */
   struct wrapper_emu emu;
   bool emu_depth_clip;
   bool emu_gs;
   bool emu_gs_point_size;
   struct hash_table_u64 *mv_table;      /* app pipeline -> struct wrapper_mv_set */
   struct list_head mv_list;
   uint32_t mv_set_count;                /* atomic */
   /* transform feedback of triangle strips: indexed list draws (see
    * wrapper_emu.c), WRAPPER_XFB_STRIP_FIX=0 turns it off */
   bool emu_xfb_strip;
   struct hash_table_u64 *xfb_table;     /* pipeline -> struct wrapper_xfb_strip */
   struct list_head xfb_list, xfb_indices;
   uint32_t xfb_strip_count;             /* atomic */
   /* NIR path (wrapper_nir.c): SPIR-V -> NIR -> patches -> SPIR-V */
   struct wnir_device wnir;
   struct hash_table_u64 *face_table;    /* app pipeline -> struct wrapper_face_set */
   struct list_head face_list;
   uint32_t face_set_count;              /* atomic: lets Cmd* skip the lookup    */
   simple_mtx_t shader_mutex;
   struct hash_table_u64 *shader_table;
   struct list_head shader_list;

   struct wrapper_pcache *pcache;
};

VK_DEFINE_HANDLE_CASTS(wrapper_device, vk.base, VkDevice,
                       VK_OBJECT_TYPE_DEVICE)

struct wrapper_command_buffer {
   struct vk_command_buffer vk;

   struct wrapper_device *device;
   struct list_head link;
   VkCommandPool pool;
   struct wrapper_fence *fence;
   VkCommandBuffer dispatch_handle;
   struct wrapper_push_pool *push_pools;
   struct list_head dynamic_render_objects;
   bool dynamic_rendering_active;
   /* Face-culling variants of the polygonMode geometry shader (wrapper_emu.c):
    * the app's pipeline, the variant the driver has bound, and the dynamic
    * state that selects one. */
   VkPipeline emu_pipeline, emu_applied;
   VkCullModeFlags emu_cull;
   VkFrontFace emu_front;
   bool emu_flip_y;
   /* multiViewport passes of the bound pipeline, and the application's
    * viewports / scissors for them */
   const struct wrapper_mv_set *mv_set;
   VkViewport mv_vp[WRAPPER_MV_MAX];
   VkRect2D mv_sc[WRAPPER_MV_MAX];
   /* transform feedback of triangle strips (wrapper_emu.c) */
   bool xfb_strip, xfb_active;
   VkPrimitiveTopology xfb_topology;
   bool ib_valid;              /* the application's index buffer, restored */
   VkBuffer ib_buffer;
   VkDeviceSize ib_offset, ib_size;
   VkIndexType ib_type;
};

VK_DEFINE_HANDLE_CASTS(wrapper_command_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

/* Record of a host-visible allocation the wrapper backs with a dma-buf
 * (wrapper_AllocateMemory in wrapper_device_memory.c): the wrapper owns the
 * file descriptor and the CPU mapping until vkFreeMemory(); the driver only
 * has an import of the same buffer. Every other allocation is plain driver
 * memory and has no wrapper-side record.  `alloc` is the application's
 * allocator, or NULL. */
struct wrapper_device_memory {
   struct wrapper_device *device;
   struct list_head link;          /* device->device_memory_list: device teardown */
   int fd;                         /* the dma-buf */
   VkDeviceMemory dispatch_handle;
   const VkAllocationCallbacks *alloc;
   size_t alloc_size;              /* as the application asked for it */
   bool cached;                    /* from the cached heap */
   bool maintain;                  /* flush / invalidate need CPU cache maintenance */
   uint32_t type_index;            /* memory type the application asked for */

   simple_mtx_t lock;              /* the CPU mapping below */
   void *map_address;              /* start of the CPU mapping, NULL when there is none */
   size_t map_size;                /* bytes of the mapping (page rounded) */
   size_t map_offset;              /* memory offset that map_address corresponds to */
   bool map_placed;                /* mapped at an address the application chose */
   bool app_mapped;                /* the application holds the mapping (vkMapMemory..vkUnmapMemory);
                                    * an unplaced mapping is kept after the unmap and reused */
};


/* Wrapper-side records for resources whose handles need metadata. */
struct wrapper_buffer {
   struct vk_buffer vk;
   struct wrapper_device *device;
   struct list_head link;
   VkBuffer dispatch_handle;
   VkDeviceSize size;
   VkDeviceSize offset;
   void *mapped_address;
   int is_mapped;
   VkDeviceMemory memory;
   struct wrapper_command_buffer *wcb;
   VkDescriptorPool desc_pool;
   VkDeviceSize bcn_inflight;
   VkExternalMemoryHandleTypeFlags handle_types;
};

struct wrapper_buffer *
get_wrapper_buffer_from_handle_locked(struct wrapper_device *device, VkBuffer buffer);
struct wrapper_buffer *
get_wrapper_buffer_from_handle(struct wrapper_device *device, VkBuffer buffer);

struct wrapper_image {
   struct vk_image vk;
   struct wrapper_device *device;
   struct list_head link;
   VkImage dispatch_handle;
   VkImageCreateInfo info;
   bool is_emulated_bgra8;
   bool is_wsi_image;
   VkExternalMemoryHandleTypeFlags handle_types;
   uint32_t mip_drop;
};

struct wrapper_image *
get_wrapper_image_from_handle_locked(struct wrapper_device *device, VkImage image);
struct wrapper_image *
get_wrapper_image_from_handle(struct wrapper_device *device, VkImage image);

struct wrapper_fence {
   struct vk_fence vk;
   struct wrapper_device *device;
   struct list_head link;
   VkFence dispatch_handle;
   struct list_head staging_buffers_list;
};

struct wrapper_push_pool {
   struct wrapper_push_pool *next;
   VkDescriptorPool pool;
   VkDescriptorSetLayout layout;
   uint32_t remaining;
};

struct wrapper_push_dsl {
   bool is_push;
   VkDescriptorPoolSize sizes[16];
   uint32_t size_count;
};
struct wrapper_push_pl {
   uint32_t set_layout_count;
   VkDescriptorSetLayout *set_layouts;
};
struct wrapper_push_template {
   bool is_push;
   VkPipelineBindPoint bind_point;
   VkPipelineLayout pipeline_layout;
   uint32_t set;
};

struct wrapper_image_view {
   VkImageView handle;
   VkImage image;
   VkFormat format;
   VkSampleCountFlagBits samples;
};
struct wrapper_dynamic_pipeline {
   VkPipeline pipeline;
   VkRenderPass render_pass;
};
struct wrapper_dynamic_render_object {
   struct list_head link;
   VkRenderPass render_pass;
   VkFramebuffer framebuffer;
};
struct wrapper_imageless_framebuffer {
   uint32_t attachment_count;
   uint32_t width;
   uint32_t height;
   uint32_t layers;
};

VkResult enumerate_physical_device(struct vk_instance *_instance);
void destroy_physical_device(struct vk_physical_device *pdevice);

void
wrapper_setup_device_features(struct wrapper_physical_device *physical_device);

/* ---- device memory (wrapper_device_memory.c) ---- */

/* Opens the dma-buf heaps. Returns true when host-visible memory can be backed
 * by a dma-buf: a heap is there and the driver imports dma-bufs natively
 * (emulate_map_placed is decided by the caller from the result). */
bool
wrapper_memory_init_physical(struct wrapper_physical_device *pdevice);

void
wrapper_memory_finish_physical(struct wrapper_physical_device *pdevice);

/* Decides whether the memory types are split for the application (see
 * struct wrapper_physical_device). Called once, after emulate_map_placed is
 * known and before anything asks for the memory properties. */
void
wrapper_memory_plan_split(struct wrapper_physical_device *pdevice);

/* Turns the driver's vkGetPhysicalDeviceMemoryProperties answer, in place, into
 * what the application is shown. */
void
wrapper_memory_app_properties(const struct wrapper_physical_device *pdevice,
                              VkPhysicalDeviceMemoryProperties *props);

/* The same for a memoryTypeBits mask the driver returned. */
uint32_t
wrapper_memory_bits_to_app(const struct wrapper_physical_device *pdevice, uint32_t driver_bits);

/* vkCreateDevice: the allocation table. Returns false when out of memory. */
bool
wrapper_memory_init_device(struct wrapper_device *device);

/* vkDestroyDevice: frees every still-tracked allocation, prints the counters
 * and releases the table. Safe on a device that never got a table. */
void
wrapper_device_memory_destroy_all(struct wrapper_device *device);

/* ---- GPU / policy (wrapper_physical_device.c) ---- */

/* Is this an Arm Mali (or Immortalis) GPU? Decided from what the native driver
 * reports, never from an override. */
bool
wrapper_gpu_is_mali(uint32_t vendor_id, VkDriverId driver_id, const char *device_name);

/* Asks the native driver about one of its physical devices. */
bool
wrapper_native_gpu_is_mali(PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                           VkInstance native_instance, VkPhysicalDevice native_device,
                           char *name, size_t name_size);

/* The two-call enumeration of an extension table (vkEnumerate*ExtensionProperties)
 * straight from the wrapper's own supported-extension flags: entry i of `props`
 * is listed when supported[i] is true. Unlike Mesa's common enumeration it has no
 * Android allow-list (see WRAPPER_CONFIG_EXT_LIST_FROM_SUPPORTED_TABLE).
 * pProperties == NULL: the number of entries is returned in *pPropertyCount.
 * Otherwise up to *pPropertyCount entries are written, *pPropertyCount becomes the
 * number written and VK_INCOMPLETE is returned when more were available. */
VkResult
wrapper_enumerate_extension_flags(const bool *supported,
                                  const VkExtensionProperties *props,
                                  uint32_t count,
                                  uint32_t *pPropertyCount,
                                  VkExtensionProperties *pProperties);

/* ---- persistent pipeline cache (wrapper_pipeline_cache.c) ---- */
struct wrapper_pcache;

struct wrapper_pcache *
wrapper_pcache_create(struct wrapper_device *device);

void
wrapper_pcache_destroy(struct wrapper_device *device);

VkPipelineCache
wrapper_pcache_handle(struct wrapper_device *device);

void
wrapper_pcache_note_created(struct wrapper_device *device, uint32_t count);


VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo *pCreateInfo,
                           const VkAllocationCallbacks *pAllocator,
                           VkShaderModule *pShaderModule);
VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyShaderModule(VkDevice device, VkShaderModule shaderModule,
                            const VkAllocationCallbacks *pAllocator);
VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateGraphicsPipelines(VkDevice device, VkPipelineCache pipelineCache,
                                uint32_t createInfoCount,
                                const VkGraphicsPipelineCreateInfo *pCreateInfos,
                                const VkAllocationCallbacks *pAllocator,
                                VkPipeline *pPipelines);

/* ---- feature emulation (wrapper_emu.c) ---- */
struct wrapper_emu_rewrite {
   VkGraphicsPipelineCreateInfo *infos;   /* patched copy of the application's array */
   void **blocks;                         /* scratch memory to free afterwards */
   uint32_t block_count, block_cap;
   VkShaderModule *modules;               /* temporary shader modules to destroy */
   uint32_t module_count, module_cap;
   /* what this call changed, for the log line */
   uint32_t n_clip, n_clip_dropped;       /* clip distance: lowered / ignored          */
   uint32_t n_cull, n_cull_dropped;       /* cull distance: geometry shader / ignored  */
   uint32_t n_fill;                       /* polygonMode LINE / POINT as geometry      */
   uint32_t n_depth_clamp, n_viewports;
   /* multiViewport pipelines: passes 1.. are created after the driver */
   struct wrapper_mv_request *mvs;
   uint32_t mv_count, mv_cap;
   /* transform feedback strip pipelines, registered after creation */
   struct wrapper_strip_request { uint32_t index; VkPrimitiveTopology topology; } *strips;
   uint32_t strip_count, strip_cap;
   /* pipelines that need face-culling variants (dynamic cull state) */
   struct wrapper_face_request *faces;
   uint32_t face_count, face_cap;
};

/* cull sign of a geometry shader variant: what the determinant test drops */
enum {
   WRAPPER_CULL_SIGN_NONE,
   WRAPPER_CULL_SIGN_NEGATIVE,
   WRAPPER_CULL_SIGN_POSITIVE,
   WRAPPER_CULL_SIGN_ALL,
   WRAPPER_CULL_SIGN_COUNT,
};

struct wrapper_face_state {
   bool dyn_cull, dyn_front, dyn_viewport;
   VkCullModeFlags cull;
   VkFrontFace front;
   bool flip_y;
};

struct wrapper_face_request {
   uint32_t index;                              /* create info of the call  */
   VkShaderModule gs[WRAPPER_CULL_SIGN_COUNT];  /* VK_NULL_HANDLE: unneeded */
   uint32_t initial;                            /* sign of the app's handle */
   struct wrapper_face_state state;
};

/* Decides what is emulated, adjusts the advertised features/limits. */
void wrapper_emu_init_physical(struct wrapper_physical_device *pdevice);
void wrapper_emu_patch_limits(const struct wrapper_physical_device *pdevice,
                              VkPhysicalDeviceLimits *limits);
VkResult wrapper_emu_init_device(struct wrapper_device *device);
void wrapper_emu_finish_device(struct wrapper_device *device);

/* SPIR-V registry (only filled when an emulation needs the original shader). */
bool wrapper_emu_wants_shaders(const struct wrapper_device *device);
void wrapper_emu_add_shader(struct wrapper_device *device, VkShaderModule module,
                            const uint32_t *code, size_t size_bytes);
void wrapper_emu_remove_shader(struct wrapper_device *device, VkShaderModule module);

/* Graphics pipelines: returns `infos` untouched when nothing has to change. */
const VkGraphicsPipelineCreateInfo *
wrapper_emu_rewrite_graphics(struct wrapper_device *device, uint32_t count,
                             const VkGraphicsPipelineCreateInfo *infos,
                             struct wrapper_emu_rewrite *rw);
void wrapper_emu_rewrite_free(struct wrapper_device *device,
                              struct wrapper_emu_rewrite *rw);
/* after the driver created the rewritten pipelines, before rewrite_free() */
void wrapper_emu_create_face_variants(struct wrapper_device *device,
                                      struct wrapper_emu_rewrite *rw,
                                      VkPipelineCache cache,
                                      const VkGraphicsPipelineCreateInfo *native_infos,
                                      const VkAllocationCallbacks *alloc,
                                      const VkPipeline *pipelines);
void wrapper_emu_destroy_face_variants(struct wrapper_device *device, VkPipeline pipeline,
                                       const VkAllocationCallbacks *alloc);
/* the strip index buffers, while the driver device is still alive */
void wrapper_emu_destroy_xfb_buffers(struct wrapper_device *device);
void wrapper_emu_register_xfb_strips(struct wrapper_device *device,
                                     struct wrapper_emu_rewrite *rw,
                                     const VkPipeline *pipelines);
/* true: the draw was done as an indexed list draw */
bool wrapper_emu_draw_strip(struct wrapper_command_buffer *wcb, uint32_t vertexCount,
                            uint32_t instanceCount, uint32_t firstVertex,
                            uint32_t firstInstance);
/* bind the variant the command buffer's dynamic state asks for */
void wrapper_emu_face_apply(struct wrapper_command_buffer *wcb);

/* multiViewport: the draw replayed once per viewport (wrapper_emu.c) */
void wrapper_emu_create_mv_variants(struct wrapper_device *device,
                                    struct wrapper_emu_rewrite *rw,
                                    VkPipelineCache cache,
                                    const VkGraphicsPipelineCreateInfo *native_infos,
                                    const VkAllocationCallbacks *alloc,
                                    const VkPipeline *pipelines);
uint32_t wrapper_emu_mv_passes(const struct wrapper_command_buffer *wcb);
void wrapper_emu_mv_pass(struct wrapper_command_buffer *wcb, uint32_t pass);
void wrapper_emu_mv_end(struct wrapper_command_buffer *wcb);

#define WRAPPER_MV_REPLAY(wcb, ...) do {                                   \
   const uint32_t mv_n_ = wrapper_emu_mv_passes(wcb);                      \
   if (mv_n_) {                                                            \
      for (uint32_t mv_p_ = 0; mv_p_ < mv_n_; mv_p_++) {                   \
         wrapper_emu_mv_pass(wcb, mv_p_);                                  \
         __VA_ARGS__;                                                      \
      }                                                                    \
      wrapper_emu_mv_end(wcb);                                             \
   } else {                                                                \
      __VA_ARGS__;                                                         \
   }                                                                       \
} while (0)

/* SPIR-V changes every module bound for the driver needs (drops what the GPU
 * can not compile, translates SPV_EXT_shader_viewport_index_layer, ...).
 * *words is a malloc'ed writable module that may be shrunk or replaced.
 * wrapper_CreateShaderModule runs it on every module (when
 * wrapper_emu_module_fixup_wanted() says there is anything to do) and the
 * pipeline rewrite runs it on the modules it makes. */
bool wrapper_emu_module_fixup_wanted(const struct wrapper_device *device);
void wrapper_emu_fixup_module(const struct wrapper_device *device,
                              uint32_t **words, size_t *bytes);

/* Applies the driver-specific SPIR-V workarounds (shared with
 * wrapper_CreateShaderModule). The implementation lives in C++ but is also
 * called from the C wrapper, so it must use C language linkage. */
#ifdef __cplusplus
extern "C" {
#endif
void wrapper_shader_driver_patch(const struct wrapper_device *device,
                                 uint32_t *code, size_t *size_bytes);
#ifdef __cplusplus
}
#endif

#endif /* WRAPPER_PRIVATE_H */
