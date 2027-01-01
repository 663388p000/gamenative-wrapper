#include <sys/stat.h>
#include <stdarg.h>
#include <unistd.h>
#include <fcntl.h>
#include <time.h>

#include "wrapper_private.h"
#include "wrapper_config.h"
#include "wrapper_log.h"
#include "wrapper_multidraw.h"
#include "spirv_patcher.hpp"
#include "wrapper_entrypoints.h"
#include "wrapper_trampolines.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_dispatch_table.h"
#include "vk_extensions.h"
#include "vk_queue.h"
#include "vk_util.h"
#include "wrapper_nir.h"
#include "util/list.h"
#include "util/simple_mtx.h"
#include "wsi_common_entrypoints.h"

const struct vk_device_extension_table wrapper_device_extensions =
{
   .KHR_swapchain = true,
   .EXT_swapchain_maintenance1 = true,
   .KHR_swapchain_mutable_format = true,
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
   .EXT_display_control = true,
#endif
   .KHR_present_id = true,
   .KHR_present_wait = true,
   .KHR_incremental_present = true,
};

const struct vk_device_extension_table wrapper_filter_extensions =
{
   .KHR_shared_presentable_image = true,
};

inline struct wrapper_buffer *
get_wrapper_buffer_from_handle_locked(struct wrapper_device *device, VkBuffer buffer) {
   return _mesa_hash_table_u64_search(device->buffer_table, (uint64_t) buffer);
}

struct wrapper_buffer *
get_wrapper_buffer_from_handle(struct wrapper_device *device, VkBuffer buffer) {
   simple_mtx_lock(&device->resource_mutex);
   struct wrapper_buffer *wb = get_wrapper_buffer_from_handle_locked(device, buffer);
   simple_mtx_unlock(&device->resource_mutex);

   return wb;
}

inline struct wrapper_image *
get_wrapper_image_from_handle_locked(struct wrapper_device *device, VkImage image) {
   return _mesa_hash_table_u64_search(device->image_table, (uint64_t) image);
}

struct wrapper_image *
get_wrapper_image_from_handle(struct wrapper_device *device, VkImage image) {   
   simple_mtx_lock(&device->resource_mutex);
   struct wrapper_image *wi = get_wrapper_image_from_handle_locked(device, image);
   simple_mtx_unlock(&device->resource_mutex);
   
   return wi;
}

static struct wrapper_fence *
get_wrapper_fence_from_handle(struct wrapper_device *device, VkFence fence) {
   struct wrapper_fence *wf = NULL;

   simple_mtx_lock(&device->resource_mutex);
   wf = _mesa_hash_table_u64_search(device->fence_table, (uint64_t) fence);
   simple_mtx_unlock(&device->resource_mutex);

   return wf;
}

/* Append `name` to the list of extensions handed to the native vkCreateDevice
 * unless it is already there.
 *
 * The list is built from several independent sources (what the application
 * enabled, what the wrapper itself needs, VK_EXT_device_fault).  Several of them
 * overlap -- Wine/DXVK enable VK_KHR_external_memory, VK_EXT_external_memory_host,
 * VK_KHR_image_format_list... and the wrapper needs the same ones -- and
 * a duplicated name is invalid usage
 * (VUID-vkCreateDevice-ppEnabledExtensionNames-01840, reported by the
 * validation layer for every device creation).
 *
 * `list` has VK_DEVICE_EXTENSION_COUNT slots.  Every name the wrapper can add is
 * a distinct entry of the extension table, so a de-duplicated list always fits,
 * but the bound is still checked instead of trusting that. */
static void
wrapper_ext_list_add(const char **list, uint32_t *count, const char *name)
{
   for (uint32_t i = 0; i < *count; i++) {
      if (strcmp(list[i], name) == 0)
         return;
   }

   if (*count >= VK_DEVICE_EXTENSION_COUNT) {
      WRAPPER_LOG(error, "Device extension list is full, dropping %s", name);
      return;
   }

   list[(*count)++] = name;
}

static void
wrapper_filter_enabled_extensions(const struct wrapper_device *device,
                                  uint32_t *enable_extension_count,
                                  const char **enable_extensions)
{
   for (int idx = 0; idx < VK_DEVICE_EXTENSION_COUNT; idx++) {
      if (!device->vk.enabled_extensions.extensions[idx])
         continue;

      if (!device->physical->base_supported_extensions.extensions[idx])
         continue;

      if (wrapper_device_extensions.extensions[idx])
         continue;

      if (wrapper_filter_extensions.extensions[idx])
         continue;

      wrapper_ext_list_add(enable_extensions, enable_extension_count,
                           vk_device_extensions[idx].extensionName);
   }

   /* The app enabled one of the vertex_attribute_divisor aliases (both are
    * advertised). Forward whichever one the base driver actually supports;
    * symmetric so a future Mali that gains EXT is handled too. On r44 (neither
    * is present) nothing is forwarded -- the extension is purely spoofed. */
   if (device->vk.enabled_extensions.EXT_vertex_attribute_divisor &&
       !device->vk.enabled_extensions.KHR_vertex_attribute_divisor &&
       device->physical->base_supported_extensions.KHR_vertex_attribute_divisor) {
      wrapper_ext_list_add(enable_extensions, enable_extension_count,
                           "VK_KHR_vertex_attribute_divisor");
   }

   if (device->vk.enabled_extensions.KHR_vertex_attribute_divisor &&
       !device->vk.enabled_extensions.EXT_vertex_attribute_divisor &&
       device->physical->base_supported_extensions.EXT_vertex_attribute_divisor) {
      wrapper_ext_list_add(enable_extensions, enable_extension_count,
                           "VK_EXT_vertex_attribute_divisor");
   }
}

static inline void
wrapper_append_required_extensions(const struct wrapper_device *device,
                                  uint32_t *count,
                                  const char **exts) {
   /* Only names the *native* driver really lists may be forwarded: an extension
    * that the wrapper merely advertises (faked) but the driver lacks would make
    * vkCreateDevice fail with VK_ERROR_EXTENSION_NOT_PRESENT, and no amount of
    * feature-stripping in the fallback path can fix that. */
#define REQUIRED_EXTENSION(name) \
   if (device->physical->vk.supported_extensions.name && \
       device->physical->base_supported_extensions.name) { \
      wrapper_ext_list_add(exts, count, "VK_" #name); \
   }

   REQUIRED_EXTENSION(KHR_external_fence);
   REQUIRED_EXTENSION(KHR_external_semaphore);
   REQUIRED_EXTENSION(KHR_external_memory);
   REQUIRED_EXTENSION(KHR_external_fence_fd);
   REQUIRED_EXTENSION(KHR_external_semaphore_fd);
   REQUIRED_EXTENSION(KHR_external_memory_fd);
   REQUIRED_EXTENSION(KHR_dedicated_allocation);
   REQUIRED_EXTENSION(EXT_queue_family_foreign);
   REQUIRED_EXTENSION(KHR_maintenance1);
   REQUIRED_EXTENSION(KHR_maintenance2);
   REQUIRED_EXTENSION(KHR_image_format_list);
   REQUIRED_EXTENSION(KHR_swapchain);
   REQUIRED_EXTENSION(KHR_timeline_semaphore);
   /* Vulkan 1.3 promotes these extensions to core.  The wrapper advertises
    * 1.3, but the 1.1 Tegra ICD still requires the EXT names to be enabled
    * before its entry points may be queried. */
   bool lower_core13 = device->physical->emulate_vulkan13;
   if (lower_core13 &&
       !device->vk.enabled_extensions.EXT_extended_dynamic_state &&
       device->physical->base_supported_extensions.EXT_extended_dynamic_state)
      wrapper_ext_list_add(exts, count, "VK_EXT_extended_dynamic_state");
   if (lower_core13 &&
       !device->vk.enabled_extensions.EXT_extended_dynamic_state2 &&
       device->physical->base_supported_extensions.EXT_extended_dynamic_state2)
      wrapper_ext_list_add(exts, count, "VK_EXT_extended_dynamic_state2");
   REQUIRED_EXTENSION(EXT_external_memory_host);
   REQUIRED_EXTENSION(EXT_external_memory_dma_buf);
   REQUIRED_EXTENSION(EXT_image_drm_format_modifier);
   REQUIRED_EXTENSION(ANDROID_external_memory_android_hardware_buffer);
#undef REQUIRED_EXTENSION
}

static inline bool
wrapper_lowers_core13(const struct wrapper_device *device)
{
   return device->physical->emulate_vulkan13;
}

static void unlink_vk_struct(VkBaseInStructure *create_info, const VkBaseInStructure **current, VkBaseInStructure **prev) {
   if (!*prev) 
      create_info->pNext = (*current)->pNext;
   else
      (*prev)->pNext = (*current)->pNext;                                                

   *current = (*current)->pNext;
}

static void process_pnext_chain(VkBaseInStructure *create_info, struct wrapper_physical_device *pdevice) {
   const uint32_t api_version = pdevice->properties2.properties.apiVersion;
   const VkBaseInStructure *current = (VkBaseInStructure *)create_info->pNext;
   VkBaseInStructure *prev = NULL;

   while (current != NULL) {
      switch(current->sType) {
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT: {
             VkPhysicalDeviceTransformFeedbackFeaturesEXT *transform_features =
                (VkPhysicalDeviceTransformFeedbackFeaturesEXT *)current;
             transform_features->geometryStreams &= pdevice->base_supported_features.geometryStreams;
             break;
          }
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT:
             if (pdevice->base_supported_extensions.EXT_robustness2) {
                /* Native robustness2: forward only feature bits the ICD
                 * actually reports. Null-descriptor emulation is used only
                 * when the extension itself is absent and this structure is
                 * unlinked below. */
                VkPhysicalDeviceRobustness2FeaturesEXT *r2 =
                   (VkPhysicalDeviceRobustness2FeaturesEXT *)current;
                r2->robustBufferAccess2 &= pdevice->base_supported_features.robustBufferAccess2;
                r2->robustImageAccess2 &= pdevice->base_supported_features.robustImageAccess2;
                r2->nullDescriptor &= pdevice->base_supported_features.nullDescriptor;
                break;
             }
             WRAPPER_LOG(info, "Unlinking VkPhysicalDeviceRobustness2FeaturesEXT from pNext chain");
             unlink_vk_struct(create_info, &current, &prev);
             continue;
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT:
             /* Faked as supported for D3D engines, see the ARM block in
              * enumerate_physical_device. */
             ((VkPhysicalDeviceExtendedDynamicStateFeaturesEXT *)current)->extendedDynamicState &=
                pdevice->base_supported_features.extendedDynamicState;
             break;
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT: {
             VkPhysicalDeviceExtendedDynamicState2FeaturesEXT *eds2 =
                (VkPhysicalDeviceExtendedDynamicState2FeaturesEXT *)current;
             eds2->extendedDynamicState2 &= pdevice->base_supported_features.extendedDynamicState2;
             eds2->extendedDynamicState2LogicOp &=
                pdevice->base_supported_features.extendedDynamicState2LogicOp;
             eds2->extendedDynamicState2PatchControlPoints &=
                pdevice->base_supported_features.extendedDynamicState2PatchControlPoints;
             break;
          }
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES:
             if (pdevice->base_supported_features.hostQueryReset)
                break;
             WRAPPER_LOG(info, "Unlinking VkPhysicalDeviceHostQueryResetFeatures from pNext chain");
             unlink_vk_struct(create_info, &current, &prev);
             continue;
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES:
             /* Only when this wrapper advertised the feature itself.  Keying on
              * the driver's extension list instead would strip a legitimate
              * request on a Vulkan 1.2 driver that supports imagelessFramebuffer
              * as core without separately listing VK_KHR_imageless_framebuffer. */
             if (!pdevice->emulate_imageless_framebuffer)
                break;
             WRAPPER_LOG(info,
                "Unlinking emulated VkPhysicalDeviceImagelessFramebufferFeatures from pNext chain");
             unlink_vk_struct(create_info, &current, &prev);
             continue;
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT:
             if (pdevice->base_supported_extensions.EXT_dynamic_rendering_unused_attachments)
                break;
             WRAPPER_LOG(info, "Unlinking VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT from pNext chain");
             unlink_vk_struct(create_info, &current, &prev);
             continue;
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES:
             if (pdevice->base_supported_extensions.KHR_maintenance5)
                break;
             WRAPPER_LOG(info, "Unlinking VkPhysicalDeviceMaintenance5Features from pNext chain");
             unlink_vk_struct(create_info, &current, &prev);
             continue;
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT:
             if (pdevice->base_supported_extensions.EXT_vertex_attribute_divisor ||
                 pdevice->base_supported_extensions.KHR_vertex_attribute_divisor) {
                /* Both divisor bits are reported as supported to D3D engines
                 * regardless of the driver (see wrapper_GetPhysicalDeviceFeatures2),
                 * but the native vkCreateDevice rejects a feature it does not
                 * have.  EXT and KHR share the same two members. */
                VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT *vad =
                   (VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT *)current;
                vad->vertexAttributeInstanceRateDivisor &=
                   pdevice->base_supported_features.vertexAttributeInstanceRateDivisor;
                vad->vertexAttributeInstanceRateZeroDivisor &=
                   pdevice->base_supported_features.vertexAttributeInstanceRateZeroDivisor;

                if (pdevice->base_supported_extensions.EXT_vertex_attribute_divisor)
                   break;   /* base has EXT natively -- pass through */

                WRAPPER_LOG(info, "Aliasing VertexAttributeDivisorFeatures EXT->KHR in device pNext");
                ((VkBaseOutStructure *)current)->sType =
                   VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR;
                break;
             }
             /* base supports neither alias (e.g. Mali r44): the extension is
              * purely spoofed, so drop the feature struct rather than hand the
              * real driver a feature for an extension we didn't enable. */
             WRAPPER_LOG(info, "Unlinking VertexAttributeDivisorFeaturesEXT (base lacks it)");
             unlink_vk_struct(create_info, &current, &prev);
             continue;
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT:
             if (pdevice->base_supported_extensions.EXT_multi_draw) {
                /* The driver has VK_EXT_multi_draw: its own, only the bit it reports. */
                ((VkPhysicalDeviceMultiDrawFeaturesEXT *)current)->multiDraw &=
                   pdevice->base_supported_features.multiDraw;
                break;
             }
             /* The wrapper stands in for the extension (wrapper_multidraw.c); the
              * driver is not told about a feature of an extension it lacks. */
             WRAPPER_LOG(info, "Unlinking VkPhysicalDeviceMultiDrawFeaturesEXT from pNext chain (emulated)");
             unlink_vk_struct(create_info, &current, &prev);
             continue;
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES:
             if (api_version >= VK_MAKE_VERSION(1, 1, 0))
                break;
             WRAPPER_LOG(info, "Unlinking VkPhysicalDeviceVulkan11Features from pNext chain");
             unlink_vk_struct(create_info, &current, &prev);
             continue;
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
             if (api_version >= VK_MAKE_VERSION(1, 2, 0))
                break;
             WRAPPER_LOG(info, "Unlinking VkPhysicalDeviceVulkan12Features from pNext chain");
             unlink_vk_struct(create_info, &current, &prev);
             continue;
          case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES:
             if (api_version >= VK_MAKE_VERSION(1, 3, 0))
                break;
             WRAPPER_LOG(info, "Unlinking VkPhysicalDeviceVulkan13Features from pNext chain");
             unlink_vk_struct(create_info, &current, &prev);
             continue;
          default:
             break;
      }
      prev = (VkBaseInStructure *)current;
      current = current->pNext;
   }
}

/* The wrapper's own WSI (Mesa wsi_common) creates a timeline semaphore for every
 * swapchain (the present-id / present-wait timeline).  VK_KHR_timeline_semaphore
 * is always appended to the native extension list (wrapper_append_required_
 * extensions), but the *feature* was only enabled when the application asked for
 * it, and D3D translation layers such as DXVK 1.x never do.  The native driver
 * then saw vkCreateSemaphore(type = TIMELINE) on a device created without the
 * feature (VUID-VkSemaphoreTypeCreateInfo-timelineSemaphore-03252), which a
 * driver is free to treat as a plain binary semaphore.
 *
 * Switch the feature on for the native device.  If the application's chain
 * already carries it in a struct that can express it, set the bit there (a
 * second struct would be invalid: VUID-VkDeviceCreateInfo-pNext-02829 and
 * -02830); otherwise put `own` at the head of the chain.  The application's
 * structs are only read by the native vkCreateDevice call, the same way
 * process_pnext_chain() already edits them in place. */
static void
wrapper_enable_timeline_semaphore(VkDeviceCreateInfo *info,
                                  VkPhysicalDeviceTimelineSemaphoreFeatures *own)
{
   for (const VkBaseInStructure *s = info->pNext; s; s = s->pNext) {
      if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES) {
         ((VkPhysicalDeviceVulkan12Features *)s)->timelineSemaphore = VK_TRUE;
         return;
      }
      if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES) {
         ((VkPhysicalDeviceTimelineSemaphoreFeatures *)s)->timelineSemaphore = VK_TRUE;
         return;
      }
   }

   memset(own, 0, sizeof(*own));
   own->sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES;
   own->pNext = (void *)info->pNext;
   own->timelineSemaphore = VK_TRUE;
   info->pNext = own;
}

/* The cull-distance and wireframe emulations (wrapper_emu.c) are built on a
 * geometry shader the application never asked for, so the native device needs the
 * geometry-shader feature -- and the point-size feature that lets that stage pass
 * gl_PointSize on, when the driver has it -- whatever the application enabled.
 * Only the native vkCreateDevice sees the extra bits: device->vk.enabled_features
 * (what the application enabled, and is told it enabled) is not touched.
 *
 * Where the bits go depends on how the application described its features:
 *   - a VkPhysicalDeviceFeatures2 in the chain: set them there (a second source
 *     of core features would be invalid, VUID-VkDeviceCreateInfo-pNext-00373);
 *   - pEnabledFeatures (const, the application's): a copy with the bits set;
 *   - neither: a structure holding just the bits. */
static void
wrapper_enable_native_gs(VkDeviceCreateInfo *info, VkPhysicalDeviceFeatures *own,
                         bool point_size)
{
   VkPhysicalDeviceFeatures2 *f2 = __vk_find_struct((void *)info->pNext,
                                                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);

   if (f2) {
      f2->features.geometryShader = VK_TRUE;
      if (point_size)
         f2->features.shaderTessellationAndGeometryPointSize = VK_TRUE;
      return;
   }

   if (info->pEnabledFeatures)
      *own = *info->pEnabledFeatures;
   else
      memset(own, 0, sizeof(*own));
   own->geometryShader = VK_TRUE;
   if (point_size)
      own->shaderTessellationAndGeometryPointSize = VK_TRUE;
   info->pEnabledFeatures = own;
}

/* True when the emulation shares this queue with the application, so submits on
 * it must be serialised against the internal one.  A private queue is invisible
 * to the application, so no wrapper_queue ever carries its handle and this
 * predicate stays false -- the shared-queue cost is paid only in the fallback. */
static bool
wrapper_query_reset_owns_queue(const struct wrapper_queue *queue)
{
   const struct wrapper_device *device = queue->device;
   return device->query_reset_queue != VK_NULL_HANDLE &&
          device->query_reset_shared_queue &&
          device->query_reset_queue == queue->dispatch_handle;
}

/* Reserve a queue for the reset submits.  Preferred: one extra queue in a
 * family the application already asked for, which the application never sees,
 * so a reset cannot wait behind application work.  If the family is exhausted
 * -- the application asked for every queue it has -- fall back to sharing the
 * application's first queue, which is what this emulation did before and is
 * measurably correct but latency-coupled.  Returning an error here instead
 * would turn a slow device into no device at all. */
static VkResult
wrapper_query_reset_reserve_queue(struct wrapper_device *device,
                                  VkDeviceCreateInfo *info,
                                  VkDeviceQueueCreateInfo **queues_out,
                                  float **priorities_out)
{
   struct wrapper_physical_device *physical = device->physical;
   uint32_t count = 0;
   physical->dispatch_table.GetPhysicalDeviceQueueFamilyProperties(
      physical->dispatch_handle, &count, NULL);
   VkQueueFamilyProperties *families = calloc(count, sizeof(*families));
   if (!families)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   physical->dispatch_table.GetPhysicalDeviceQueueFamilyProperties(
      physical->dispatch_handle, &count, families);

   /* vkCmdResetQueryPool needs graphics or compute.  flags and pNext are
    * excluded because wrapper_create_device_queue routes those through
    * GetDeviceQueue2, and the shared-queue fallback compares raw handles. */
   int shareable = -1;
   for (uint32_t i = 0; i < info->queueCreateInfoCount; i++) {
      const VkDeviceQueueCreateInfo *q = &info->pQueueCreateInfos[i];
      uint32_t family = q->queueFamilyIndex;
      if (q->flags || q->pNext || family >= count || !q->queueCount ||
          !(families[family].queueFlags &
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)))
         continue;
      if (shareable < 0)
         shareable = i;

      uint32_t requested = 0;
      for (uint32_t j = 0; j < info->queueCreateInfoCount; j++)
         if (info->pQueueCreateInfos[j].queueFamilyIndex == family)
            requested += info->pQueueCreateInfos[j].queueCount;
      if (requested >= families[family].queueCount)
         continue;

      VkDeviceQueueCreateInfo *queues =
         malloc(info->queueCreateInfoCount * sizeof(*queues));
      float *priorities = malloc((q->queueCount + 1) * sizeof(*priorities));
      if (!queues || !priorities) {
         free(queues);
         free(priorities);
         free(families);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      memcpy(queues, info->pQueueCreateInfos,
             info->queueCreateInfoCount * sizeof(*queues));
      memcpy(priorities, q->pQueuePriorities, q->queueCount * sizeof(*priorities));
      priorities[q->queueCount] = 0.5f;
      queues[i].queueCount++;
      queues[i].pQueuePriorities = priorities;
      device->query_reset_queue_family = family;
      device->query_reset_queue_index = q->queueCount;
      device->query_reset_shared_queue = false;
      info->pQueueCreateInfos = queues;
      *queues_out = queues;
      *priorities_out = priorities;
      free(families);
      return VK_SUCCESS;
   }

   if (shareable >= 0) {
      device->query_reset_queue_family =
         info->pQueueCreateInfos[shareable].queueFamilyIndex;
      device->query_reset_queue_index = 0;
      device->query_reset_shared_queue = true;
      free(families);
      WRAPPER_LOG(info, "No spare queue for vkResetQueryPool emulation, "
                        "sharing the application queue in family %u",
                  device->query_reset_queue_family);
      return VK_SUCCESS;
   }

   free(families);
   WRAPPER_LOG(error, "vkResetQueryPool emulation requires a graphics or compute queue");
   return VK_ERROR_INITIALIZATION_FAILED;
}

static VkResult
wrapper_query_reset_init(struct wrapper_device *device)
{
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   VkDevice dev = device->dispatch_handle;
   dt->GetDeviceQueue(dev, device->query_reset_queue_family,
                      device->query_reset_queue_index, &device->query_reset_queue);

   VkResult result = dt->CreateCommandPool(dev, &(VkCommandPoolCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
               VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
      .queueFamilyIndex = device->query_reset_queue_family,
   }, NULL, &device->query_reset_pool);
   if (result != VK_SUCCESS)
      return result;

   result = dt->AllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo) {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = device->query_reset_pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   }, &device->query_reset_cmd);
   if (result != VK_SUCCESS)
      return result;

   result = dt->CreateFence(dev, &(VkFenceCreateInfo) {
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   }, NULL, &device->query_reset_fence);
   if (result == VK_SUCCESS)
      WRAPPER_LOG(info, "Emulating vkResetQueryPool on %s queue (family=%u index=%u)",
                  device->query_reset_shared_queue ? "the application's" : "a private",
                  device->query_reset_queue_family, device->query_reset_queue_index);
   return result;
}

static void
wrapper_query_reset_finish(struct wrapper_device *device)
{
   if (device->query_reset_fence)
      device->dispatch_table.DestroyFence(device->dispatch_handle,
                                          device->query_reset_fence, NULL);
   if (device->query_reset_pool)
      device->dispatch_table.DestroyCommandPool(device->dispatch_handle,
                                                device->query_reset_pool, NULL);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_ResetQueryPool(VkDevice _device, VkQueryPool queryPool,
                       uint32_t firstQuery, uint32_t queryCount)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   VkResult result;

   if (device->physical->base_supported_features.hostQueryReset) {
      dt->ResetQueryPool(device->dispatch_handle, queryPool, firstQuery, queryCount);
      return;
   }
   /* Not emulating and the driver has no host reset: the application cannot have
    * enabled the feature, because it was never advertised, so this is
    * unreachable through valid usage.  There is no entry point to forward to
    * either -- dispatch_table.ResetQueryPool is NULL on such a driver. */
   if (!queryCount || !device->query_reset_queue)
      return;

   simple_mtx_lock(&device->query_reset_mutex);
   if (vk_device_is_lost(&device->vk)) {
      simple_mtx_unlock(&device->query_reset_mutex);
      return;
   }
   result = dt->ResetCommandBuffer(device->query_reset_cmd, 0);
   if (result != VK_SUCCESS)
      goto fail;
   result = dt->BeginCommandBuffer(device->query_reset_cmd,
      &(VkCommandBufferBeginInfo) {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
         .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
      });
   if (result != VK_SUCCESS)
      goto fail;
   dt->CmdResetQueryPool(device->query_reset_cmd, queryPool, firstQuery, queryCount);
   result = dt->EndCommandBuffer(device->query_reset_cmd);
   if (result != VK_SUCCESS)
      goto fail;
   result = dt->ResetFences(device->dispatch_handle, 1, &device->query_reset_fence);
   if (result != VK_SUCCESS)
      goto fail;
   result = dt->QueueSubmit(device->query_reset_queue, 1, &(VkSubmitInfo) {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &device->query_reset_cmd,
   }, device->query_reset_fence);
   if (result != VK_SUCCESS)
      goto fail;
   result = dt->WaitForFences(device->dispatch_handle, 1,
                              &device->query_reset_fence, VK_TRUE, UINT64_MAX);
   if (result != VK_SUCCESS)
      goto fail;
   simple_mtx_unlock(&device->query_reset_mutex);
   return;

fail:
   vk_device_set_lost(&device->vk, "Host query reset emulation failed: %d", result);
   simple_mtx_unlock(&device->query_reset_mutex);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_DeviceWaitIdle(VkDevice _device)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   if (!device->query_reset_queue)
      return device->dispatch_table.DeviceWaitIdle(device->dispatch_handle);

   simple_mtx_lock(&device->query_reset_mutex);
   VkResult result = vk_device_is_lost(&device->vk) ? VK_ERROR_DEVICE_LOST :
      device->dispatch_table.DeviceWaitIdle(device->dispatch_handle);
   simple_mtx_unlock(&device->query_reset_mutex);
   return result;
}

static VkResult
wrapper_create_device_queue(struct wrapper_device *device,
                            const VkDeviceCreateInfo* pCreateInfo)
{
   const VkDeviceQueueCreateInfo *create_info;
   struct wrapper_queue *queue;
   VkResult result;

   for (int i = 0; i < pCreateInfo->queueCreateInfoCount; i++) {
      create_info = &pCreateInfo->pQueueCreateInfos[i];
      for (int j = 0; j < create_info->queueCount; j++) {
         queue = vk_zalloc(&device->vk.alloc, sizeof(*queue), 8,
                           VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (!queue)
            return VK_ERROR_OUT_OF_HOST_MEMORY;

         if (create_info->flags) {
            device->dispatch_table.GetDeviceQueue2(
               device->dispatch_handle,
               &(VkDeviceQueueInfo2) {
                  .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_INFO_2,
                  .flags = create_info->flags,
                  .queueFamilyIndex = create_info->queueFamilyIndex,
                  .queueIndex = j,
               },
               &queue->dispatch_handle);;
         } else {
            device->dispatch_table.GetDeviceQueue(
               device->dispatch_handle, create_info->queueFamilyIndex,
               j, &queue->dispatch_handle);
         }
         queue->device = device;

         result = vk_queue_init(&queue->vk, &device->vk, create_info, j);
         if (result != VK_SUCCESS) {
            vk_free(&device->vk.alloc, queue);
            return result;
         }
      }
   }

   return VK_SUCCESS;
}

static void
wrapper_create_null_resources(struct wrapper_device *device)
{
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   VkDevice dev = device->dispatch_handle;
   VkPhysicalDeviceMemoryProperties *mp = &device->physical->memory_properties;

   VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = 65536,
      .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
               VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   if (dt->CreateBuffer(dev, &bci, NULL, &device->null_buffer) != VK_SUCCESS) {
      device->null_buffer = VK_NULL_HANDLE;
      return;
   }
   VkMemoryRequirements mr;
   dt->GetBufferMemoryRequirements(dev, device->null_buffer, &mr);
   uint32_t mt = UINT32_MAX;
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
      if ((mr.memoryTypeBits & (1u << i)) &&
          (mp->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { mt = i; break; }
   if (mt == UINT32_MAX) return;
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size, .memoryTypeIndex = mt,
   };
   if (dt->AllocateMemory(dev, &mai, NULL, &device->null_buffer_memory) != VK_SUCCESS) {
      device->null_buffer_memory = VK_NULL_HANDLE;
      return;
   }
   dt->BindBufferMemory(dev, device->null_buffer, device->null_buffer_memory, 0);
   void *ptr = NULL;
   if (dt->MapMemory(dev, device->null_buffer_memory, 0, VK_WHOLE_SIZE, 0, &ptr) == VK_SUCCESS) {
      memset(ptr, 0, mr.size);
      dt->UnmapMemory(dev, device->null_buffer_memory);
   }

   /* The texel-buffer descriptors (uniform / storage texel buffer) name a buffer
    * view, not a buffer: a null one needs a view of its own.  Over the zero-filled
    * buffer an RGBA8 view reads (0, 0, 0, 0), which is what a null texel buffer
    * returns. */
   VkBufferViewCreateInfo bvci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
      .buffer = device->null_buffer, .format = VK_FORMAT_R8G8B8A8_UNORM,
      .offset = 0, .range = VK_WHOLE_SIZE,
   };
   if (dt->CreateBufferView(dev, &bvci, NULL, &device->null_buffer_view) != VK_SUCCESS)
      device->null_buffer_view = VK_NULL_HANDLE;

   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = { 1, 1, 1 }, .mipLevels = 1, .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   if (dt->CreateImage(dev, &ici, NULL, &device->null_image) == VK_SUCCESS) {
      VkMemoryRequirements imr;
      dt->GetImageMemoryRequirements(dev, device->null_image, &imr);
      uint32_t imt = UINT32_MAX;
      for (uint32_t i = 0; i < mp->memoryTypeCount; i++)
         if (imr.memoryTypeBits & (1u << i)) { imt = i; break; }
      VkMemoryAllocateInfo imai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = imr.size, .memoryTypeIndex = imt,
      };
      if (imt != UINT32_MAX &&
          dt->AllocateMemory(dev, &imai, NULL, &device->null_image_memory) == VK_SUCCESS) {
         dt->BindImageMemory(dev, device->null_image, device->null_image_memory, 0);
         VkImageViewCreateInfo vci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = device->null_image, .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
         };
         if (dt->CreateImageView(dev, &vci, NULL, &device->null_image_view) != VK_SUCCESS)
            device->null_image_view = VK_NULL_HANDLE;
      } else {
         device->null_image_memory = VK_NULL_HANDLE;
      }
   } else {
      device->null_image = VK_NULL_HANDLE;
   }
   VkSamplerCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
   if (dt->CreateSampler(dev, &sci, NULL, &device->null_sampler) != VK_SUCCESS)
      device->null_sampler = VK_NULL_HANDLE;
}

/* Releases everything wrapper_create_null_resources() made.  They were created
 * through the driver dispatch table with no allocator, so they are released the
 * same way, and before the driver device itself goes away.  They were never
 * destroyed before, so every device that emulated nullDescriptor leaked a
 * buffer, an image, a view, a sampler and two memory objects (reported by the
 * validation layer at vkDestroyDevice). */
static void
wrapper_destroy_null_resources(struct wrapper_device *device)
{
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   VkDevice dev = device->dispatch_handle;

   if (device->null_sampler != VK_NULL_HANDLE)
      dt->DestroySampler(dev, device->null_sampler, NULL);
   if (device->null_image_view != VK_NULL_HANDLE)
      dt->DestroyImageView(dev, device->null_image_view, NULL);
   if (device->null_image != VK_NULL_HANDLE)
      dt->DestroyImage(dev, device->null_image, NULL);
   if (device->null_image_memory != VK_NULL_HANDLE)
      dt->FreeMemory(dev, device->null_image_memory, NULL);
   if (device->null_buffer_view != VK_NULL_HANDLE)
      dt->DestroyBufferView(dev, device->null_buffer_view, NULL);
   if (device->null_buffer != VK_NULL_HANDLE)
      dt->DestroyBuffer(dev, device->null_buffer, NULL);
   if (device->null_buffer_memory != VK_NULL_HANDLE)
      dt->FreeMemory(dev, device->null_buffer_memory, NULL);

   device->null_sampler = VK_NULL_HANDLE;
   device->null_buffer_view = VK_NULL_HANDLE;
   device->null_image_view = VK_NULL_HANDLE;
   device->null_image = VK_NULL_HANDLE;
   device->null_image_memory = VK_NULL_HANDLE;
   device->null_buffer = VK_NULL_HANDLE;
   device->null_buffer_memory = VK_NULL_HANDLE;
}

/* What a descriptor of a given type names, as far as a null resource is concerned.
 * The types that name no resource (inline uniform blocks, acceleration
 * structures, ...) have no null form and are never touched. */
enum wrapper_descriptor_kind {
   WRAPPER_DESC_NONE,
   WRAPPER_DESC_BUFFER,         /* VkDescriptorBufferInfo */
   WRAPPER_DESC_IMAGE,          /* VkDescriptorImageInfo  */
   WRAPPER_DESC_TEXEL_BUFFER,   /* VkBufferView           */
};

static enum wrapper_descriptor_kind
wrapper_descriptor_kind_of(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return WRAPPER_DESC_BUFFER;
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return WRAPPER_DESC_IMAGE;
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return WRAPPER_DESC_TEXEL_BUFFER;
   default:
      return WRAPPER_DESC_NONE;
   }
}

/* With the full emulation every null resource is replaced; with a native
 * nullDescriptor only the texel buffer views are (null_texel_fixup). */
static bool
wrapper_null_replaces(const struct wrapper_device *device, enum wrapper_descriptor_kind kind)
{
   return device->emulate_null_descriptor || kind == WRAPPER_DESC_TEXEL_BUFFER;
}

/* Size of one element of the application's data for a descriptor update template
 * entry of this type (0: the entry holds no resource handle). */
static size_t
wrapper_descriptor_data_size(VkDescriptorType type)
{
   switch (wrapper_descriptor_kind_of(type)) {
   case WRAPPER_DESC_BUFFER:       return sizeof(VkDescriptorBufferInfo);
   case WRAPPER_DESC_IMAGE:        return sizeof(VkDescriptorImageInfo);
   case WRAPPER_DESC_TEXEL_BUFFER: return sizeof(VkBufferView);
   default:                        return 0;
   }
}

/* Does this image descriptor name a null resource?  Only the members the
 * descriptor type reads count: the image view of a sampler, or the sampler of a
 * sampled image, is ignored by the driver. */
static bool
wrapper_image_info_is_null(VkDescriptorType type, const VkDescriptorImageInfo *ii)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
      return ii->sampler == VK_NULL_HANDLE;
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
      return ii->imageView == VK_NULL_HANDLE || ii->sampler == VK_NULL_HANDLE;
   default:
      return ii->imageView == VK_NULL_HANDLE;
   }
}

static void
wrapper_image_info_replace_null(const struct wrapper_device *device, VkDescriptorType type,
                                VkDescriptorImageInfo *ii)
{
   if (type != VK_DESCRIPTOR_TYPE_SAMPLER && ii->imageView == VK_NULL_HANDLE) {
      ii->imageView = device->null_image_view;
      ii->imageLayout = VK_IMAGE_LAYOUT_GENERAL;
   }
   if ((type == VK_DESCRIPTOR_TYPE_SAMPLER ||
        type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) &&
       ii->sampler == VK_NULL_HANDLE)
      ii->sampler = device->null_sampler;
}

static void
wrapper_buffer_info_replace_null(const struct wrapper_device *device, VkDescriptorBufferInfo *bi)
{
   if (bi->buffer == VK_NULL_HANDLE) {
      bi->buffer = device->null_buffer;
      bi->offset = 0;
      bi->range = VK_WHOLE_SIZE;
   }
}

/* Does one of the writes name a null resource that the nullDescriptor emulation
 * has to replace?  These are exactly the cases the replacement below changes, so
 * a call for which this says no reaches the driver as the application made it.
 * Descriptor updates are among the busiest calls a D3D translation layer makes
 * (vkd3d-proton writes one descriptor per view it creates) and a null resource is
 * the exception, so the common call must not allocate anything. */
static bool
wrapper_writes_hold_null(const struct wrapper_device *device,
                         const VkWriteDescriptorSet *writes, uint32_t count)
{
   for (uint32_t i = 0; i < count; i++) {
      const VkWriteDescriptorSet *w = &writes[i];
      const uint32_t n = w->descriptorCount;

      if (!wrapper_null_replaces(device, wrapper_descriptor_kind_of(w->descriptorType)))
         continue;

      switch (wrapper_descriptor_kind_of(w->descriptorType)) {
      case WRAPPER_DESC_BUFFER:
         for (uint32_t j = 0; w->pBufferInfo && j < n; j++)
            if (w->pBufferInfo[j].buffer == VK_NULL_HANDLE)
               return true;
         break;
      case WRAPPER_DESC_IMAGE:
         for (uint32_t j = 0; w->pImageInfo && j < n; j++)
            if (wrapper_image_info_is_null(w->descriptorType, &w->pImageInfo[j]))
               return true;
         break;
      case WRAPPER_DESC_TEXEL_BUFFER:
         for (uint32_t j = 0; w->pTexelBufferView && j < n; j++)
            if (w->pTexelBufferView[j] == VK_NULL_HANDLE)
               return true;
         break;
      default:
         break;
      }
   }

   return false;
}

/* A copy of the writes with every null resource swapped for the canonical zero
 * resource, to be released with wrapper_free_writes_without_null(); NULL when the
 * copy could not be made (out of memory), in which case the caller passes the
 * application's own array on as it is. A resource array that cannot be copied
 * stays as the application made it. */
static VkWriteDescriptorSet *
wrapper_writes_without_null(const struct wrapper_device *device, uint32_t count,
                            const VkWriteDescriptorSet *src)
{
   VkWriteDescriptorSet *writes = malloc(sizeof(VkWriteDescriptorSet) * count);

   if (!writes)
      return NULL;
   memcpy(writes, src, sizeof(VkWriteDescriptorSet) * count);

   for (uint32_t i = 0; i < count; i++) {
      const VkWriteDescriptorSet *w = &src[i];
      const uint32_t n = w->descriptorCount;

      if (!wrapper_null_replaces(device, wrapper_descriptor_kind_of(w->descriptorType)))
         continue;

      switch (wrapper_descriptor_kind_of(w->descriptorType)) {
      case WRAPPER_DESC_BUFFER: {
         VkDescriptorBufferInfo *bi = w->pBufferInfo ? malloc(sizeof(*bi) * n) : NULL;
         if (!bi)
            break;
         memcpy(bi, w->pBufferInfo, sizeof(*bi) * n);
         for (uint32_t j = 0; j < n; j++)
            wrapper_buffer_info_replace_null(device, &bi[j]);
         writes[i].pBufferInfo = bi;
         break;
      }
      case WRAPPER_DESC_IMAGE: {
         VkDescriptorImageInfo *ii = w->pImageInfo ? malloc(sizeof(*ii) * n) : NULL;
         if (!ii)
            break;
         memcpy(ii, w->pImageInfo, sizeof(*ii) * n);
         for (uint32_t j = 0; j < n; j++)
            wrapper_image_info_replace_null(device, w->descriptorType, &ii[j]);
         writes[i].pImageInfo = ii;
         break;
      }
      case WRAPPER_DESC_TEXEL_BUFFER: {
         VkBufferView *tv = w->pTexelBufferView ? malloc(sizeof(*tv) * n) : NULL;
         if (!tv)
            break;
         memcpy(tv, w->pTexelBufferView, sizeof(*tv) * n);
         for (uint32_t j = 0; j < n; j++)
            if (tv[j] == VK_NULL_HANDLE)
               tv[j] = device->null_buffer_view;
         writes[i].pTexelBufferView = tv;
         break;
      }
      default:
         break;
      }
   }

   return writes;
}

static void
wrapper_free_writes_without_null(VkWriteDescriptorSet *writes, uint32_t count,
                                 const VkWriteDescriptorSet *src)
{
   for (uint32_t i = 0; i < count; i++) {
      if (writes[i].pBufferInfo != src[i].pBufferInfo)
         free((void *)writes[i].pBufferInfo);
      if (writes[i].pImageInfo != src[i].pImageInfo)
         free((void *)writes[i].pImageInfo);
      if (writes[i].pTexelBufferView != src[i].pTexelBufferView)
         free((void *)writes[i].pTexelBufferView);
   }
   free(writes);
}

/* The writes a driver call has to be given: the application's own array when
 * nothing in it is null (or the emulation is off), else a copy made by
 * wrapper_writes_without_null() in *copy, which the caller releases once the
 * driver call is over. */
static const VkWriteDescriptorSet *
wrapper_writes_for_driver(const struct wrapper_device *device, uint32_t count,
                          const VkWriteDescriptorSet *writes, VkWriteDescriptorSet **copy)
{
   *copy = NULL;
   if ((!device->emulate_null_descriptor && !device->null_texel_fixup) || count == 0 ||
       !wrapper_writes_hold_null(device, writes, count))
      return writes;
   *copy = wrapper_writes_without_null(device, count, writes);
   return *copy ? *copy : writes;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_UpdateDescriptorSets(VkDevice _device, uint32_t descriptorWriteCount,
                             const VkWriteDescriptorSet *pDescriptorWrites,
                             uint32_t descriptorCopyCount,
                             const VkCopyDescriptorSet *pDescriptorCopies)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkWriteDescriptorSet *copy;
   const VkWriteDescriptorSet *writes =
      wrapper_writes_for_driver(device, descriptorWriteCount, pDescriptorWrites, &copy);

   device->dispatch_table.UpdateDescriptorSets(device->dispatch_handle,
      descriptorWriteCount, writes, descriptorCopyCount, pDescriptorCopies);
   if (copy)
      wrapper_free_writes_without_null(copy, descriptorWriteCount, pDescriptorWrites);
}

/* ---- descriptor update templates
 *
 * A template reads its descriptors from the application's own memory, laid out
 * as the template says (offset and stride of every entry), so a null resource in
 * that data can only be found by knowing the entries.  The entries that name a
 * resource are remembered when the template is created (only while the
 * nullDescriptor emulation is on); an update whose data holds no null resource is
 * passed on as it is, one that holds some goes to the driver as a patched copy. */
struct wrapper_null_template_entry {
   VkDescriptorType type;
   uint32_t count;
   size_t offset;
   size_t stride;
};

struct wrapper_null_template {
   uint32_t entry_count;
   size_t extent;                                  /* bytes of the data the entries read */
   struct wrapper_null_template_entry entries[];
};

/* Where the data of one template entry ends (offset of the first byte past it);
 * false for a descriptor type this code does not know the size of. */
static bool
wrapper_template_entry_end(const VkDescriptorUpdateTemplateEntry *e, size_t *end)
{
   size_t size;

   switch (e->descriptorType) {
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      /* descriptorCount counts bytes here, and the bytes follow one another */
      *end = e->offset + e->descriptorCount;
      return true;
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_NV:
      size = sizeof(uint64_t);
      break;
   default:
      size = wrapper_descriptor_data_size(e->descriptorType);
      if (!size)
         return false;
      break;
   }
   *end = e->descriptorCount ?
          e->offset + (size_t)(e->descriptorCount - 1) * e->stride + size : e->offset;
   return true;
}

/* Remember the entries of a template that name a resource.  A template with none
 * is not recorded, and its updates cost nothing; neither is one with a descriptor
 * type of an extension this code knows nothing about (the size of its data is
 * unknown, so no copy of it could be made). */
static void
wrapper_null_template_record(struct wrapper_device *device,
                             const VkDescriptorUpdateTemplateCreateInfo *ci,
                             VkDescriptorUpdateTemplate tpl)
{
   struct wrapper_null_template *rec;
   uint32_t n = 0;

   if (!device->null_template_table || tpl == VK_NULL_HANDLE)
      return;
   for (uint32_t i = 0; i < ci->descriptorUpdateEntryCount; i++) {
      const VkDescriptorUpdateTemplateEntry *e = &ci->pDescriptorUpdateEntries[i];
      size_t end;

      if (!wrapper_template_entry_end(e, &end))
         return;
      if (e->descriptorCount && wrapper_descriptor_data_size(e->descriptorType))
         n++;
   }
   if (n == 0)
      return;

   rec = malloc(sizeof(*rec) + sizeof(rec->entries[0]) * n);
   if (!rec)
      return;
   rec->entry_count = 0;
   rec->extent = 0;
   for (uint32_t i = 0; i < ci->descriptorUpdateEntryCount; i++) {
      const VkDescriptorUpdateTemplateEntry *e = &ci->pDescriptorUpdateEntries[i];
      size_t end = 0;

      /* the copy has to hold everything the driver reads, inline uniform data included */
      wrapper_template_entry_end(e, &end);
      if (end > rec->extent)
         rec->extent = end;
      if (!e->descriptorCount || !wrapper_descriptor_data_size(e->descriptorType))
         continue;
      rec->entries[rec->entry_count].type = e->descriptorType;
      rec->entries[rec->entry_count].count = e->descriptorCount;
      rec->entries[rec->entry_count].offset = e->offset;
      rec->entries[rec->entry_count].stride = e->stride;
      rec->entry_count++;
   }

   simple_mtx_lock(&device->null_template_mutex);
   _mesa_hash_table_u64_insert(device->null_template_table, (uint64_t)tpl, rec);
   simple_mtx_unlock(&device->null_template_mutex);
}

static void
wrapper_null_template_forget(struct wrapper_device *device, VkDescriptorUpdateTemplate tpl)
{
   struct wrapper_null_template *rec;

   if (!device->null_template_table || tpl == VK_NULL_HANDLE)
      return;
   simple_mtx_lock(&device->null_template_mutex);
   rec = _mesa_hash_table_u64_search(device->null_template_table, (uint64_t)tpl);
   if (rec)
      _mesa_hash_table_u64_remove(device->null_template_table, (uint64_t)tpl);
   simple_mtx_unlock(&device->null_template_mutex);
   free(rec);
}

/* The element j of an entry in the application's data.  The application's memory
 * is only assumed to be aligned for bytes (the template gives byte offsets), so
 * elements are read and written with memcpy. */
static bool
wrapper_template_element_is_null(const struct wrapper_null_template_entry *e,
                                 const uint8_t *data, uint32_t j)
{
   const uint8_t *el = data + e->offset + (size_t)j * e->stride;

   switch (wrapper_descriptor_kind_of(e->type)) {
   case WRAPPER_DESC_BUFFER: {
      VkDescriptorBufferInfo bi;
      memcpy(&bi, el, sizeof(bi));
      return bi.buffer == VK_NULL_HANDLE;
   }
   case WRAPPER_DESC_IMAGE: {
      VkDescriptorImageInfo ii;
      memcpy(&ii, el, sizeof(ii));
      return wrapper_image_info_is_null(e->type, &ii);
   }
   case WRAPPER_DESC_TEXEL_BUFFER: {
      VkBufferView bv;
      memcpy(&bv, el, sizeof(bv));
      return bv == VK_NULL_HANDLE;
   }
   default:
      return false;
   }
}

static void
wrapper_template_element_replace_null(const struct wrapper_device *device,
                                      const struct wrapper_null_template_entry *e,
                                      uint8_t *data, uint32_t j)
{
   uint8_t *el = data + e->offset + (size_t)j * e->stride;

   if (!wrapper_null_replaces(device, wrapper_descriptor_kind_of(e->type)))
      return;

   switch (wrapper_descriptor_kind_of(e->type)) {
   case WRAPPER_DESC_BUFFER: {
      VkDescriptorBufferInfo bi;
      memcpy(&bi, el, sizeof(bi));
      wrapper_buffer_info_replace_null(device, &bi);
      memcpy(el, &bi, sizeof(bi));
      break;
   }
   case WRAPPER_DESC_IMAGE: {
      VkDescriptorImageInfo ii;
      memcpy(&ii, el, sizeof(ii));
      wrapper_image_info_replace_null(device, e->type, &ii);
      memcpy(el, &ii, sizeof(ii));
      break;
   }
   case WRAPPER_DESC_TEXEL_BUFFER: {
      VkBufferView bv;
      memcpy(&bv, el, sizeof(bv));
      if (bv == VK_NULL_HANDLE)
         bv = device->null_buffer_view;
      memcpy(el, &bv, sizeof(bv));
      break;
   }
   default:
      break;
   }
}

/* A malloc'ed copy of the application's template data with every null resource
 * replaced -- or NULL when the data holds none, the template is not one the
 * emulation recorded, or the copy could not be made (then the application's own
 * data is passed on).  The record is read after the lock is dropped: destroying a
 * template while it is being used is not allowed. */
static void *
wrapper_template_data_without_null(struct wrapper_device *device, VkDescriptorUpdateTemplate tpl,
                                   const void *pData)
{
   const struct wrapper_null_template *rec;
   uint8_t *copy;
   uint32_t i, j;

   if (!device->null_template_table || !pData)
      return NULL;
   simple_mtx_lock(&device->null_template_mutex);
   rec = _mesa_hash_table_u64_search(device->null_template_table, (uint64_t)tpl);
   simple_mtx_unlock(&device->null_template_mutex);
   if (!rec)
      return NULL;

   for (i = 0; i < rec->entry_count; i++) {
      if (!wrapper_null_replaces(device, wrapper_descriptor_kind_of(rec->entries[i].type)))
         continue;
      for (j = 0; j < rec->entries[i].count; j++)
         if (wrapper_template_element_is_null(&rec->entries[i], pData, j))
            break;
      if (j < rec->entries[i].count)
         break;
   }
   if (i == rec->entry_count)
      return NULL;

   copy = malloc(rec->extent);
   if (!copy)
      return NULL;
   memcpy(copy, pData, rec->extent);
   for (i = 0; i < rec->entry_count; i++)
      for (j = 0; j < rec->entries[i].count; j++)
         wrapper_template_element_replace_null(device, &rec->entries[i], copy, j);
   return copy;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_UpdateDescriptorSetWithTemplate(VkDevice _device, VkDescriptorSet descriptorSet,
                                        VkDescriptorUpdateTemplate descriptorUpdateTemplate,
                                        const void *pData)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   PFN_vkUpdateDescriptorSetWithTemplate upd =
      dt->UpdateDescriptorSetWithTemplate ? dt->UpdateDescriptorSetWithTemplate
                                          : dt->UpdateDescriptorSetWithTemplateKHR;
   void *copy = wrapper_template_data_without_null(device, descriptorUpdateTemplate, pData);

   upd(device->dispatch_handle, descriptorSet, descriptorUpdateTemplate, copy ? copy : pData);
   free(copy);
}

/* Vertex-buffer bindings that fit in the caller's stack frame: a device has at
 * most maxVertexInputBindings (32 on the drivers this wrapper runs on) of them. */
#define WRAPPER_VERTEX_BINDINGS_ON_STACK 32

/* With the nullDescriptor emulation, the buffer list with every VK_NULL_HANDLE
 * replaced by the canonical zero buffer -- or NULL when the list holds none (or
 * the emulation is off), in which case the application's own array is passed on
 * untouched.  Binding vertex buffers happens for nearly every draw state change,
 * and a null binding is the exception, so the common call allocates nothing; a
 * list that does hold one is built in `stack` when it fits, else in *heap (which
 * the caller frees). */
static VkBuffer *
wrapper_vertex_buffers_without_null(const struct wrapper_device *device,
                                    const VkBuffer *pBuffers, uint32_t count,
                                    VkBuffer *stack, VkBuffer **heap)
{
   VkBuffer *bufs;
   uint32_t i;

   *heap = NULL;
   if (!device->emulate_null_descriptor || !pBuffers)
      return NULL;

   for (i = 0; i < count; i++)
      if (pBuffers[i] == VK_NULL_HANDLE)
         break;
   if (i == count)
      return NULL;

   if (count <= WRAPPER_VERTEX_BINDINGS_ON_STACK) {
      bufs = stack;
   } else {
      bufs = malloc(sizeof(VkBuffer) * count);
      if (!bufs)
         return NULL;
      *heap = bufs;
   }

   for (i = 0; i < count; i++)
      bufs[i] = pBuffers[i] ? pBuffers[i] : device->null_buffer;
   return bufs;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                             uint32_t bindingCount, const VkBuffer *pBuffers,
                             const VkDeviceSize *pOffsets, const VkDeviceSize *pSizes,
                             const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;
   VkBuffer stack_bufs[WRAPPER_VERTEX_BINDINGS_ON_STACK];
   VkBuffer *heap_bufs = NULL;
   VkBuffer *bufs = wrapper_vertex_buffers_without_null(device, pBuffers, bindingCount,
                                                        stack_bufs, &heap_bufs);
   if (device->dispatch_table.CmdBindVertexBuffers2)
      device->dispatch_table.CmdBindVertexBuffers2(wcb->dispatch_handle,
         firstBinding, bindingCount, bufs ? bufs : pBuffers, pOffsets, pSizes,
         pStrides);
   else if (wrapper_lowers_core13(device) &&
            device->dispatch_table.CmdBindVertexBuffers2EXT)
      device->dispatch_table.CmdBindVertexBuffers2EXT(wcb->dispatch_handle,
         firstBinding, bindingCount, bufs ? bufs : pBuffers, pOffsets, pSizes,
         pStrides);
   free(heap_bufs);
}

/* Core 1.3 dynamic state may be supplied by EXT_extended_dynamic_state{,2} on
 * an older base driver. Define only the core names: Mesa aliases core and EXT in
 * its public dispatch table, so defining both would register the same slot
 * twice. */
VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetCullMode(VkCommandBuffer commandBuffer, VkCullModeFlags cullMode)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetCullMode)
      wcb->device->dispatch_table.CmdSetCullMode(wcb->dispatch_handle, cullMode);
   else if (wcb->device->dispatch_table.CmdSetCullModeEXT)
      wcb->device->dispatch_table.CmdSetCullModeEXT(wcb->dispatch_handle, cullMode);
   wcb->emu_cull = cullMode;
   wrapper_emu_face_apply(wcb);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetFrontFace(VkCommandBuffer commandBuffer, VkFrontFace frontFace)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetFrontFace)
      wcb->device->dispatch_table.CmdSetFrontFace(wcb->dispatch_handle, frontFace);
   else if (wcb->device->dispatch_table.CmdSetFrontFaceEXT)
      wcb->device->dispatch_table.CmdSetFrontFaceEXT(wcb->dispatch_handle, frontFace);
   wcb->emu_front = frontFace;
   wrapper_emu_face_apply(wcb);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetPrimitiveTopology(VkCommandBuffer commandBuffer,
                                VkPrimitiveTopology primitiveTopology)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetPrimitiveTopology)
      wcb->device->dispatch_table.CmdSetPrimitiveTopology(
         wcb->dispatch_handle, primitiveTopology);
   else if (wrapper_lowers_core13(wcb->device) &&
            wcb->device->dispatch_table.CmdSetPrimitiveTopologyEXT)
      wcb->device->dispatch_table.CmdSetPrimitiveTopologyEXT(
         wcb->dispatch_handle, primitiveTopology);
}



VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetDepthTestEnable(VkCommandBuffer commandBuffer,
                              VkBool32 depthTestEnable)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetDepthTestEnable)
      wcb->device->dispatch_table.CmdSetDepthTestEnable(
         wcb->dispatch_handle, depthTestEnable);
   else if (wrapper_lowers_core13(wcb->device) &&
            wcb->device->dispatch_table.CmdSetDepthTestEnableEXT)
      wcb->device->dispatch_table.CmdSetDepthTestEnableEXT(
         wcb->dispatch_handle, depthTestEnable);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetDepthWriteEnable(VkCommandBuffer commandBuffer,
                               VkBool32 depthWriteEnable)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetDepthWriteEnable)
      wcb->device->dispatch_table.CmdSetDepthWriteEnable(
         wcb->dispatch_handle, depthWriteEnable);
   else if (wrapper_lowers_core13(wcb->device) &&
            wcb->device->dispatch_table.CmdSetDepthWriteEnableEXT)
      wcb->device->dispatch_table.CmdSetDepthWriteEnableEXT(
         wcb->dispatch_handle, depthWriteEnable);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetDepthCompareOp(VkCommandBuffer commandBuffer,
                             VkCompareOp depthCompareOp)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetDepthCompareOp)
      wcb->device->dispatch_table.CmdSetDepthCompareOp(
         wcb->dispatch_handle, depthCompareOp);
   else if (wrapper_lowers_core13(wcb->device) &&
            wcb->device->dispatch_table.CmdSetDepthCompareOpEXT)
      wcb->device->dispatch_table.CmdSetDepthCompareOpEXT(
         wcb->dispatch_handle, depthCompareOp);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetStencilTestEnable(VkCommandBuffer commandBuffer,
                                VkBool32 stencilTestEnable)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetStencilTestEnable)
      wcb->device->dispatch_table.CmdSetStencilTestEnable(
         wcb->dispatch_handle, stencilTestEnable);
   else if (wrapper_lowers_core13(wcb->device) &&
            wcb->device->dispatch_table.CmdSetStencilTestEnableEXT)
      wcb->device->dispatch_table.CmdSetStencilTestEnableEXT(
         wcb->dispatch_handle, stencilTestEnable);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetStencilOp(VkCommandBuffer commandBuffer,
                        VkStencilFaceFlags faceMask, VkStencilOp failOp,
                        VkStencilOp passOp, VkStencilOp depthFailOp,
                        VkCompareOp compareOp)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetStencilOp)
      wcb->device->dispatch_table.CmdSetStencilOp(
         wcb->dispatch_handle, faceMask, failOp, passOp, depthFailOp, compareOp);
   else if (wrapper_lowers_core13(wcb->device) &&
            wcb->device->dispatch_table.CmdSetStencilOpEXT)
      wcb->device->dispatch_table.CmdSetStencilOpEXT(
         wcb->dispatch_handle, faceMask, failOp, passOp, depthFailOp, compareOp);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetRasterizerDiscardEnable(VkCommandBuffer commandBuffer,
                                      VkBool32 rasterizerDiscardEnable)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetRasterizerDiscardEnable)
      wcb->device->dispatch_table.CmdSetRasterizerDiscardEnable(
         wcb->dispatch_handle, rasterizerDiscardEnable);
   else if (wrapper_lowers_core13(wcb->device) &&
            wcb->device->dispatch_table.CmdSetRasterizerDiscardEnableEXT)
      wcb->device->dispatch_table.CmdSetRasterizerDiscardEnableEXT(
         wcb->dispatch_handle, rasterizerDiscardEnable);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetDepthBiasEnable(VkCommandBuffer commandBuffer,
                              VkBool32 depthBiasEnable)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetDepthBiasEnable)
      wcb->device->dispatch_table.CmdSetDepthBiasEnable(
         wcb->dispatch_handle, depthBiasEnable);
   else if (wrapper_lowers_core13(wcb->device) &&
            wcb->device->dispatch_table.CmdSetDepthBiasEnableEXT)
      wcb->device->dispatch_table.CmdSetDepthBiasEnableEXT(
         wcb->dispatch_handle, depthBiasEnable);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetPrimitiveRestartEnable(VkCommandBuffer commandBuffer,
                                     VkBool32 primitiveRestartEnable)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdSetPrimitiveRestartEnable)
      wcb->device->dispatch_table.CmdSetPrimitiveRestartEnable(
         wcb->dispatch_handle, primitiveRestartEnable);
   else if (wrapper_lowers_core13(wcb->device) &&
            wcb->device->dispatch_table.CmdSetPrimitiveRestartEnableEXT)
      wcb->device->dispatch_table.CmdSetPrimitiveRestartEnableEXT(
         wcb->dispatch_handle, primitiveRestartEnable);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdBindVertexBuffers(VkCommandBuffer commandBuffer, uint32_t firstBinding,
                            uint32_t bindingCount, const VkBuffer *pBuffers,
                            const VkDeviceSize *pOffsets)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;
   VkBuffer stack_bufs[WRAPPER_VERTEX_BINDINGS_ON_STACK];
   VkBuffer *heap_bufs = NULL;
   VkBuffer *bufs = wrapper_vertex_buffers_without_null(device, pBuffers, bindingCount,
                                                        stack_bufs, &heap_bufs);
   device->dispatch_table.CmdBindVertexBuffers(wcb->dispatch_handle, firstBinding,
      bindingCount, bufs ? bufs : pBuffers, pOffsets);
   free(heap_bufs);
}


static const char *
wrapper_driver_id_str(VkDriverId id)
{
   switch (id) {
   case VK_DRIVER_ID_ARM_PROPRIETARY:         return "ARM (Mali)";
   case VK_DRIVER_ID_QUALCOMM_PROPRIETARY:    return "Qualcomm (Adreno)";
   case VK_DRIVER_ID_SAMSUNG_PROPRIETARY:     return "Samsung (Xclipse)";
   case VK_DRIVER_ID_MESA_TURNIP:             return "Mesa Turnip (Adreno)";
   case VK_DRIVER_ID_IMAGINATION_PROPRIETARY: return "Imagination (PowerVR)";
   default:                                   return "other/unknown";
   }
}

/* WRAPPER_DIAG=1 emits a self-contained device-capabilities report — to
 * stderr (so it lands in logcat) and to a file (WRAPPER_DIAG_FILE, or
 * $TMPDIR/wrapper_diag.txt) a user can share. It reports what the device
 * NATIVELY supports vs what the wrapper advertises to the D3D layer, so a
 * failing game on any device can be diagnosed from the report alone. Pair it
 * with app-side VKD3D_DEBUG=warn / DXVK_LOG_LEVEL=info / WINEDEBUG=+vulkan. */
static void
wrapper_emit_diag(struct wrapper_physical_device *pdev,
                  const VkDeviceCreateInfo *ci, VkResult result)
{
   const char *en = getenv(WRAPPER_ENV_DIAG);
   if (!en || !atoi(en))
      return;

   /* Report file lives in the container tmp dir, one per game (unique by app
    * name) so multiple games don't clobber each other. WRAPPER_DIAG_FILE
    * overrides the full path. */
   char tag[128], defpath[512];
   /* Prefer the app id passed by the launcher (WRAPPER_DIAG_APPID); fall back
    * to the executable name so the file is still unique per game either way. */
   const char *app = getenv(WRAPPER_ENV_DIAG_APPID);
   if (!app || !app[0]) {
      app = pdev->instance->vk.app_info.app_name;
      if (!app || !app[0])
         app = "unknown";
      const char *bslash = strrchr(app, '\\');   /* strip Windows/Unix path */
      if (bslash) app = bslash + 1;
      const char *fslash = strrchr(app, '/');
      if (fslash) app = fslash + 1;
   }
   size_t j = 0;
   for (size_t i = 0; app[i] && j < sizeof(tag) - 1; i++) {
      char c = app[i];
      int ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
               (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
      tag[j++] = ok ? c : '_';
   }
   tag[j] = 0;
   snprintf(defpath, sizeof(defpath),
            "/data/data/app.gamenative/files/imagefs/usr/tmp/wrapper_diag_%s.txt", tag);
   const char *path = getenv(WRAPPER_ENV_DIAG_FILE) ? getenv(WRAPPER_ENV_DIAG_FILE) : defpath;

   /* Put EVERYTHING needed to diagnose a failing game in ONE shareable file. For
    * a D3D engine, redirect this process's stdout+stderr into the diag file once,
    * so the vkd3d/DXVK/wine output that actually explains the failure
    * (Heap-too-small, device-lost, format rejects, crashes) is captured in the
    * same file as the wrapper's capability report below — instead of only the
    * wrapper's half. Non-D3D processes (zink infra) stay on stderr/logcat, so the
    * file is just the D3D process. usr/tmp is recreated per launch. */
   {
      const char *e = pdev->instance->vk.app_info.engine_name;
      static int redirected = 0;
      if (!redirected && e && (strstr(e, "DXVK") || strstr(e, "vkd3d"))) {
         redirected = 1;
         int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
         if (fd >= 0) {
            dup2(fd, 1);   /* stdout: vkd3d/wine 'System.out' errors */
            dup2(fd, 2);   /* stderr */
            if (fd > 2) close(fd);
            setvbuf(stdout, NULL, _IONBF, 0);
            setvbuf(stderr, NULL, _IONBF, 0);
         }
      }
   }

#define D(...) fprintf(stderr, "[WRAPPER_DIAG] " __VA_ARGS__)

   const VkPhysicalDeviceProperties *p = &pdev->properties2.properties;
   const char *eng = pdev->instance->vk.app_info.engine_name
      ? pdev->instance->vk.app_info.engine_name : "";
   uint32_t ev = pdev->instance->vk.app_info.engine_version;
   char detected[64];
   if (strstr(eng, "DXVK"))
      snprintf(detected, sizeof(detected), "DXVK %u.%u.%u",
               VK_VERSION_MAJOR(ev), VK_VERSION_MINOR(ev), VK_VERSION_PATCH(ev));
   else if (strstr(eng, "vkd3d"))
      snprintf(detected, sizeof(detected), "vkd3d %u.%u.%u",
               VK_VERSION_MAJOR(ev), VK_VERSION_MINOR(ev), VK_VERSION_PATCH(ev));
   else
      snprintf(detected, sizeof(detected), "native/other");

   D("\n================ WRAPPER DIAGNOSTICS ================\n");
   D("build: %s %s\n", __DATE__, __TIME__);
   D("device: %s\n", p->deviceName);
   D("  driver=%s (driverID=%u)  driverVersion=0x%08x  apiVersion=%u.%u.%u\n",
     wrapper_driver_id_str(pdev->driver_properties.driverID),
     pdev->driver_properties.driverID, p->driverVersion,
     VK_VERSION_MAJOR(p->apiVersion), VK_VERSION_MINOR(p->apiVersion),
     VK_VERSION_PATCH(p->apiVersion));
   D("  vendorID=0x%04x deviceID=0x%04x\n", p->vendorID, p->deviceID);
   D("engine: '%s' -> detected %s (app '%s')\n", eng, detected,
     pdev->instance->vk.app_info.app_name ? pdev->instance->vk.app_info.app_name : "");
   D("--- native capabilities (what THIS device actually has) ---\n");
   D("  textureCompressionBC       : %d\n", pdev->base_supported_features.textureCompressionBC);
   D("  textureCompressionASTC_LDR : %d\n", pdev->base_supported_features.textureCompressionASTC_LDR);
   D("  robustBufferAccess2        : %d\n", pdev->base_supported_features.robustBufferAccess2);
   D("  nullDescriptor             : %d\n", pdev->base_supported_features.nullDescriptor);
   D("  robustImageAccess2         : %d\n", pdev->base_supported_features.robustImageAccess2);
   D("  extendedDynamicState       : %d\n", pdev->base_supported_features.extendedDynamicState);
   D("  extendedDynamicState2      : %d\n", pdev->base_supported_features.extendedDynamicState2);
   D("  dualSrcBlend               : %d\n", pdev->base_supported_features.dualSrcBlend);
   D("  multiDrawIndirect          : %d (maxDrawIndirectCount %u)\n",
     pdev->base_supported_features.multiDrawIndirect,
     pdev->properties2.properties.limits.maxDrawIndirectCount);
   D("  multiDraw (EXT_multi_draw) : %d (extension %d, maxMultiDrawCount %u)\n",
     pdev->base_supported_features.multiDraw, pdev->base_supported_extensions.EXT_multi_draw,
     pdev->native_max_multi_draw_count);
   D("  geometry / tessellation    : %d / %d\n", pdev->base_supported_features.geometryShader,
     pdev->base_supported_features.tessellationShader);
   D("  shaderInt64 / shaderFloat64: %d / %d\n", pdev->base_supported_features.shaderInt64,
     pdev->base_supported_features.shaderFloat64);
   D("  vertexPipelineStoresAndAtomics / fragmentStoresAndAtomics / pipelineStatisticsQuery: %d / %d / %d\n",
     pdev->base_supported_features.vertexPipelineStoresAndAtomics,
     pdev->base_supported_features.fragmentStoresAndAtomics,
     pdev->base_supported_features.pipelineStatisticsQuery);
   D("  fillModeNonSolid / depthClamp / clip / cull distance: %d / %d / %d / %d\n",
     pdev->base_supported_features.fillModeNonSolid, pdev->base_supported_features.depthClamp,
     pdev->base_supported_features.shaderClipDistance, pdev->base_supported_features.shaderCullDistance);
   D("  multiViewport              : %d (maxViewports %u)\n",
     pdev->base_supported_features.multiViewport,
     pdev->properties2.properties.limits.maxViewports);
   D("  multiview (VK_KHR_multiview): native only, never emulated\n");
   D("  memoryMapPlaced / ext map_memory2 : %d / %d\n", pdev->base_supported_features.memoryMapPlaced,
     pdev->base_supported_extensions.KHR_map_memory2);
   D("  ext EXT_robustness2              : %d\n", pdev->base_supported_extensions.EXT_robustness2);
   D("  ext EXT_vertex_attribute_divisor : %d\n", pdev->base_supported_extensions.EXT_vertex_attribute_divisor);
   D("  ext KHR_vertex_attribute_divisor : %d\n", pdev->base_supported_extensions.KHR_vertex_attribute_divisor);
   D("--- wrapper overrides advertised to the D3D layer ---\n");
   D("  WRAPPER_VK_VERSION advertised : %s\n",
     getenv(WRAPPER_ENV_VK_VERSION) ? getenv(WRAPPER_ENV_VK_VERSION) : "(driver default)");
   D("  faking VK_EXT_robustness2     : %s\n",
     (pdev->vk.supported_extensions.EXT_robustness2 && !pdev->base_supported_extensions.EXT_robustness2) ? "YES" : "no");
   D("  vertex_attr_divisor EXT alias : %s\n",
     (pdev->vk.supported_extensions.EXT_vertex_attribute_divisor && !pdev->base_supported_extensions.EXT_vertex_attribute_divisor) ? "YES (aliased from KHR)" : "no");
   /* The extension line above only says whether the *extension* is faked.  The
    * features below are what the D3D layer is told it can enable although the
    * driver does not have them; the wrapper masks them out before the native
    * vkCreateDevice (see process_pnext_chain / DISABLE_FEATURE) and emulates
    * what it can. */
   D("  features advertised but missing natively (masked / emulated):\n");
#define DIAG_FAKED(f) \
   if (pdev->vk.supported_features.f && !pdev->base_supported_features.f) \
      D("    %s\n", #f)
   DIAG_FAKED(robustBufferAccess2);
   DIAG_FAKED(nullDescriptor);
   DIAG_FAKED(robustImageAccess2);
   DIAG_FAKED(extendedDynamicState);
   DIAG_FAKED(extendedDynamicState2);
   DIAG_FAKED(dualSrcBlend);
   DIAG_FAKED(multiDrawIndirect);
   DIAG_FAKED(multiDraw);
   DIAG_FAKED(multiViewport);
   DIAG_FAKED(fillModeNonSolid);
   DIAG_FAKED(shaderClipDistance);
   DIAG_FAKED(shaderCullDistance);
   DIAG_FAKED(depthClamp);
   DIAG_FAKED(memoryMapPlaced);
   DIAG_FAKED(textureCompressionBC);
   DIAG_FAKED(vertexAttributeInstanceRateDivisor);
   DIAG_FAKED(vertexAttributeInstanceRateZeroDivisor);
#undef DIAG_FAKED
   D("  format diag                   : wrapper-fmtdiag-1\n");
   D("  VK_EXT_device_fault report    : %s\n",
     !pdev->base_supported_extensions.EXT_device_fault ? "unsupported by base driver" :
     (!getenv(WRAPPER_ENV_DEVICE_FAULT) || atoi(getenv(WRAPPER_ENV_DEVICE_FAULT)))
        ? "ON (GPU fault dumped on device loss)" : "off (WRAPPER_DEVICE_FAULT=0)");
   D("  push_descriptor emulation     : %s\n",
     (pdev->vk.supported_extensions.KHR_push_descriptor && !pdev->base_supported_extensions.KHR_push_descriptor)
        ? "ON (base lacks it)" :
     pdev->base_supported_extensions.KHR_push_descriptor ? "off (native)" : "off");
   D("--- vkCreateDevice ---\n");
   D("  result: %d (%s)\n", result, result == VK_SUCCESS ? "VK_SUCCESS" : "FAILED");
   D("  requested device extensions (%u):\n", ci ? ci->enabledExtensionCount : 0);
   if (ci)
      for (uint32_t i = 0; i < ci->enabledExtensionCount; i++)
         D("    %s\n", ci->ppEnabledExtensionNames[i]);
   if (result == VK_SUCCESS) {
      D("NOTE: seeing this block with a VK_SUCCESS result means a VkDevice was\n");
      D("  created. If a game fails and this block never appears, the D3D layer\n");
      D("  rejected caps BEFORE device creation -- the VKD3D_DEBUG/DXVK logs\n");
      D("  will show which.\n");
   } else {
      D("NOTE: the driver rejected vkCreateDevice even after the wrapper's\n");
      D("  fallback attempts; see the [error] lines of the wrapper log\n");
      D("  (WRAPPER_LOG_LEVEL=error) for the result of every attempt.\n");
   }
   D("full diagnosis also needs (app-side): VKD3D_DEBUG=warn DXVK_LOG_LEVEL=info WINEDEBUG=+vulkan\n");
   D("====================================================\n");

#undef D
}

/* What the application asked for, as it wrote it.
 *
 * The wrapper masks what it asks the driver for (the driver refuses a feature
 * it does not have) by editing the application's own structures in place: the
 * VkPhysicalDeviceFeatures behind pEnabledFeatures, the one inside a
 * VkPhysicalDeviceFeatures2, and the multiDraw bit of
 * VkPhysicalDeviceMultiDrawFeaturesEXT. The application keeps those structures
 * and reads them back after vkCreateDevice -- DXVK and vkd3d build their list of
 * enabled features from the very object they handed over -- so what it finds
 * there has to be what it asked for, not what the driver could be given.
 * textureCompressionBC, multiViewport, multiDrawIndirect and the other features
 * the wrapper reports without the driver having them used to come back as 0.
 *
 * wrapper_features_save() is called before the first edit,
 * wrapper_features_restore() on every way out of wrapper_CreateDevice() once
 * the last call into the driver is over (the retries use the masked values). */
struct wrapper_saved_features {
   VkPhysicalDeviceFeatures *core;                  /* pEnabledFeatures                    */
   VkPhysicalDeviceFeatures *core2;                 /* VkPhysicalDeviceFeatures2::features */
   VkPhysicalDeviceMultiDrawFeaturesEXT *multi_draw;
   VkPhysicalDeviceFeatures core_value;
   VkPhysicalDeviceFeatures core2_value;
   VkBool32 multi_draw_value;
};

static void
wrapper_features_save(struct wrapper_saved_features *saved,
                      VkPhysicalDeviceFeatures *pdf, VkPhysicalDeviceFeatures2 *pdf2,
                      VkPhysicalDeviceMultiDrawFeaturesEXT *multi_draw)
{
   memset(saved, 0, sizeof(*saved));
   if (pdf) {
      saved->core = pdf;
      saved->core_value = *pdf;
   }
   if (pdf2) {
      saved->core2 = &pdf2->features;
      saved->core2_value = pdf2->features;
   }
   if (multi_draw) {
      saved->multi_draw = multi_draw;
      saved->multi_draw_value = multi_draw->multiDraw;
   }
}

static void
wrapper_features_restore(const struct wrapper_saved_features *saved)
{
   if (saved->core)
      *saved->core = saved->core_value;
   if (saved->core2)
      *saved->core2 = saved->core2_value;
   if (saved->multi_draw)
      saved->multi_draw->multiDraw = saved->multi_draw_value;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateDevice(VkPhysicalDevice physicalDevice,
                     const VkDeviceCreateInfo* pCreateInfo,
                     const VkAllocationCallbacks* pAllocator,
                     VkDevice* pDevice)
{
   VK_FROM_HANDLE(wrapper_physical_device, physical_device, physicalDevice);
   const char *wrapper_enable_extensions[VK_DEVICE_EXTENSION_COUNT];
   uint32_t wrapper_enable_extension_count = 0;
   VkDeviceCreateInfo wrapper_create_info = *pCreateInfo;
   struct vk_device_dispatch_table dispatch_table;
   struct wrapper_device *device;
   VkPhysicalDeviceFeatures2 *pdf2;
   VkPhysicalDeviceFeatures *pdf;
   VkResult result;
   static int wrapper_safe_create_device = -1;
   static int wrapper_device_fault = -1;
   VkPhysicalDeviceFaultFeaturesEXT fault_features_ext = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT,
   };
   bool used_fallback_create = false;
   VkPhysicalDeviceFeatures2 core_features_only;
   struct wrapper_saved_features saved_features;
   VkPhysicalDeviceTimelineSemaphoreFeatures timeline_features;
   VkPhysicalDeviceFeatures gs_features;
   VkDeviceQueueCreateInfo *query_reset_queues = NULL;
   float *query_reset_priorities = NULL;

   device = vk_zalloc2(&physical_device->instance->vk.alloc, pAllocator,
                       sizeof(*device), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!device)
      return vk_error(physical_device, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&device->command_buffer_list);
   list_inithead(&device->device_memory_list);
   list_inithead(&device->image_list);
   list_inithead(&device->buffer_list);
   list_inithead(&device->fence_list);
   device->image_table = _mesa_hash_table_u64_create(NULL);
   device->image_view_table = _mesa_hash_table_u64_create(NULL);
   device->imageless_fb_table = _mesa_hash_table_u64_create(NULL);
   device->dynamic_pipeline_table = _mesa_hash_table_u64_create(NULL);
   device->buffer_table = _mesa_hash_table_u64_create(NULL);
   device->fence_table = _mesa_hash_table_u64_create(NULL);
   
   simple_mtx_init(&device->resource_mutex, mtx_plain);
   simple_mtx_init(&device->query_reset_mutex, mtx_plain);
   device->physical = physical_device;

   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wrapper_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_device_entrypoints, false);
   vk_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wrapper_device_trampolines, false);

   result = vk_device_init(&device->vk, &physical_device->vk,
                           &dispatch_table, pCreateInfo, pAllocator);

   if (result != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to init Vulkan device, res %d", result);
      vk_free2(&physical_device->instance->vk.alloc, pAllocator,
               device);
      return vk_error(physical_device, result);
   }

   /* before the emulation layer: WRAPPER_NIR=all makes it keep every shader */
   wnir_init(&device->wnir,
             device->vk.enabled_features.shaderDemoteToHelperInvocation);
   result = wrapper_emu_init_device(device);
   if (result != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to initialize feature emulation, res %d", result);
      wrapper_DestroyDevice(wrapper_device_to_handle(device), pAllocator);
      return vk_error(physical_device, result);
   }
   device->emu_initialized = true;

   if (!wrapper_memory_init_device(device)) {
      WRAPPER_LOG(error, "Failed to create the device memory table");
      wrapper_DestroyDevice(wrapper_device_to_handle(device), pAllocator);
      return vk_error(physical_device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   /* Host-visible memory is backed by a dma-buf (wrapper_device_memory.c) when the
    * driver can import dma-bufs, a heap to allocate them from exists, and either
    * the application needs the wrapper to own the CPU mapping -- that is
    * VK_EXT_map_memory_placed, which the wrapper only provides when the driver has
    * no placed maps of its own -- or the config switch asks for every device.
    * Everything else is the driver's and reaches it untouched. */
   {
      const bool can_back =
         physical_device->dma_heap_fd[WRAPPER_DMA_HEAP_UNCACHED] >= 0 &&
         physical_device->base_supported_extensions.EXT_external_memory_dma_buf &&
         physical_device->base_supported_extensions.KHR_external_memory_fd;
      const bool needs_owner =
         physical_device->emulate_map_placed &&
         device->vk.enabled_extensions.EXT_map_memory_placed;

      device->memory_wrap = can_back && (WRAPPER_CONFIG_DMABUF_ALL_HOST_VISIBLE || needs_owner);
      WRAPPER_LOG(info, "Host-visible memory: %s",
                  device->memory_wrap ? "dma-buf backed by the wrapper" :
                  !can_back ? "the driver's own (no dma-buf route)" :
                  "the driver's own (nothing needs the wrapper to own the mapping)");
   }

   wrapper_filter_enabled_extensions(device,
      &wrapper_enable_extension_count, wrapper_enable_extensions);
   wrapper_append_required_extensions(device,
      &wrapper_enable_extension_count, wrapper_enable_extensions);

   /* VK_EXT_device_fault turns the generic VK_ERROR_DEVICE_LOST into an actual
    * GPU fault report (faulting address + vendor fault codes) that we dump in
    * QueueSubmit. It's universally available on Mali and cheap when no fault
    * occurs, so enable it by default whenever the base driver supports it;
    * WRAPPER_DEVICE_FAULT=0 opts out. */
   if (wrapper_device_fault == -1)
      wrapper_device_fault = getenv(WRAPPER_ENV_DEVICE_FAULT)
         ? atoi(getenv(WRAPPER_ENV_DEVICE_FAULT)) : 1;

   bool enable_device_fault = wrapper_device_fault &&
      physical_device->base_supported_extensions.EXT_device_fault;

   if (enable_device_fault)
      wrapper_ext_list_add(wrapper_enable_extensions, &wrapper_enable_extension_count,
                           "VK_EXT_device_fault");

   wrapper_create_info.enabledExtensionCount = wrapper_enable_extension_count;
   wrapper_create_info.ppEnabledExtensionNames = wrapper_enable_extensions;
   
   pdf = (void *)pCreateInfo->pEnabledFeatures;
   pdf2 = __vk_find_struct((void *)pCreateInfo->pNext,
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);

   /* Everything below edits the application's structures; they are put back
    * once the driver has been called (wrapper_features_restore). */
   wrapper_features_save(&saved_features, pdf, pdf2,
      __vk_find_struct((void *)pCreateInfo->pNext,
                       VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT));

#define DISABLE_FEATURE(f) \
if (pdf && pdf->f) { \
   pdf->f &= physical_device->base_supported_features.f; \
} \
\
if (pdf2 && pdf2->features.f) { \
   pdf2->features.f &= physical_device->base_supported_features.f; \
}

   DISABLE_FEATURE(textureCompressionBC);
   DISABLE_FEATURE(multiViewport);
   DISABLE_FEATURE(depthClamp);
   DISABLE_FEATURE(depthBiasClamp);
   DISABLE_FEATURE(fillModeNonSolid);
   DISABLE_FEATURE(shaderClipDistance);
   DISABLE_FEATURE(shaderCullDistance);
   DISABLE_FEATURE(dualSrcBlend);
   DISABLE_FEATURE(multiDrawIndirect);
   DISABLE_FEATURE(shaderTessellationAndGeometryPointSize);

#undef DISABLE_FEATURE

   process_pnext_chain((VkBaseInStructure *)&wrapper_create_info, device->physical);

   /* The WSI needs timeline semaphores whether or not the application does
    * (see wrapper_enable_timeline_semaphore). */
   if (physical_device->base_supported_features.timelineSemaphore)
      wrapper_enable_timeline_semaphore(&wrapper_create_info, &timeline_features);

   /* The cull-distance / wireframe emulations need a native geometry shader (see
    * wrapper_enable_native_gs); device->emu_gs is only set while one of them is
    * active on this device and the driver has the feature. */
   if (device->emu_gs) {
      WRAPPER_LOG(info, "Enabling the native geometryShader feature%s for the %s%s emulation",
                  device->emu_gs_point_size ? " (and shaderTessellationAndGeometryPointSize)" : "",
                  device->emu.fill_mode ? "fillModeNonSolid " : "",
                  device->emu.cull_distance ? "shaderCullDistance" : "");
      wrapper_enable_native_gs(&wrapper_create_info, &gs_features, device->emu_gs_point_size);
   }

   /* Request the deviceFault feature. Only inject our struct if the client
    * didn't already provide one (it manages its own if so). */
   if (enable_device_fault &&
       !vk_find_struct_const(wrapper_create_info.pNext, PHYSICAL_DEVICE_FAULT_FEATURES_EXT)) {
      WRAPPER_LOG(info, "Enabling VK_EXT_device_fault for GPU fault reporting");
      fault_features_ext.deviceFault =
         physical_device->base_supported_features.deviceFault;
      fault_features_ext.deviceFaultVendorBinary =
         physical_device->base_supported_features.deviceFaultVendorBinary;
      fault_features_ext.pNext = (void *)wrapper_create_info.pNext;
      wrapper_create_info.pNext = &fault_features_ext;
   }

   if (WRAPPER_LOG_LEVEL(info)) {
      for (int i = 0; i < wrapper_enable_extension_count; i++) {
         WRAPPER_LOG(info, "Enabling device extension %s", wrapper_enable_extensions[i]);
      }
   }

   if (wrapper_safe_create_device == -1) {
      wrapper_safe_create_device = getenv(WRAPPER_ENV_SAFE_CREATE_DEVICE) ? atoi(getenv(WRAPPER_ENV_SAFE_CREATE_DEVICE)) : 1;
   }
   
   const bool emulate_query_reset = device->vk.enabled_features.hostQueryReset &&
      !physical_device->base_supported_features.hostQueryReset;
   if (emulate_query_reset) {
      result = wrapper_query_reset_reserve_queue(device, &wrapper_create_info,
                                                 &query_reset_queues,
                                                 &query_reset_priorities);
      if (result != VK_SUCCESS) {
         wrapper_features_restore(&saved_features);
         wrapper_DestroyDevice(wrapper_device_to_handle(device), &device->vk.alloc);
         return vk_error(physical_device, result);
      }
   }

   result = physical_device->dispatch_table.CreateDevice(
      physical_device->dispatch_handle, &wrapper_create_info,
         pAllocator, &device->dispatch_handle);

   if (result != VK_SUCCESS) {
      /* A failed vkCreateDevice leaves the output handle undefined.  Reset it:
       * wrapper_DestroyDevice() decides whether a driver device exists by
       * looking at it, and would otherwise call through a dispatch table that
       * was never loaded. */
      device->dispatch_handle = VK_NULL_HANDLE;
      WRAPPER_LOG(error, "Driver vkCreateDevice failed, res %d", result);

      if (wrapper_safe_create_device) {
         /* First retry: keep the core features (they were already masked
          * against what the driver supports above) and drop only the extension
          * feature structs.  Retrying with an empty pNext chain straight away
          * would also throw away every core feature the application asked for
          * (samplerAnisotropy, geometryShader, fullDrawIndexUint32, ...) and
          * give the game a device that silently lacks them. */
         if (pdf2) {
            core_features_only = *pdf2;
            core_features_only.pNext = NULL;
            wrapper_create_info.pNext = &core_features_only;
         } else {
            wrapper_create_info.pNext = NULL;
         }
         WRAPPER_LOG(error, "Retrying vkCreateDevice with %s",
                     pdf2 ? "core features only" : "a NULL pNext chain");
         used_fallback_create = true;
         result = physical_device->dispatch_table.CreateDevice(
            physical_device->dispatch_handle, &wrapper_create_info,
               pAllocator, &device->dispatch_handle);
         if (result != VK_SUCCESS)
            device->dispatch_handle = VK_NULL_HANDLE;

         /* Last resort: no feature structs at all. */
         if (result != VK_SUCCESS && pdf2) {
            WRAPPER_LOG(error, "Retrying vkCreateDevice with a NULL pNext chain (previous res %d)",
                        result);
            wrapper_create_info.pNext = NULL;
            result = physical_device->dispatch_table.CreateDevice(
               physical_device->dispatch_handle, &wrapper_create_info,
                  pAllocator, &device->dispatch_handle);
            if (result != VK_SUCCESS)
               device->dispatch_handle = VK_NULL_HANDLE;
         }
      }
      
      if (result != VK_SUCCESS) {
         wrapper_features_restore(&saved_features);
         free(query_reset_queues);
         free(query_reset_priorities);
         WRAPPER_LOG(error, "Failed driver createDevice, res %d", result);
         wrapper_emit_diag(physical_device, pCreateInfo, result);
         wrapper_DestroyDevice(wrapper_device_to_handle(device),
                               &device->vk.alloc);
         return vk_error(physical_device, result);
      }
   }

   /* The last call into the driver is over: the application gets its own
    * feature values back (see struct wrapper_saved_features). */
   wrapper_features_restore(&saved_features);

   free(query_reset_queues);
   free(query_reset_priorities);

   void *gdpa = physical_device->instance->dispatch_table.GetInstanceProcAddr(
      physical_device->instance->dispatch_handle, "vkGetDeviceProcAddr");
   vk_device_dispatch_table_load(&device->dispatch_table, gdpa,
                                 device->dispatch_handle);

   if (emulate_query_reset) {
      result = wrapper_query_reset_init(device);
      if (result != VK_SUCCESS) {
         wrapper_DestroyDevice(wrapper_device_to_handle(device), &device->vk.alloc);
         return vk_error(physical_device, result);
      }
   }

   /* The fallback create with a NULL pNext drops the deviceFault feature, so
    * only treat fault reporting as usable when the primary create succeeded. */
   device->device_fault_enabled = enable_device_fault && !used_fallback_create;

   /* Only for an application that enabled nullDescriptor: it is the only one that
    * may write a null resource, so every other device (the wrapper now reports
    * VK_EXT_robustness2 to all of them, for robustBufferAccess2) keeps the plain
    * descriptor-update path and does not pay for the zero resources. */
   device->emulate_null_descriptor =
      physical_device->vk.supported_extensions.EXT_robustness2 &&
      !physical_device->base_supported_features.nullDescriptor &&
      device->vk.enabled_features.nullDescriptor;
   /* A native nullDescriptor on Mali returns alpha 1 from a null texel buffer
    * (the specification asks for zero): those views get the zero view. */
   device->null_texel_fixup =
      !device->emulate_null_descriptor && physical_device->is_mali &&
      device->vk.enabled_features.nullDescriptor;
   if (device->emulate_null_descriptor || device->null_texel_fixup) {
      WRAPPER_LOG(info, "%s", device->emulate_null_descriptor
                     ? "Emulating nullDescriptor with canonical zero resources"
                     : "nullDescriptor: null texel buffers use a zero-filled view");
      simple_mtx_init(&device->null_template_mutex, mtx_plain);
      device->null_template_table = _mesa_hash_table_u64_create(NULL);
      wrapper_create_null_resources(device);
   }

   device->emulate_imageless_framebuffer =
      physical_device->emulate_imageless_framebuffer &&
      device->vk.enabled_extensions.KHR_imageless_framebuffer;
   if (device->emulate_imageless_framebuffer)
      WRAPPER_LOG(info, "Emulating imageless framebuffers for this device");

   /* Push-descriptor emulation: on when the app enabled VK_KHR_push_descriptor
    * and the base driver lacks it. A driver that has the extension always gets
    * its own implementation; nothing switches the emulation on over it. */
   {
      bool app_wants = device->vk.enabled_extensions.KHR_push_descriptor;
      bool base_has = physical_device->base_supported_extensions.KHR_push_descriptor;
      device->emulate_push_descriptor = app_wants && !base_has;
      if (device->emulate_push_descriptor) {
         WRAPPER_LOG(info, "Emulating VK_KHR_push_descriptor (the driver lacks it)");
         device->max_push_descriptors = WRAPPER_MAX_PUSH_DESCRIPTORS;
         simple_mtx_init(&device->push_mutex, mtx_plain);
         device->push_dsl_table = _mesa_hash_table_u64_create(NULL);
         device->push_pl_table = _mesa_hash_table_u64_create(NULL);
         device->push_template_table = _mesa_hash_table_u64_create(NULL);
      }
   }

   result = wrapper_create_device_queue(device, pCreateInfo);
   if (result != VK_SUCCESS) {
      wrapper_DestroyDevice(wrapper_device_to_handle(device),
                            &device->vk.alloc);
      return vk_error(physical_device, result);
   }

   /* The memory entry points stay the wrapper's on every device (they used to be
    * swapped for plain trampolines when placed maps were not offered): memory the
    * driver owns reaches the driver untouched, a lookup that finds nothing costs
    * one atomic load, and the placed / dma-buf cases need no special wiring. */
   wrapper_emit_diag(physical_device, pCreateInfo, VK_SUCCESS);

   *pDevice = wrapper_device_to_handle(device);

   return VK_SUCCESS;
}

static void 
wrapper_buffer_destroy(struct wrapper_device *device,
					   struct wrapper_buffer *wb,
					   const VkAllocationCallbacks *pAllocator)
{
   if (wb == NULL)
      return;

   simple_mtx_lock(&device->resource_mutex);
      
   device->dispatch_table.DestroyBuffer(device->dispatch_handle,
      wb->dispatch_handle, pAllocator);

   _mesa_hash_table_u64_remove(device->buffer_table, (uint64_t)wb->dispatch_handle);
   list_del(&wb->link);

   simple_mtx_unlock(&device->resource_mutex);
   
   vk_object_free(&device->vk, &device->vk.alloc, wb);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateBuffer(VkDevice _device,
					 const VkBufferCreateInfo *pCreateInfo,
					 const VkAllocationCallbacks *pAllocator,
					 VkBuffer *pBuffer)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkResult res;
   VkExternalMemoryHandleTypeFlags handle_types = 0;

   /* When we fake VK_KHR_maintenance5 (base driver lacks it, e.g. Xclipse),
    * DXVK specifies buffer usage through VkBufferUsageFlags2CreateInfo and may
    * leave the 32-bit VkBufferCreateInfo::usage as 0. The base driver ignores
    * the unknown pNext struct, so fold the flags2 usage back into the 32-bit
    * field before forwarding. */
   VkBufferCreateInfo local_create_info;
   if (!device->physical->base_supported_extensions.KHR_maintenance5) {
      const VkBufferUsageFlags2CreateInfo *uf2 = __vk_find_struct(
         (void *)pCreateInfo->pNext, VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO);
      if (uf2) {
         local_create_info = *pCreateInfo;
         local_create_info.usage |= (VkBufferUsageFlags)uf2->usage;
         pCreateInfo = &local_create_info;
      }
   }

   const VkExternalMemoryBufferCreateInfo *ext_info =
      vk_find_struct_const(pCreateInfo->pNext, EXTERNAL_MEMORY_BUFFER_CREATE_INFO);
   if (ext_info) {
      handle_types = ext_info->handleTypes;
   }

   res = device->dispatch_table.CreateBuffer(device->dispatch_handle,
      pCreateInfo, pAllocator, pBuffer);

   if (res != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to create buffer, res %d", res);
      return res;
   }

   simple_mtx_lock(&device->resource_mutex);

   struct wrapper_buffer *wb = vk_object_zalloc(&device->vk, 
      &device->vk.alloc, sizeof(struct wrapper_buffer), VK_OBJECT_TYPE_BUFFER);

   if (!wb) {
      WRAPPER_LOG(error, "Failed to allocate wrapper_buffer");
      simple_mtx_unlock(&device->resource_mutex);
      /* Do not leak the driver buffer: the caller never receives its handle. */
      device->dispatch_table.DestroyBuffer(device->dispatch_handle, *pBuffer, pAllocator);
      *pBuffer = VK_NULL_HANDLE;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
      
   wb->device = device;
   wb->size = pCreateInfo->size;
   wb->dispatch_handle = *pBuffer;
   wb->handle_types = handle_types;

   list_add(&wb->link, &device->buffer_list);
   _mesa_hash_table_u64_insert(device->buffer_table, (uint64_t)wb->dispatch_handle, wb);

   simple_mtx_unlock(&device->resource_mutex);
   
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_BindBufferMemory(VkDevice _device,
						 VkBuffer buffer,
						 VkDeviceMemory memory,
						 VkDeviceSize memoryOffset)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkResult res;

   res = device->dispatch_table.BindBufferMemory(device->dispatch_handle,
      buffer, memory, memoryOffset);
   
   if (res != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to bind buffer memory, res %d", res);
      return res;
   }

   struct wrapper_buffer *wb = get_wrapper_buffer_from_handle(device, buffer);
   if (wb == NULL) {
      /* The driver bind already succeeded and nothing is waiting for the
       * record, so report success exactly like wrapper_BindBufferMemory2 does.
       * This path used to call simple_mtx_unlock() without holding the lock,
       * which released resource_mutex under any other thread that owned it. */
      WRAPPER_LOG(info, "Bound memory to a buffer the wrapper does not track");
      return VK_SUCCESS;
   }

   wb->memory = memory;
   wb->offset = memoryOffset;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_BindBufferMemory2(VkDevice _device,
                          uint32_t bindInfoCount,
                          const VkBindBufferMemoryInfo *pBindInfos)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkResult res;

   res = device->dispatch_table.BindBufferMemory2(device->dispatch_handle,
      bindInfoCount, pBindInfos);

   if (res != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to bind buffer memory2, res %d", res);
      return res;
   }

   for (uint32_t i = 0; i < bindInfoCount; i++) {
      struct wrapper_buffer *wb =
         get_wrapper_buffer_from_handle(device, pBindInfos[i].buffer);
      if (wb) {
         wb->memory = pBindInfos[i].memory;
         wb->offset = pBindInfos[i].memoryOffset;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyBuffer(VkDevice _device,
					  VkBuffer buffer,
					  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   struct wrapper_buffer *wb = get_wrapper_buffer_from_handle(device, buffer);
   wrapper_buffer_destroy(device, wb, pAllocator);
}

static void 
wrapper_image_destroy(struct wrapper_device *device,
					  struct wrapper_image *wi,
					  const VkAllocationCallbacks *pAllocator)
{
   if (wi == NULL)
      return;

   simple_mtx_lock(&device->resource_mutex);
      
   device->dispatch_table.DestroyImage(device->dispatch_handle,
      wi->dispatch_handle, pAllocator);

   _mesa_hash_table_u64_remove(device->image_table, (uint64_t)wi->dispatch_handle);
   list_del(&wi->link);

   simple_mtx_unlock(&device->resource_mutex);
   
   vk_object_free(&device->vk, &device->vk.alloc, wi);
}

/* External handle types that describe application-owned *host* memory rather
 * than a driver allocation that can be exported. */
#define WRAPPER_HOST_MEMORY_HANDLE_TYPES \
   (VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT | \
    VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT)

/* Returns the subset of `requested` that the native driver accepts in
 * VkExternalMemoryImageCreateInfo::handleTypes for the image described by `ci`
 * (VUID-VkImageCreateInfo-pNext-00990).
 *
 * Only the host-memory handle types are checked: they are the ones that are
 * routinely requested for images by Wine's host-pointer path but are not
 * supported for images by the driver.  Every other handle type (dma-buf,
 * AHardwareBuffer, opaque fd -- the wrapper's own WSI and export paths) is passed
 * through exactly as before, so working flows cannot regress. */
static VkExternalMemoryHandleTypeFlags
wrapper_filter_image_handle_types(struct wrapper_device *device,
                                  const VkImageCreateInfo *ci,
                                  VkExternalMemoryHandleTypeFlags requested)
{
   VkExternalMemoryHandleTypeFlags pending = requested & WRAPPER_HOST_MEMORY_HANDLE_TYPES;
   VkExternalMemoryHandleTypeFlags kept = requested & ~WRAPPER_HOST_MEMORY_HANDLE_TYPES;
   static bool logged_drop = false;

   if (!pending)
      return requested;

   struct wrapper_physical_device *physical = device->physical;

   /* A DRM-format-modifier image is a dma-buf image by definition; a host
    * allocation can never back it (and the query below would need a modifier). */
   if (ci->tiling != VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      for (; pending; pending &= pending - 1) {
         const VkExternalMemoryHandleTypeFlags type = pending & (0u - pending);

         VkPhysicalDeviceExternalImageFormatInfo external_info = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
            .handleType = (VkExternalMemoryHandleTypeFlagBits)type,
         };
         VkPhysicalDeviceImageFormatInfo2 format_info = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            .pNext = &external_info,
            .format = ci->format,
            .type = ci->imageType,
            .tiling = ci->tiling,
            .usage = ci->usage,
            .flags = ci->flags,
         };
         VkExternalImageFormatProperties external_props = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
         };
         VkImageFormatProperties2 format_props = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
            .pNext = &external_props,
         };

         /* No query entrypoint means no proof of support: treat as unsupported. */
         VkResult res = VK_ERROR_FEATURE_NOT_PRESENT;
         if (physical->dispatch_table.GetPhysicalDeviceImageFormatProperties2)
            res = physical->dispatch_table.GetPhysicalDeviceImageFormatProperties2(
               physical->dispatch_handle, &format_info, &format_props);

         if (res == VK_SUCCESS &&
             (external_props.externalMemoryProperties.compatibleHandleTypes & type))
            kept |= type;
      }
   }

   /* Log once; image creation runs on several threads. */
   if (kept != requested && !__atomic_exchange_n(&logged_drop, true, __ATOMIC_RELAXED)) {
      WRAPPER_LOG(info,
                  "Dropping external memory handle types 0x%x for images the driver cannot import them for "
                  "(first seen: format %d, type %d, tiling %d, usage 0x%x)",
                  (unsigned)(requested & ~kept), (int)ci->format, (int)ci->imageType,
                  (int)ci->tiling, (unsigned)ci->usage);
   }

   return kept;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateImage(VkDevice _device,
					const VkImageCreateInfo *pCreateInfo,
					const VkAllocationCallbacks *pAllocator,
					VkImage *pImage)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkResult res;
   VkImageCreateInfo create_info;
   bool is_emulated_bgra8 = false;
   bool is_wsi_image = false;
   VkExternalMemoryHandleTypeFlags handle_types = 0;

   // Wrapper specific extension for B8G8R8A8 AHB img emulation for the swapchain
   VkBaseInStructure *prev = (VkBaseInStructure *) pCreateInfo;
   for (const VkBaseInStructure *s = pCreateInfo->pNext; s; s = s->pNext) {
      if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EMULATED_B8G8R8A8_CREATE_INFO_EXT) {
         is_emulated_bgra8 = true;
         prev->pNext = s->pNext; // unlink
         break;
      }
      prev = (VkBaseInStructure *) s;
   }

   // Tag swapchain images using VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA
   const struct wsi_image_create_info *wsi_info =
      vk_find_struct_const(pCreateInfo->pNext, WSI_IMAGE_CREATE_INFO_MESA);
   if (wsi_info) {
      is_wsi_image = true;
   }

   /* Drop external handle types the native driver cannot create this image
    * with.  Wine's host-pointer memory path (used when VK_EXT_map_memory_placed
    * is disabled, WRAPPER_DISABLE_PLACED=1) tags images with
    * VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, which Mali does not
    * support for images.  Forwarding it makes vkCreateImage fail with
    * VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT
    * (VUID-VkImageCreateInfo-pNext-00990), which in turn made DXVK fail to
    * create its dummy 1D R32_UINT image and abort device creation. */
   const VkExternalMemoryImageCreateInfo *ext_info =
      vk_find_struct_const(pCreateInfo->pNext, EXTERNAL_MEMORY_IMAGE_CREATE_INFO);
   VkExternalMemoryImageCreateInfo *patched_ext_info = NULL;
   VkExternalMemoryHandleTypeFlags requested_handle_types = 0;
   if (ext_info) {
      requested_handle_types = ext_info->handleTypes;
      handle_types = wrapper_filter_image_handle_types(device, pCreateInfo,
                                                       requested_handle_types);
      if (handle_types != requested_handle_types) {
         /* The structure is the caller's (const) and is only read during the
          * call below, so patch it in place and put it back afterwards. */
         patched_ext_info = (VkExternalMemoryImageCreateInfo *)ext_info;
         patched_ext_info->handleTypes = handle_types;
      }
   }

   /* Copy after the unlink above: when the emulated-bgra8 struct is the
    * head of the pNext chain, the unlink only updates pCreateInfo->pNext,
    * so a copy taken earlier would still pass the unknown struct to the
    * driver. */
   create_info = *pCreateInfo;

   /* Mesa's WSI tags the swapchain images it creates with a private structure
    * (sType 1000001002) that only this wrapper understands.  The native driver
    * does not know it and the validation layer reports it for every swapchain
    * image (VUID-VkImageCreateInfo-pNext-pNext), so hide it from the driver for
    * the duration of the call.  The caller's chain is put back afterwards: the
    * WSI keeps using the same create info. */
   VkBaseInStructure *wsi_prev = NULL;
   const VkBaseInStructure *wsi_node = NULL;
   if (is_wsi_image) {
      for (const VkBaseInStructure *s = create_info.pNext; s; s = s->pNext) {
         if (s->sType == VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA) {
            wsi_node = s;
            break;
         }
         wsi_prev = (VkBaseInStructure *)s;
      }
      if (wsi_node) {
         if (wsi_prev)
            wsi_prev->pNext = wsi_node->pNext;
         else
            create_info.pNext = wsi_node->pNext;
      }
   }

   res = device->dispatch_table.CreateImage(device->dispatch_handle,
      &create_info, pAllocator, pImage);

   if (wsi_node && wsi_prev)
      wsi_prev->pNext = wsi_node;

   if (patched_ext_info)
      patched_ext_info->handleTypes = requested_handle_types;

   if (res != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to create image, res %d (format %d, type %d, tiling %d, usage 0x%x, handle types 0x%x)",
                  res, (int)pCreateInfo->format, (int)pCreateInfo->imageType,
                  (int)pCreateInfo->tiling, (unsigned)pCreateInfo->usage,
                  (unsigned)handle_types);
      return res;
   }

   struct wrapper_image *wi = vk_object_zalloc(&device->vk,
      &device->vk.alloc, sizeof(struct wrapper_image), VK_OBJECT_TYPE_IMAGE);

   if (!wi) {
      WRAPPER_LOG(error, "Failed to allocate wrapper_image");
      /* Do not leak the driver image: the caller never receives its handle. */
      device->dispatch_table.DestroyImage(device->dispatch_handle, *pImage, pAllocator);
      *pImage = VK_NULL_HANDLE;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   wi->device = device;
   wi->info = *pCreateInfo;
   wi->dispatch_handle = *pImage;
   wi->is_emulated_bgra8 = is_emulated_bgra8;
   wi->is_wsi_image = is_wsi_image;
   wi->handle_types = handle_types;

   simple_mtx_lock(&device->resource_mutex);
   list_add(&wi->link, &device->image_list);
   _mesa_hash_table_u64_insert(device->image_table, (uint64_t)wi->dispatch_handle, wi);
   simple_mtx_unlock(&device->resource_mutex);

   return VK_SUCCESS;
}

/* ---- memory requirements and memory properties of external handles ----
 *
 * The driver's memoryTypeBits are shown in the application's numbering of the
 * memory types (the split type, wrapper_device_memory.c). Everything else is the
 * driver's answer. */

static void
wrapper_device_image_memory_requirements(struct wrapper_device *device,
      const VkDeviceImageMemoryRequirements *pInfo,
      VkMemoryRequirements2 *pMemoryRequirements)
{
   device->dispatch_table.GetDeviceImageMemoryRequirements(
      device->dispatch_handle, pInfo, pMemoryRequirements);
   pMemoryRequirements->memoryRequirements.memoryTypeBits = wrapper_memory_bits_to_app(
      device->physical, pMemoryRequirements->memoryRequirements.memoryTypeBits);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetDeviceImageMemoryRequirements(VkDevice _device,
      const VkDeviceImageMemoryRequirements *pInfo,
      VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   wrapper_device_image_memory_requirements(device, pInfo, pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetDeviceBufferMemoryRequirements(VkDevice _device,
      const VkDeviceBufferMemoryRequirements *pInfo,
      VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   device->dispatch_table.GetDeviceBufferMemoryRequirements(
      device->dispatch_handle, pInfo, pMemoryRequirements);
   pMemoryRequirements->memoryRequirements.memoryTypeBits = wrapper_memory_bits_to_app(
      device->physical, pMemoryRequirements->memoryRequirements.memoryTypeBits);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetBufferMemoryRequirements(VkDevice _device, VkBuffer buffer,
      VkMemoryRequirements *pMemoryRequirements)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   device->dispatch_table.GetBufferMemoryRequirements(
      device->dispatch_handle, buffer, pMemoryRequirements);
   pMemoryRequirements->memoryTypeBits =
      wrapper_memory_bits_to_app(device->physical, pMemoryRequirements->memoryTypeBits);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetBufferMemoryRequirements2(VkDevice _device,
      const VkBufferMemoryRequirementsInfo2 *pInfo,
      VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   device->dispatch_table.GetBufferMemoryRequirements2(
      device->dispatch_handle, pInfo, pMemoryRequirements);
   pMemoryRequirements->memoryRequirements.memoryTypeBits = wrapper_memory_bits_to_app(
      device->physical, pMemoryRequirements->memoryRequirements.memoryTypeBits);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetImageMemoryRequirements(VkDevice _device, VkImage image,
      VkMemoryRequirements *pMemoryRequirements)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   device->dispatch_table.GetImageMemoryRequirements(
      device->dispatch_handle, image, pMemoryRequirements);
   pMemoryRequirements->memoryTypeBits =
      wrapper_memory_bits_to_app(device->physical, pMemoryRequirements->memoryTypeBits);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetImageMemoryRequirements2(VkDevice _device,
      const VkImageMemoryRequirementsInfo2 *pInfo,
      VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   device->dispatch_table.GetImageMemoryRequirements2(
      device->dispatch_handle, pInfo, pMemoryRequirements);
   pMemoryRequirements->memoryRequirements.memoryTypeBits = wrapper_memory_bits_to_app(
      device->physical, pMemoryRequirements->memoryRequirements.memoryTypeBits);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_GetMemoryFdPropertiesKHR(VkDevice _device,
      VkExternalMemoryHandleTypeFlagBits handleType, int fd,
      VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkResult result = device->dispatch_table.GetMemoryFdPropertiesKHR(
      device->dispatch_handle, handleType, fd, pMemoryFdProperties);

   if (result == VK_SUCCESS)
      pMemoryFdProperties->memoryTypeBits =
         wrapper_memory_bits_to_app(device->physical, pMemoryFdProperties->memoryTypeBits);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_GetMemoryHostPointerPropertiesEXT(VkDevice _device,
      VkExternalMemoryHandleTypeFlagBits handleType, const void *pHostPointer,
      VkMemoryHostPointerPropertiesEXT *pMemoryHostPointerProperties)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkResult result = device->dispatch_table.GetMemoryHostPointerPropertiesEXT(
      device->dispatch_handle, handleType, pHostPointer, pMemoryHostPointerProperties);

   if (result == VK_SUCCESS)
      pMemoryHostPointerProperties->memoryTypeBits = wrapper_memory_bits_to_app(
         device->physical, pMemoryHostPointerProperties->memoryTypeBits);
   return result;
}

#ifdef VK_USE_PLATFORM_ANDROID_KHR
VKAPI_ATTR VkResult VKAPI_CALL
wrapper_GetAndroidHardwareBufferPropertiesANDROID(VkDevice _device,
      const struct AHardwareBuffer *buffer,
      VkAndroidHardwareBufferPropertiesANDROID *pProperties)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkResult result = device->dispatch_table.GetAndroidHardwareBufferPropertiesANDROID(
      device->dispatch_handle, buffer, pProperties);

   if (result == VK_SUCCESS)
      pProperties->memoryTypeBits =
         wrapper_memory_bits_to_app(device->physical, pProperties->memoryTypeBits);
   return result;
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateImageView(VkDevice _device,
						const VkImageViewCreateInfo *pCreateInfo,
						const VkAllocationCallbacks *pAllocator,
						VkImageView *pView)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkImageViewCreateInfo create_info = *pCreateInfo;
   VkResult result;
result = device->dispatch_table.CreateImageView(device->dispatch_handle,
     &create_info, pAllocator, pView);

   if (result != VK_SUCCESS)
      WRAPPER_LOG(error, "Failed to create image view, res %d", result);
   /* Only the lowering paths read this table, and populating it costs an
    * allocation and a locked hash insert per view, so do not pay it on a
    * driver that needs neither. */
   else if (device->physical->emulate_vulkan13 ||
            device->physical->emulate_imageless_framebuffer) {
      struct wrapper_image_view *view = calloc(1, sizeof(*view));
      if (view) {
         struct wrapper_image *image =
            get_wrapper_image_from_handle(device, pCreateInfo->image);
         view->handle = *pView;
         view->image = pCreateInfo->image;
         view->format = create_info.format;
         view->samples = image ? image->info.samples : VK_SAMPLE_COUNT_1_BIT;
         simple_mtx_lock(&device->resource_mutex);
         _mesa_hash_table_u64_insert(device->image_view_table,
                                     (uint64_t)*pView, view);
         simple_mtx_unlock(&device->resource_mutex);
      }
   }

   return result;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyImageView(VkDevice _device, VkImageView imageView,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   struct wrapper_image_view *view = NULL;

   simple_mtx_lock(&device->resource_mutex);
   view = _mesa_hash_table_u64_search(device->image_view_table,
                                      (uint64_t)imageView);
   if (view)
      _mesa_hash_table_u64_remove(device->image_view_table,
                                  (uint64_t)imageView);
   simple_mtx_unlock(&device->resource_mutex);

   free(view);
   device->dispatch_table.DestroyImageView(device->dispatch_handle, imageView,
                                           pAllocator);
}

/* ---- VK_KHR_imageless_framebuffer emulation ---------------------------- *
 *
 * An imageless framebuffer names no image views at creation; they arrive at
 * vkCmdBeginRenderPass in VkRenderPassAttachmentBeginInfo.  A driver without
 * the extension can still be given a plain framebuffer at that moment, so the
 * emulation is deferral and nothing else: hold the dimensions, build the real
 * object when the views turn up, and drop it with the rest of the command
 * buffer's transient render objects.
 *
 * The handle handed to the application is the address of the record.  Every
 * lookup goes through imageless_fb_table, so a driver framebuffer is never
 * mistaken for one of ours.
 */
static uint64_t
wrapper_framebuffer_key(VkFramebuffer framebuffer)
{
   return (uint64_t)(uintptr_t)framebuffer;
}

static struct wrapper_imageless_framebuffer *
wrapper_lookup_imageless_framebuffer(struct wrapper_device *device,
                                     VkFramebuffer framebuffer)
{
   struct wrapper_imageless_framebuffer *fb;

   if (!device->emulate_imageless_framebuffer ||
       framebuffer == VK_NULL_HANDLE)
      return NULL;

   simple_mtx_lock(&device->resource_mutex);
   fb = _mesa_hash_table_u64_search(device->imageless_fb_table,
                                    wrapper_framebuffer_key(framebuffer));
   simple_mtx_unlock(&device->resource_mutex);

   return fb;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateFramebuffer(VkDevice _device,
                          const VkFramebufferCreateInfo *pCreateInfo,
                          const VkAllocationCallbacks *pAllocator,
                          VkFramebuffer *pFramebuffer)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   if (!device->emulate_imageless_framebuffer ||
       !(pCreateInfo->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT))
      return device->dispatch_table.CreateFramebuffer(device->dispatch_handle,
                                                      pCreateInfo, pAllocator,
                                                      pFramebuffer);

   struct wrapper_imageless_framebuffer *fb = calloc(1, sizeof(*fb));
   if (!fb)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   fb->attachment_count = pCreateInfo->attachmentCount;
   fb->width = pCreateInfo->width;
   fb->height = pCreateInfo->height;
   fb->layers = pCreateInfo->layers;

   VkFramebuffer handle = (VkFramebuffer)(uintptr_t)fb;

   simple_mtx_lock(&device->resource_mutex);
   _mesa_hash_table_u64_insert(device->imageless_fb_table,
                               wrapper_framebuffer_key(handle), fb);
   simple_mtx_unlock(&device->resource_mutex);

   WRAPPER_LOG(info,
      "Imageless framebuffer %ux%u layers=%u attachments=%u",
      fb->width, fb->height, fb->layers, fb->attachment_count);

   *pFramebuffer = handle;
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyFramebuffer(VkDevice _device, VkFramebuffer framebuffer,
                           const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   struct wrapper_imageless_framebuffer *fb = NULL;

   if (framebuffer == VK_NULL_HANDLE)
      return;

   if (device->emulate_imageless_framebuffer) {
      simple_mtx_lock(&device->resource_mutex);
      fb = _mesa_hash_table_u64_search(device->imageless_fb_table,
                                       wrapper_framebuffer_key(framebuffer));
      if (fb)
         _mesa_hash_table_u64_remove(device->imageless_fb_table,
                                     wrapper_framebuffer_key(framebuffer));
      simple_mtx_unlock(&device->resource_mutex);
   }

   if (fb) {
      free(fb);
      return;
   }

   device->dispatch_table.DestroyFramebuffer(device->dispatch_handle,
                                             framebuffer, pAllocator);
}

/* Returns true when the begin info names a wrapper-owned imageless
 * framebuffer, in which case *out holds the driver framebuffer to use --
 * VK_NULL_HANDLE if one could not be built, and then the render pass is
 * dropped rather than begun against a handle the driver never issued. */
static bool
wrapper_lower_imageless_framebuffer(struct wrapper_command_buffer *wcb,
                                    const VkRenderPassBeginInfo *pBegin,
                                    VkFramebuffer *out)
{
   struct wrapper_device *device = wcb->device;
   const VkRenderPassAttachmentBeginInfo *attachments = NULL;
   struct wrapper_imageless_framebuffer *fb;

   fb = wrapper_lookup_imageless_framebuffer(device, pBegin->framebuffer);
   if (!fb)
      return false;

   *out = VK_NULL_HANDLE;

   vk_foreach_struct_const(s, pBegin->pNext) {
      if (s->sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) {
         attachments = (const VkRenderPassAttachmentBeginInfo *)s;
         break;
      }
   }

   if (!attachments) {
      WRAPPER_LOG(error,
         "Imageless framebuffer begun without VkRenderPassAttachmentBeginInfo");
      return true;
   }
   if (attachments->attachmentCount != fb->attachment_count) {
      WRAPPER_LOG(error,
         "Imageless framebuffer attachment count %u, begin supplies %u",
         fb->attachment_count, attachments->attachmentCount);
      return true;
   }

   /* Built against the render pass of this begin, which the spec already
    * requires to be compatible with the one the framebuffer was created
    * with -- so the stricter of the two is the one actually in use. */
   VkFramebufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = pBegin->renderPass,
      .attachmentCount = attachments->attachmentCount,
      .pAttachments = attachments->pAttachments,
      .width = fb->width,
      .height = fb->height,
      .layers = fb->layers,
   };
   VkFramebuffer real = VK_NULL_HANDLE;
   VkResult result = device->dispatch_table.CreateFramebuffer(
      device->dispatch_handle, &info, NULL, &real);
   if (result != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to realise imageless framebuffer: %d", result);
      return true;
   }

   struct wrapper_dynamic_render_object *object = calloc(1, sizeof(*object));
   if (!object) {
      device->dispatch_table.DestroyFramebuffer(device->dispatch_handle, real,
                                                NULL);
      return true;
   }
   object->framebuffer = real;
   list_addtail(&object->link, &wcb->dynamic_render_objects);

   *out = real;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdBeginRenderPass(VkCommandBuffer commandBuffer,
                           const VkRenderPassBeginInfo *pRenderPassBegin,
                           VkSubpassContents contents)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   VkRenderPassBeginInfo begin = *pRenderPassBegin;
   VkFramebuffer real;

   if (wrapper_lower_imageless_framebuffer(wcb, pRenderPassBegin, &real)) {
      if (real == VK_NULL_HANDLE)
         return;
      begin.framebuffer = real;
   }

   wcb->device->dispatch_table.CmdBeginRenderPass(wcb->dispatch_handle, &begin,
                                                  contents);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdBeginRenderPass2(VkCommandBuffer commandBuffer,
                            const VkRenderPassBeginInfo *pRenderPassBegin,
                            const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;
   VkRenderPassBeginInfo begin = *pRenderPassBegin;
   VkFramebuffer real;

   if (wrapper_lower_imageless_framebuffer(wcb, pRenderPassBegin, &real)) {
      if (real == VK_NULL_HANDLE)
         return;
      begin.framebuffer = real;
   }

   if (device->dispatch_table.CmdBeginRenderPass2)
      device->dispatch_table.CmdBeginRenderPass2(wcb->dispatch_handle, &begin,
                                                 pSubpassBeginInfo);
   else
      device->dispatch_table.CmdBeginRenderPass2KHR(wcb->dispatch_handle,
                                                    &begin, pSubpassBeginInfo);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyImage(VkDevice _device,
					 VkImage image,
					 const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   struct wrapper_image *wi = get_wrapper_image_from_handle(device, image);
   wrapper_image_destroy(device, wi, pAllocator);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetDeviceQueue(VkDevice device, uint32_t queueFamilyIndex,
                       uint32_t queueIndex, VkQueue* pQueue) {
   vk_common_GetDeviceQueue(device, queueFamilyIndex, queueIndex, pQueue);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetDeviceQueue2(VkDevice _device, const VkDeviceQueueInfo2* pQueueInfo,
                        VkQueue* pQueue) {
   VK_FROM_HANDLE(vk_device, device, _device);

   struct vk_queue *queue = NULL;
   vk_foreach_queue(iter, device) {
      if (iter->queue_family_index == pQueueInfo->queueFamilyIndex &&
          iter->index_in_family == pQueueInfo->queueIndex &&
          iter->flags == pQueueInfo->flags) {
         queue = iter;
         break;
      }
   }

   *pQueue = queue ? vk_queue_to_handle(queue) : VK_NULL_HANDLE;
}

/* ---- VK_KHR_maintenance5 emulation ------------------------------------------
 * DXVK > 2.4.1 requires VK_KHR_maintenance5, which Xclipse (and other drivers)
 * don't expose. We advertise + fake the feature (wrapper_physical_device.c) and
 * implement its new entrypoints here. Each prefers the base driver's native
 * implementation when present (so this is harmless on drivers that already have
 * maintenance5, e.g. Mali) and otherwise translates to the pre-maintenance5
 * equivalent. */

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdBindIndexBuffer2KHR(VkCommandBuffer commandBuffer, VkBuffer buffer,
                               VkDeviceSize offset, VkDeviceSize size,
                               VkIndexType indexType) {
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;

   wcb->ib_valid = buffer != VK_NULL_HANDLE;
   wcb->ib_buffer = buffer;
   wcb->ib_offset = offset;
   wcb->ib_size = size;
   wcb->ib_type = indexType;

   if (device->dispatch_table.CmdBindIndexBuffer2)
      device->dispatch_table.CmdBindIndexBuffer2(wcb->dispatch_handle, buffer, offset, size, indexType);
   else if (device->dispatch_table.CmdBindIndexBuffer2KHR)
      device->dispatch_table.CmdBindIndexBuffer2KHR(wcb->dispatch_handle, buffer, offset, size, indexType);
   else /* pre-maintenance5: the size parameter is a robustness bound; dropping it is safe */
      device->dispatch_table.CmdBindIndexBuffer(wcb->dispatch_handle, buffer, offset, indexType);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetRenderingAreaGranularityKHR(VkDevice _device,
                                       const VkRenderingAreaInfo *pRenderingAreaInfo,
                                       VkExtent2D *pGranularity) {
   VK_FROM_HANDLE(wrapper_device, device, _device);

   if (device->dispatch_table.GetRenderingAreaGranularity)
      device->dispatch_table.GetRenderingAreaGranularity(device->dispatch_handle, pRenderingAreaInfo, pGranularity);
   else if (device->dispatch_table.GetRenderingAreaGranularityKHR)
      device->dispatch_table.GetRenderingAreaGranularityKHR(device->dispatch_handle, pRenderingAreaInfo, pGranularity);
   else /* {1,1} is always a valid render-area granularity */
      *pGranularity = (VkExtent2D){ 1, 1 };
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetImageSubresourceLayout2KHR(VkDevice _device, VkImage image,
                                      const VkImageSubresource2 *pSubresource,
                                      VkSubresourceLayout2 *pLayout) {
   VK_FROM_HANDLE(wrapper_device, device, _device);
   if (device->dispatch_table.GetImageSubresourceLayout2)
      device->dispatch_table.GetImageSubresourceLayout2(device->dispatch_handle, image, pSubresource, pLayout);
   else if (device->dispatch_table.GetImageSubresourceLayout2KHR)
      device->dispatch_table.GetImageSubresourceLayout2KHR(device->dispatch_handle, image, pSubresource, pLayout);
   else if (device->dispatch_table.GetImageSubresourceLayout2EXT)
      device->dispatch_table.GetImageSubresourceLayout2EXT(device->dispatch_handle, image, pSubresource, pLayout);
   else
      device->dispatch_table.GetImageSubresourceLayout(device->dispatch_handle,
         image, &pSubresource->imageSubresource, &pLayout->subresourceLayout);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetDeviceImageSubresourceLayoutKHR(VkDevice _device,
                                           const VkDeviceImageSubresourceInfo *pInfo,
                                           VkSubresourceLayout2 *pLayout) {
   VK_FROM_HANDLE(wrapper_device, device, _device);

   if (device->dispatch_table.GetDeviceImageSubresourceLayout) {
      device->dispatch_table.GetDeviceImageSubresourceLayout(device->dispatch_handle, pInfo, pLayout);
      return;
   }
   if (device->dispatch_table.GetDeviceImageSubresourceLayoutKHR) {
      device->dispatch_table.GetDeviceImageSubresourceLayoutKHR(device->dispatch_handle, pInfo, pLayout);
      return;
   }

   /* Emulate via a transient image: create it, query the subresource layout,
    * destroy it. Use the base dispatch directly to avoid wrapper bookkeeping. */
   VkImage tmp;
   if (device->dispatch_table.CreateImage(device->dispatch_handle,
          pInfo->pCreateInfo, NULL, &tmp) == VK_SUCCESS) {
      device->dispatch_table.GetImageSubresourceLayout(device->dispatch_handle, tmp,
         &pInfo->pSubresource->imageSubresource, &pLayout->subresourceLayout);
      device->dispatch_table.DestroyImage(device->dispatch_handle, tmp, NULL);
   }
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
wrapper_GetDeviceProcAddr(VkDevice _device, const char* pName) {
   VK_FROM_HANDLE(wrapper_device, device, _device);
   return vk_device_get_proc_addr(&device->vk, pName);
}

/* ---- VK_KHR_push_descriptor emulation -------------------------------------
 * Drivers that lack push descriptors (e.g. Mali r44) can't run vkd3d/DXVK,
 * which require them. We translate each push into: allocate a descriptor set
 * from a per-command-buffer pool, update it, then bind it normally. Descriptor
 * set layouts get the push-bit stripped at creation (so they're allocatable);
 * push templates are converted to normal DESCRIPTOR_SET templates. Everything
 * here is a thin pass-through unless device->emulate_push_descriptor is set. */

#define WRAPPER_PUSH_POOL_CHUNK 64

static void
wrapper_push_pool_reset_all(struct wrapper_command_buffer *wcb)
{
   struct wrapper_device *device = wcb->device;
   for (struct wrapper_push_pool *p = wcb->push_pools; p; p = p->next) {
      device->dispatch_table.ResetDescriptorPool(device->dispatch_handle, p->pool, 0);
      p->remaining = WRAPPER_PUSH_POOL_CHUNK;
   }
}

static void
wrapper_push_pool_destroy_all(struct wrapper_command_buffer *wcb)
{
   struct wrapper_device *device = wcb->device;
   struct wrapper_push_pool *p = wcb->push_pools;
   while (p) {
      struct wrapper_push_pool *next = p->next;
      device->dispatch_table.DestroyDescriptorPool(device->dispatch_handle, p->pool, NULL);
      free(p);
      p = next;
   }
   wcb->push_pools = NULL;
}

/* Allocate one descriptor set of `layout` from a per-CB chunked pool sized from
 * the layout's bindings. Pools specialize per layout: an allocation that can't
 * be served by an existing pool spins up a new one. */
static VkResult
wrapper_push_alloc_set(struct wrapper_command_buffer *wcb,
                       VkDescriptorSetLayout layout,
                       const struct wrapper_push_dsl *dsl,
                       VkDescriptorSet *out)
{
   struct wrapper_device *device = wcb->device;
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;

   struct wrapper_push_pool *p = wcb->push_pools;
   for (; p; p = p->next)
      if (p->layout == layout && p->remaining > 0)
         break;

   if (!p) {
      VkDescriptorPoolSize sizes[16];
      for (uint32_t i = 0; i < dsl->size_count; i++) {
         sizes[i].type = dsl->sizes[i].type;
         sizes[i].descriptorCount =
            dsl->sizes[i].descriptorCount * WRAPPER_PUSH_POOL_CHUNK;
      }
      VkDescriptorPoolCreateInfo pci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = WRAPPER_PUSH_POOL_CHUNK,
         .poolSizeCount = dsl->size_count,
         .pPoolSizes = sizes,
      };
      VkDescriptorPool pool;
      VkResult r = dt->CreateDescriptorPool(device->dispatch_handle, &pci, NULL, &pool);
      if (r != VK_SUCCESS)
         return r;
      p = malloc(sizeof(*p));
      if (!p) {
         dt->DestroyDescriptorPool(device->dispatch_handle, pool, NULL);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      p->pool = pool;
      p->layout = layout;
      p->remaining = WRAPPER_PUSH_POOL_CHUNK;
      p->next = wcb->push_pools;
      wcb->push_pools = p;
   }

   VkDescriptorSetAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = p->pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &layout,
   };
   VkResult r = dt->AllocateDescriptorSets(device->dispatch_handle, &ai, out);
   if (r == VK_SUCCESS)
      p->remaining--;
   return r;
}

/* Resolve (pipelineLayout, set) -> the push set's layout handle + its record. */
static struct wrapper_push_dsl *
wrapper_push_resolve(struct wrapper_device *device, VkPipelineLayout layout,
                     uint32_t set, VkDescriptorSetLayout *out_handle)
{
   struct wrapper_push_dsl *dsl = NULL;
   *out_handle = VK_NULL_HANDLE;
   simple_mtx_lock(&device->push_mutex);
   struct wrapper_push_pl *pl =
      _mesa_hash_table_u64_search(device->push_pl_table, (uint64_t)layout);
   if (pl && set < pl->set_layout_count) {
      *out_handle = pl->set_layouts[set];
      dsl = _mesa_hash_table_u64_search(device->push_dsl_table,
                                        (uint64_t)*out_handle);
   }
   simple_mtx_unlock(&device->push_mutex);
   return dsl;
}

static void
wrapper_emulate_push_descriptor(struct wrapper_command_buffer *wcb,
                                VkPipelineBindPoint bindPoint,
                                VkPipelineLayout layout, uint32_t set,
                                uint32_t writeCount,
                                const VkWriteDescriptorSet *pWrites)
{
   struct wrapper_device *device = wcb->device;
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;

   VkDescriptorSetLayout dsl_handle;
   struct wrapper_push_dsl *dsl =
      wrapper_push_resolve(device, layout, set, &dsl_handle);

   if (!dsl || dsl->size_count == 0 || dsl_handle == VK_NULL_HANDLE) {
      if (dt->CmdPushDescriptorSetKHR)
         dt->CmdPushDescriptorSetKHR(wcb->dispatch_handle, bindPoint, layout,
                                     set, writeCount, pWrites);
      else
         WRAPPER_LOG(error, "push descriptor: no layout record for set %u", set);
      return;
   }

   VkDescriptorSet dset;
   if (wrapper_push_alloc_set(wcb, dsl_handle, dsl, &dset) != VK_SUCCESS)
      return;

   /* Point the writes at our set and route through wrapper_UpdateDescriptorSets
    * so nullDescriptor emulation (if active) still applies. */
   VkWriteDescriptorSet *writes = malloc(sizeof(*writes) * writeCount);
   if (!writes)
      return;
   memcpy(writes, pWrites, sizeof(*writes) * writeCount);
   for (uint32_t i = 0; i < writeCount; i++)
      writes[i].dstSet = dset;
   wrapper_UpdateDescriptorSets(wrapper_device_to_handle(device),
                                writeCount, writes, 0, NULL);
   free(writes);

   dt->CmdBindDescriptorSets(wcb->dispatch_handle, bindPoint, layout, set,
                             1, &dset, 0, NULL);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdPushDescriptorSetKHR(VkCommandBuffer commandBuffer,
                               VkPipelineBindPoint pipelineBindPoint,
                               VkPipelineLayout layout, uint32_t set,
                               uint32_t descriptorWriteCount,
                               const VkWriteDescriptorSet *pDescriptorWrites)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (!wcb->device->emulate_push_descriptor) {
      VkWriteDescriptorSet *copy;
      const VkWriteDescriptorSet *writes =
         wrapper_writes_for_driver(wcb->device, descriptorWriteCount, pDescriptorWrites, &copy);

      wcb->device->dispatch_table.CmdPushDescriptorSetKHR(wcb->dispatch_handle,
         pipelineBindPoint, layout, set, descriptorWriteCount, writes);
      if (copy)
         wrapper_free_writes_without_null(copy, descriptorWriteCount, pDescriptorWrites);
      return;
   }
   wrapper_emulate_push_descriptor(wcb, pipelineBindPoint, layout, set,
                                   descriptorWriteCount, pDescriptorWrites);
}

static void
wrapper_emulate_push_descriptor_template(struct wrapper_command_buffer *wcb,
                                         VkDescriptorUpdateTemplate tpl_handle,
                                         VkPipelineLayout layout, uint32_t set,
                                         const void *pData)
{
   struct wrapper_device *device = wcb->device;
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;

   simple_mtx_lock(&device->push_mutex);
   struct wrapper_push_template *tpl =
      _mesa_hash_table_u64_search(device->push_template_table, (uint64_t)tpl_handle);
   VkPipelineBindPoint bp = tpl ? tpl->bind_point : VK_PIPELINE_BIND_POINT_GRAPHICS;
   simple_mtx_unlock(&device->push_mutex);

   VkDescriptorSetLayout dsl_handle;
   struct wrapper_push_dsl *dsl =
      wrapper_push_resolve(device, layout, set, &dsl_handle);

   if (!dsl || dsl->size_count == 0 || dsl_handle == VK_NULL_HANDLE) {
      if (dt->CmdPushDescriptorSetWithTemplateKHR)
         dt->CmdPushDescriptorSetWithTemplateKHR(wcb->dispatch_handle,
            tpl_handle, layout, set, pData);
      return;
   }

   VkDescriptorSet dset;
   if (wrapper_push_alloc_set(wcb, dsl_handle, dsl, &dset) != VK_SUCCESS)
      return;

   /* The template was rewritten to DESCRIPTOR_SET type at creation, so the
    * driver's normal template apply works on our allocated set. */
   PFN_vkUpdateDescriptorSetWithTemplate upd =
      dt->UpdateDescriptorSetWithTemplate ? dt->UpdateDescriptorSetWithTemplate
                                          : dt->UpdateDescriptorSetWithTemplateKHR;
   void *copy = wrapper_template_data_without_null(device, tpl_handle, pData);
   upd(device->dispatch_handle, dset, tpl_handle, copy ? copy : pData);
   free(copy);
   dt->CmdBindDescriptorSets(wcb->dispatch_handle, bp, layout, set,
                             1, &dset, 0, NULL);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdPushDescriptorSetWithTemplateKHR(VkCommandBuffer commandBuffer,
                                           VkDescriptorUpdateTemplate descriptorUpdateTemplate,
                                           VkPipelineLayout layout, uint32_t set,
                                           const void *pData)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (!wcb->device->emulate_push_descriptor) {
      void *copy = wrapper_template_data_without_null(wcb->device, descriptorUpdateTemplate, pData);

      wcb->device->dispatch_table.CmdPushDescriptorSetWithTemplateKHR(
         wcb->dispatch_handle, descriptorUpdateTemplate, layout, set, copy ? copy : pData);
      free(copy);
      return;
   }
   wrapper_emulate_push_descriptor_template(wcb, descriptorUpdateTemplate,
                                            layout, set, pData);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateDescriptorSetLayout(VkDevice _device,
                                 const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                                 const VkAllocationCallbacks *pAllocator,
                                 VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;

   if (!device->emulate_push_descriptor)
      return dt->CreateDescriptorSetLayout(device->dispatch_handle,
                                           pCreateInfo, pAllocator, pSetLayout);

   VkDescriptorSetLayoutCreateInfo ci = *pCreateInfo;
   bool is_push = (ci.flags &
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) != 0;
   if (is_push)
      ci.flags &= ~VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;

   VkResult r = dt->CreateDescriptorSetLayout(device->dispatch_handle,
                                              &ci, pAllocator, pSetLayout);
   if (r != VK_SUCCESS)
      return r;

   struct wrapper_push_dsl *rec = calloc(1, sizeof(*rec));
   if (rec) {
      rec->is_push = is_push;
      for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
         const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
         if (b->descriptorCount == 0)
            continue;
         uint32_t j;
         for (j = 0; j < rec->size_count; j++)
            if (rec->sizes[j].type == b->descriptorType) {
               rec->sizes[j].descriptorCount += b->descriptorCount;
               break;
            }
         if (j == rec->size_count && rec->size_count < 16) {
            rec->sizes[j].type = b->descriptorType;
            rec->sizes[j].descriptorCount = b->descriptorCount;
            rec->size_count++;
         }
      }
      simple_mtx_lock(&device->push_mutex);
      _mesa_hash_table_u64_insert(device->push_dsl_table,
                                  (uint64_t)*pSetLayout, rec);
      simple_mtx_unlock(&device->push_mutex);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyDescriptorSetLayout(VkDevice _device,
                                  VkDescriptorSetLayout descriptorSetLayout,
                                  const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   if (device->emulate_push_descriptor && descriptorSetLayout) {
      simple_mtx_lock(&device->push_mutex);
      struct wrapper_push_dsl *rec = _mesa_hash_table_u64_search(
         device->push_dsl_table, (uint64_t)descriptorSetLayout);
      if (rec) {
         _mesa_hash_table_u64_remove(device->push_dsl_table,
                                     (uint64_t)descriptorSetLayout);
         free(rec);
      }
      simple_mtx_unlock(&device->push_mutex);
   }
   device->dispatch_table.DestroyDescriptorSetLayout(device->dispatch_handle,
      descriptorSetLayout, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreatePipelineLayout(VkDevice _device,
                            const VkPipelineLayoutCreateInfo *pCreateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkPipelineLayout *pPipelineLayout)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkResult r = device->dispatch_table.CreatePipelineLayout(
      device->dispatch_handle, pCreateInfo, pAllocator, pPipelineLayout);
   if (r != VK_SUCCESS || !device->emulate_push_descriptor)
      return r;

   struct wrapper_push_pl *rec = calloc(1, sizeof(*rec));
   if (rec) {
      rec->set_layout_count = pCreateInfo->setLayoutCount;
      if (rec->set_layout_count) {
         rec->set_layouts = malloc(sizeof(VkDescriptorSetLayout) *
                                   rec->set_layout_count);
         if (rec->set_layouts)
            memcpy(rec->set_layouts, pCreateInfo->pSetLayouts,
                   sizeof(VkDescriptorSetLayout) * rec->set_layout_count);
      }
      simple_mtx_lock(&device->push_mutex);
      _mesa_hash_table_u64_insert(device->push_pl_table,
                                  (uint64_t)*pPipelineLayout, rec);
      simple_mtx_unlock(&device->push_mutex);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyPipelineLayout(VkDevice _device, VkPipelineLayout pipelineLayout,
                             const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   if (device->emulate_push_descriptor && pipelineLayout) {
      simple_mtx_lock(&device->push_mutex);
      struct wrapper_push_pl *rec = _mesa_hash_table_u64_search(
         device->push_pl_table, (uint64_t)pipelineLayout);
      if (rec) {
         _mesa_hash_table_u64_remove(device->push_pl_table,
                                     (uint64_t)pipelineLayout);
         free(rec->set_layouts);
         free(rec);
      }
      simple_mtx_unlock(&device->push_mutex);
   }
   device->dispatch_table.DestroyPipelineLayout(device->dispatch_handle,
      pipelineLayout, pAllocator);
}

static VkResult
wrapper_create_update_template(struct wrapper_device *device,
   const VkDescriptorUpdateTemplateCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkDescriptorUpdateTemplate *pTemplate)
{
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   PFN_vkCreateDescriptorUpdateTemplate create_fn =
      dt->CreateDescriptorUpdateTemplate ? dt->CreateDescriptorUpdateTemplate
                                         : dt->CreateDescriptorUpdateTemplateKHR;

   if (!device->emulate_push_descriptor) {
      VkResult res = create_fn(device->dispatch_handle, pCreateInfo, pAllocator, pTemplate);
      if (res == VK_SUCCESS)
         wrapper_null_template_record(device, pCreateInfo, *pTemplate);
      return res;
   }

   VkDescriptorUpdateTemplateCreateInfo ci = *pCreateInfo;
   bool is_push =
      ci.templateType == VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS;
   if (is_push) {
      ci.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
      /* A DESCRIPTOR_SET template needs a concrete set layout: the push set's. */
      VkDescriptorSetLayout dsl_handle;
      wrapper_push_resolve(device, ci.pipelineLayout, ci.set, &dsl_handle);
      ci.descriptorSetLayout = dsl_handle;
   }

   VkResult r = create_fn(device->dispatch_handle, &ci, pAllocator, pTemplate);
   if (r != VK_SUCCESS)
      return r;
   wrapper_null_template_record(device, pCreateInfo, *pTemplate);

   struct wrapper_push_template *rec = calloc(1, sizeof(*rec));
   if (rec) {
      rec->is_push = is_push;
      rec->bind_point = pCreateInfo->pipelineBindPoint;
      rec->pipeline_layout = pCreateInfo->pipelineLayout;
      rec->set = pCreateInfo->set;
      simple_mtx_lock(&device->push_mutex);
      _mesa_hash_table_u64_insert(device->push_template_table,
                                  (uint64_t)*pTemplate, rec);
      simple_mtx_unlock(&device->push_mutex);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateDescriptorUpdateTemplate(VkDevice _device,
   const VkDescriptorUpdateTemplateCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkDescriptorUpdateTemplate *pDescriptorUpdateTemplate)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   return wrapper_create_update_template(device, pCreateInfo, pAllocator,
                                         pDescriptorUpdateTemplate);
}

static void
wrapper_destroy_update_template(struct wrapper_device *device,
   VkDescriptorUpdateTemplate descriptorUpdateTemplate,
   const VkAllocationCallbacks *pAllocator)
{
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   wrapper_null_template_forget(device, descriptorUpdateTemplate);
   if (device->emulate_push_descriptor && descriptorUpdateTemplate) {
      simple_mtx_lock(&device->push_mutex);
      struct wrapper_push_template *rec = _mesa_hash_table_u64_search(
         device->push_template_table, (uint64_t)descriptorUpdateTemplate);
      if (rec) {
         _mesa_hash_table_u64_remove(device->push_template_table,
                                     (uint64_t)descriptorUpdateTemplate);
         free(rec);
      }
      simple_mtx_unlock(&device->push_mutex);
   }
   PFN_vkDestroyDescriptorUpdateTemplate destroy_fn =
      dt->DestroyDescriptorUpdateTemplate ? dt->DestroyDescriptorUpdateTemplate
                                          : dt->DestroyDescriptorUpdateTemplateKHR;
   destroy_fn(device->dispatch_handle, descriptorUpdateTemplate, pAllocator);
}

static void
wrapper_dynamic_render_objects_reset(struct wrapper_command_buffer *wcb)
{
   struct wrapper_device *device = wcb->device;
   list_for_each_entry_safe(struct wrapper_dynamic_render_object, object,
                            &wcb->dynamic_render_objects, link) {
      if (object->framebuffer)
         device->dispatch_table.DestroyFramebuffer(device->dispatch_handle,
                                                    object->framebuffer, NULL);
      if (object->render_pass)
         device->dispatch_table.DestroyRenderPass(device->dispatch_handle,
                                                   object->render_pass, NULL);
      list_del(&object->link);
      free(object);
   }
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyDescriptorUpdateTemplate(VkDevice _device,
   VkDescriptorUpdateTemplate descriptorUpdateTemplate,
   const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   wrapper_destroy_update_template(device, descriptorUpdateTemplate, pAllocator);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                          const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wrapper_dynamic_render_objects_reset(wcb);
   if (wcb->device->emulate_push_descriptor)
      wrapper_push_pool_reset_all(wcb);
   wcb->emu_pipeline = wcb->emu_applied = VK_NULL_HANDLE;
   wcb->emu_cull = VK_CULL_MODE_NONE;
   wcb->emu_front = VK_FRONT_FACE_COUNTER_CLOCKWISE;
   wcb->emu_flip_y = false;
   wcb->xfb_strip = wcb->xfb_active = wcb->ib_valid = false;
   wcb->mv_set = NULL;
   VkResult begin_result =
      wcb->device->dispatch_table.BeginCommandBuffer(wcb->dispatch_handle,
                                                     pBeginInfo);
   return begin_result;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   VkResult result = wcb->device->dispatch_table.EndCommandBuffer(
      wcb->dispatch_handle);
   return result;
}

static VkPipelineStageFlags
wrapper_stage_mask2_to_legacy(VkPipelineStageFlags2 stages, bool source)
{
   VkPipelineStageFlags legacy = (VkPipelineStageFlags)stages;

   /* Synchronization2 added stage bits above the legacy 32-bit range.  The
    * Tegra ICD cannot name those stages individually, so widen the dependency
    * to all commands.  This is conservative, but preserves ordering. */
   if (stages >> 32)
      legacy |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;

   if (!legacy)
      legacy = source ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                      : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

   return legacy;
}

static VkAccessFlags
wrapper_access_mask2_to_legacy(VkAccessFlags2 access)
{
   VkAccessFlags legacy = (VkAccessFlags)access;

   /* Access2 also has bits with no legacy spelling.  MEMORY_READ/WRITE are
    * valid conservative substitutes when paired with ALL_COMMANDS. */
   if (access >> 32)
      legacy |= VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;

   return legacy;
}

static void
wrapper_pipeline_barrier2(struct wrapper_command_buffer *wcb,
                          const VkDependencyInfo *pDependencyInfo)
{
   struct wrapper_device *device = wcb->device;

   if (device->dispatch_table.CmdPipelineBarrier2) {
      device->dispatch_table.CmdPipelineBarrier2(wcb->dispatch_handle,
                                                  pDependencyInfo);
      return;
   }
   if (!wrapper_lowers_core13(device))
      return;

   const uint32_t memory_count = pDependencyInfo->memoryBarrierCount;
   const uint32_t buffer_count = pDependencyInfo->bufferMemoryBarrierCount;
   const uint32_t image_count = pDependencyInfo->imageMemoryBarrierCount;
   VkMemoryBarrier *memory = calloc(memory_count, sizeof(*memory));
   VkBufferMemoryBarrier *buffers = calloc(buffer_count, sizeof(*buffers));
   VkImageMemoryBarrier *images = calloc(image_count, sizeof(*images));
   VkPipelineStageFlags src_stages = 0;
   VkPipelineStageFlags dst_stages = 0;

   if ((!memory && memory_count) || (!buffers && buffer_count) ||
       (!images && image_count)) {
      /* Command recording entry points cannot report allocation failures.
       * Preserve safety by recording a full memory dependency instead. */
      VkMemoryBarrier fallback = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
         .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT |
                          VK_ACCESS_MEMORY_WRITE_BIT,
      };
      device->dispatch_table.CmdPipelineBarrier(
         wcb->dispatch_handle, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, pDependencyInfo->dependencyFlags,
         1, &fallback, 0, NULL, 0, NULL);
      free(memory);
      free(buffers);
      free(images);
      return;
   }

   for (uint32_t i = 0; i < memory_count; i++) {
      const VkMemoryBarrier2 *src = &pDependencyInfo->pMemoryBarriers[i];
      src_stages |= wrapper_stage_mask2_to_legacy(src->srcStageMask, true);
      dst_stages |= wrapper_stage_mask2_to_legacy(src->dstStageMask, false);
      memory[i] = (VkMemoryBarrier) {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
         .pNext = src->pNext,
         .srcAccessMask = wrapper_access_mask2_to_legacy(src->srcAccessMask),
         .dstAccessMask = wrapper_access_mask2_to_legacy(src->dstAccessMask),
      };
   }

   for (uint32_t i = 0; i < buffer_count; i++) {
      const VkBufferMemoryBarrier2 *src =
         &pDependencyInfo->pBufferMemoryBarriers[i];
      src_stages |= wrapper_stage_mask2_to_legacy(src->srcStageMask, true);
      dst_stages |= wrapper_stage_mask2_to_legacy(src->dstStageMask, false);
      buffers[i] = (VkBufferMemoryBarrier) {
         .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
         .pNext = src->pNext,
         .srcAccessMask = wrapper_access_mask2_to_legacy(src->srcAccessMask),
         .dstAccessMask = wrapper_access_mask2_to_legacy(src->dstAccessMask),
         .srcQueueFamilyIndex = src->srcQueueFamilyIndex,
         .dstQueueFamilyIndex = src->dstQueueFamilyIndex,
         .buffer = src->buffer,
         .offset = src->offset,
         .size = src->size,
      };
   }

   for (uint32_t i = 0; i < image_count; i++) {
      const VkImageMemoryBarrier2 *src =
         &pDependencyInfo->pImageMemoryBarriers[i];
      src_stages |= wrapper_stage_mask2_to_legacy(src->srcStageMask, true);
      dst_stages |= wrapper_stage_mask2_to_legacy(src->dstStageMask, false);
      images[i] = (VkImageMemoryBarrier) {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
         .pNext = src->pNext,
         .srcAccessMask = wrapper_access_mask2_to_legacy(src->srcAccessMask),
         .dstAccessMask = wrapper_access_mask2_to_legacy(src->dstAccessMask),
         .oldLayout = src->oldLayout,
         .newLayout = src->newLayout,
         .srcQueueFamilyIndex = src->srcQueueFamilyIndex,
         .dstQueueFamilyIndex = src->dstQueueFamilyIndex,
         .image = src->image,
         .subresourceRange = src->subresourceRange,
      };
   }

   if (!src_stages)
      src_stages = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
   if (!dst_stages)
      dst_stages = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

   device->dispatch_table.CmdPipelineBarrier(
      wcb->dispatch_handle, src_stages, dst_stages,
      pDependencyInfo->dependencyFlags, memory_count, memory, buffer_count,
      buffers, image_count, images);

   free(memory);
   free(buffers);
   free(images);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                            const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wrapper_pipeline_barrier2(wcb, pDependencyInfo);
}

#define WRAPPER_DYNAMIC_MAX_COLOR_ATTACHMENTS 8
#define WRAPPER_DYNAMIC_MAX_ATTACHMENTS \
   (WRAPPER_DYNAMIC_MAX_COLOR_ATTACHMENTS * 2 + 2)

static const VkPipelineRenderingCreateInfo *
wrapper_find_pipeline_rendering_info(const void *pNext)
{
   const VkBaseInStructure *current = pNext;
   while (current) {
      if (current->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO)
         return (const VkPipelineRenderingCreateInfo *)current;
      current = current->pNext;
   }
   return NULL;
}

static VkResult
wrapper_create_legacy_render_pass_for_pipeline(
   struct wrapper_device *device,
   const VkPipelineRenderingCreateInfo *rendering,
   VkSampleCountFlagBits samples,
   VkRenderPass *render_pass)
{
   if (rendering->colorAttachmentCount >
       WRAPPER_DYNAMIC_MAX_COLOR_ATTACHMENTS)
      return VK_ERROR_FEATURE_NOT_PRESENT;

   VkAttachmentDescription attachments[WRAPPER_DYNAMIC_MAX_ATTACHMENTS] = {0};
   VkAttachmentReference colors[WRAPPER_DYNAMIC_MAX_COLOR_ATTACHMENTS];
   uint32_t attachment_count = 0;

   for (uint32_t i = 0; i < rendering->colorAttachmentCount; i++) {
      colors[i] = (VkAttachmentReference) {
         .attachment = VK_ATTACHMENT_UNUSED,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      };
      if (rendering->pColorAttachmentFormats[i] == VK_FORMAT_UNDEFINED)
         continue;
      colors[i].attachment = attachment_count;
      attachments[attachment_count++] = (VkAttachmentDescription) {
         .format = rendering->pColorAttachmentFormats[i],
         .samples = samples,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      };
   }

   VkAttachmentReference depth = {
      .attachment = VK_ATTACHMENT_UNUSED,
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
   };
   VkFormat depth_format = rendering->depthAttachmentFormat != VK_FORMAT_UNDEFINED
      ? rendering->depthAttachmentFormat : rendering->stencilAttachmentFormat;
   if (rendering->depthAttachmentFormat != VK_FORMAT_UNDEFINED &&
       rendering->stencilAttachmentFormat != VK_FORMAT_UNDEFINED &&
       rendering->depthAttachmentFormat != rendering->stencilAttachmentFormat) {
      WRAPPER_LOG(error,
         "Cannot lower dynamic rendering with different depth/stencil formats");
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }
   if (depth_format != VK_FORMAT_UNDEFINED) {
      depth.attachment = attachment_count;
      attachments[attachment_count++] = (VkAttachmentDescription) {
         .format = depth_format,
         .samples = samples,
         .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE,
         .initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      };
   }

   VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = rendering->colorAttachmentCount,
      .pColorAttachments = colors,
      .pDepthStencilAttachment = depth.attachment != VK_ATTACHMENT_UNUSED
         ? &depth : NULL,
   };
   VkRenderPassMultiviewCreateInfo multiview = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO,
      .subpassCount = 1,
      .pViewMasks = &rendering->viewMask,
   };
   VkRenderPassCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .pNext = rendering->viewMask ? &multiview : NULL,
      .attachmentCount = attachment_count,
      .pAttachments = attachments,
      .subpassCount = 1,
      .pSubpasses = &subpass,
   };
   return device->dispatch_table.CreateRenderPass(device->dispatch_handle,
                                                   &info, NULL, render_pass);
}

static bool
wrapper_lookup_image_view(struct wrapper_device *device, VkImageView handle,
                          struct wrapper_image_view *out)
{
   bool found = false;
   simple_mtx_lock(&device->resource_mutex);
   struct wrapper_image_view *view =
      _mesa_hash_table_u64_search(device->image_view_table, (uint64_t)handle);
   if (view) {
      *out = *view;
      found = true;
   }
   simple_mtx_unlock(&device->resource_mutex);
   return found;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdBeginRendering(VkCommandBuffer commandBuffer,
                          const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;


   if (device->dispatch_table.CmdBeginRendering) {
      device->dispatch_table.CmdBeginRendering(wcb->dispatch_handle,
                                                pRenderingInfo);
      wcb->dynamic_rendering_active = true;
      return;
   }
   if (!wrapper_lowers_core13(device))
      return;

   if (pRenderingInfo->colorAttachmentCount >
       WRAPPER_DYNAMIC_MAX_COLOR_ATTACHMENTS) {
      WRAPPER_LOG(error, "Too many dynamic-rendering color attachments: %u",
                  pRenderingInfo->colorAttachmentCount);
      return;
   }

   VkAttachmentDescription attachments[WRAPPER_DYNAMIC_MAX_ATTACHMENTS] = {0};
   VkAttachmentReference colors[WRAPPER_DYNAMIC_MAX_COLOR_ATTACHMENTS];
   VkAttachmentReference resolves[WRAPPER_DYNAMIC_MAX_COLOR_ATTACHMENTS];
   VkImageView views[WRAPPER_DYNAMIC_MAX_ATTACHMENTS] = {0};
   VkClearValue clears[WRAPPER_DYNAMIC_MAX_ATTACHMENTS] = {0};
   uint32_t attachment_count = 0;
   bool has_resolve = false;

   for (uint32_t i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      const VkRenderingAttachmentInfo *src =
         &pRenderingInfo->pColorAttachments[i];
      colors[i] = (VkAttachmentReference) {
         .attachment = VK_ATTACHMENT_UNUSED,
         .layout = src->imageLayout,
      };
      resolves[i] = (VkAttachmentReference) {
         .attachment = VK_ATTACHMENT_UNUSED,
         .layout = src->resolveImageLayout,
      };
      if (src->imageView == VK_NULL_HANDLE)
         continue;

      struct wrapper_image_view view;
      if (!wrapper_lookup_image_view(device, src->imageView, &view)) {
         WRAPPER_LOG(error, "Dynamic rendering references unknown image view %p",
                     (void *)(uintptr_t)src->imageView);
         return;
      }
      colors[i].attachment = attachment_count;
      views[attachment_count] = src->imageView;
      clears[attachment_count] = src->clearValue;
      attachments[attachment_count++] = (VkAttachmentDescription) {
         .format = view.format,
         .samples = view.samples,
         .loadOp = src->loadOp,
         .storeOp = src->storeOp,
         .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = src->imageLayout,
         .finalLayout = src->imageLayout,
      };

      if (src->resolveMode != VK_RESOLVE_MODE_NONE &&
          src->resolveImageView != VK_NULL_HANDLE) {
         struct wrapper_image_view resolve_view;
         if (!wrapper_lookup_image_view(device, src->resolveImageView,
                                        &resolve_view)) {
            WRAPPER_LOG(error, "Dynamic rendering references unknown resolve view");
            return;
         }
         has_resolve = true;
         resolves[i].attachment = attachment_count;
         views[attachment_count] = src->resolveImageView;
         attachments[attachment_count++] = (VkAttachmentDescription) {
            .format = resolve_view.format,
            .samples = resolve_view.samples,
            .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = src->resolveImageLayout,
            .finalLayout = src->resolveImageLayout,
         };
      }
   }

   VkAttachmentReference depth_ref = {
      .attachment = VK_ATTACHMENT_UNUSED,
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
   };
   const VkRenderingAttachmentInfo *depth_src = pRenderingInfo->pDepthAttachment;
   const VkRenderingAttachmentInfo *stencil_src = pRenderingInfo->pStencilAttachment;
   if (depth_src && stencil_src && depth_src->imageView != VK_NULL_HANDLE &&
       stencil_src->imageView != VK_NULL_HANDLE &&
       depth_src->imageView != stencil_src->imageView) {
      WRAPPER_LOG(error,
         "Cannot lower dynamic rendering with separate depth/stencil views");
      return;
   }

   const VkRenderingAttachmentInfo *ds_src =
      depth_src && depth_src->imageView != VK_NULL_HANDLE ? depth_src :
      stencil_src && stencil_src->imageView != VK_NULL_HANDLE ? stencil_src : NULL;
   if (ds_src) {
      struct wrapper_image_view view;
      if (!wrapper_lookup_image_view(device, ds_src->imageView, &view)) {
         WRAPPER_LOG(error, "Dynamic rendering references unknown depth view");
         return;
      }
      depth_ref.attachment = attachment_count;
      depth_ref.layout = ds_src->imageLayout;
      views[attachment_count] = ds_src->imageView;
      clears[attachment_count] = ds_src->clearValue;
      if (depth_src)
         clears[attachment_count].depthStencil.depth =
            depth_src->clearValue.depthStencil.depth;
      if (stencil_src)
         clears[attachment_count].depthStencil.stencil =
            stencil_src->clearValue.depthStencil.stencil;
      attachments[attachment_count++] = (VkAttachmentDescription) {
         .format = view.format,
         .samples = view.samples,
         .loadOp = depth_src ? depth_src->loadOp : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .storeOp = depth_src ? depth_src->storeOp : VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .stencilLoadOp = stencil_src ? stencil_src->loadOp
                                      : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
         .stencilStoreOp = stencil_src ? stencil_src->storeOp
                                       : VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .initialLayout = ds_src->imageLayout,
         .finalLayout = ds_src->imageLayout,
      };
      if ((depth_src && depth_src->resolveMode != VK_RESOLVE_MODE_NONE) ||
          (stencil_src && stencil_src->resolveMode != VK_RESOLVE_MODE_NONE))
         WRAPPER_LOG(error,
            "Depth/stencil dynamic-rendering resolve is not emulated");
   }

   VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
      .pColorAttachments = colors,
      .pResolveAttachments = has_resolve ? resolves : NULL,
      .pDepthStencilAttachment = depth_ref.attachment != VK_ATTACHMENT_UNUSED
         ? &depth_ref : NULL,
   };
   VkRenderPassMultiviewCreateInfo multiview = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO,
      .subpassCount = 1,
      .pViewMasks = &pRenderingInfo->viewMask,
   };
   VkRenderPassCreateInfo rp_info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .pNext = pRenderingInfo->viewMask ? &multiview : NULL,
      .attachmentCount = attachment_count,
      .pAttachments = attachments,
      .subpassCount = 1,
      .pSubpasses = &subpass,
   };
   VkRenderPass render_pass = VK_NULL_HANDLE;
   VkResult result = device->dispatch_table.CreateRenderPass(
      device->dispatch_handle, &rp_info, NULL, &render_pass);
   if (result != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to lower dynamic render pass: %d", result);
      return;
   }

   VkFramebufferCreateInfo fb_info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = render_pass,
      .attachmentCount = attachment_count,
      .pAttachments = views,
      .width = pRenderingInfo->renderArea.offset.x +
               pRenderingInfo->renderArea.extent.width,
      .height = pRenderingInfo->renderArea.offset.y +
                pRenderingInfo->renderArea.extent.height,
      .layers = pRenderingInfo->viewMask ? 1 : MAX2(1, pRenderingInfo->layerCount),
   };
   VkFramebuffer framebuffer = VK_NULL_HANDLE;
   result = device->dispatch_table.CreateFramebuffer(device->dispatch_handle,
                                                       &fb_info, NULL,
                                                       &framebuffer);
   if (result != VK_SUCCESS) {
      device->dispatch_table.DestroyRenderPass(device->dispatch_handle,
                                                render_pass, NULL);
      WRAPPER_LOG(error, "Failed to lower dynamic framebuffer: %d", result);
      return;
   }

   struct wrapper_dynamic_render_object *object = calloc(1, sizeof(*object));
   if (!object) {
      device->dispatch_table.DestroyFramebuffer(device->dispatch_handle,
                                                  framebuffer, NULL);
      device->dispatch_table.DestroyRenderPass(device->dispatch_handle,
                                                render_pass, NULL);
      return;
   }
   object->render_pass = render_pass;
   object->framebuffer = framebuffer;
   list_addtail(&object->link, &wcb->dynamic_render_objects);

   VkRenderPassBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = render_pass,
      .framebuffer = framebuffer,
      .renderArea = pRenderingInfo->renderArea,
      .clearValueCount = attachment_count,
      .pClearValues = clears,
   };
   device->dispatch_table.CmdBeginRenderPass(
      wcb->dispatch_handle, &begin,
      (pRenderingInfo->flags & VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT)
         ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS
         : VK_SUBPASS_CONTENTS_INLINE);
   wcb->dynamic_rendering_active = true;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdEndRendering(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdEndRendering)
      wcb->device->dispatch_table.CmdEndRendering(wcb->dispatch_handle);
   else if (wcb->dynamic_rendering_active)
      wcb->device->dispatch_table.CmdEndRenderPass(wcb->dispatch_handle);
   wcb->dynamic_rendering_active = false;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateGraphicsPipelines(VkDevice _device, VkPipelineCache pipelineCache,
                                uint32_t createInfoCount,
                                const VkGraphicsPipelineCreateInfo *pCreateInfos,
                                const VkAllocationCallbacks *pAllocator,
                                VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkGraphicsPipelineCreateInfo *legacy = NULL;
   VkRenderPass *render_passes = NULL;
   const VkGraphicsPipelineCreateInfo *driver_infos = pCreateInfos;

   if (wrapper_lowers_core13(device) &&
       !device->dispatch_table.CmdBeginRendering && createInfoCount) {
      legacy = calloc(createInfoCount, sizeof(*legacy));
      render_passes = calloc(createInfoCount, sizeof(*render_passes));
      if (!legacy || !render_passes) {
         free(legacy);
         free(render_passes);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      memcpy(legacy, pCreateInfos, createInfoCount * sizeof(*legacy));

      for (uint32_t i = 0; i < createInfoCount; i++) {
         const VkPipelineRenderingCreateInfo *rendering =
            wrapper_find_pipeline_rendering_info(pCreateInfos[i].pNext);
         if (!rendering || pCreateInfos[i].renderPass != VK_NULL_HANDLE)
            continue;
         VkSampleCountFlagBits samples = pCreateInfos[i].pMultisampleState
            ? pCreateInfos[i].pMultisampleState->rasterizationSamples
            : VK_SAMPLE_COUNT_1_BIT;
         VkResult rp_result = wrapper_create_legacy_render_pass_for_pipeline(
            device, rendering, samples, &render_passes[i]);
         if (rp_result != VK_SUCCESS) {
            for (uint32_t j = 0; j < i; j++)
               if (render_passes[j])
                  device->dispatch_table.DestroyRenderPass(
                     device->dispatch_handle, render_passes[j], NULL);
            free(legacy);
            free(render_passes);
            return rp_result;
         }
         legacy[i].renderPass = render_passes[i];
         legacy[i].subpass = 0;
         /* The base ICD does not support dynamic rendering.  Once a compatible
          * legacy render pass is supplied, do not also pass its Vulkan 1.3
          * VkPipelineRenderingCreateInfo to that Vulkan 1.1 driver.  D8VK puts
          * this structure at the head of the chain (and currently it is the
          * only entry), so unlink it from the driver-facing create info. */
         if (pCreateInfos[i].pNext == rendering)
            legacy[i].pNext = rendering->pNext;
         WRAPPER_LOG(info,
            "Lowering dynamic graphics pipeline %u to legacy render pass %p; strippedRenderingInfo=%u",
            i, (void *)(uintptr_t)render_passes[i],
            pCreateInfos[i].pNext == rendering);
      }
      driver_infos = legacy;
   }

   /* The pipeline emulations (clip / cull distance, polygonMode LINE / POINT,
    * depthClamp, the viewport count) rewrite the create infos here. `driver_infos`
    * stays the description the application (or the render pass lowering above)
    * gave; `native_infos` is what the driver is asked to build. */
   struct wrapper_emu_rewrite rewrite;
   const VkGraphicsPipelineCreateInfo *native_infos = driver_infos;

   memset(&rewrite, 0, sizeof(rewrite));
#if WRAPPER_CONFIG_PIPELINE_REWRITE
   native_infos = wrapper_emu_rewrite_graphics(device, createInfoCount, driver_infos, &rewrite);
#endif

   /* the handles are only ever looked at again if the driver refuses the rewrite */
   if (native_infos != driver_infos)
      for (uint32_t i = 0; i < createInfoCount; i++)
         pPipelines[i] = VK_NULL_HANDLE;

   VkResult result = device->dispatch_table.CreateGraphicsPipelines(
      device->dispatch_handle, pipelineCache, createInfoCount, native_infos,
      pAllocator, pPipelines);
   bool rewritten = native_infos != driver_infos;

#if WRAPPER_CONFIG_PIPELINE_REWRITE && WRAPPER_CONFIG_PIPELINE_REWRITE_RETRY
   /* A rewritten pipeline the driver refuses: build the whole call again from
    * the original descriptions. (Not for "out of memory" / "device lost": the
    * second attempt could not do better.) */
   if (native_infos != driver_infos && result < 0 &&
       result != VK_ERROR_OUT_OF_HOST_MEMORY &&
       result != VK_ERROR_OUT_OF_DEVICE_MEMORY &&
       result != VK_ERROR_DEVICE_LOST) {
      WRAPPER_LOG(error, "A rewritten pipeline was refused by the driver (result %d); "
                         "creating %u pipeline(s) again as the application described them",
                  result, createInfoCount);
      for (uint32_t i = 0; i < createInfoCount; i++) {
         if (pPipelines[i] != VK_NULL_HANDLE)
            device->dispatch_table.DestroyPipeline(device->dispatch_handle, pPipelines[i],
                                                   pAllocator);
         pPipelines[i] = VK_NULL_HANDLE;
      }
      result = device->dispatch_table.CreateGraphicsPipelines(
         device->dispatch_handle, pipelineCache, createInfoCount, driver_infos,
         pAllocator, pPipelines);
      rewritten = false;
   }
#endif
#if WRAPPER_CONFIG_PIPELINE_REWRITE
   if (result >= 0 && rewritten)
   {
      wrapper_emu_create_face_variants(device, &rewrite, pipelineCache, native_infos,
                                       pAllocator, pPipelines);
      wrapper_emu_register_xfb_strips(device, &rewrite, pPipelines);
      wrapper_emu_create_mv_variants(device, &rewrite, pipelineCache, native_infos,
                                     pAllocator, pPipelines);
   }
   wrapper_emu_rewrite_free(device, &rewrite);       /* safe when nothing was rewritten */
#endif

   if (render_passes) {
      for (uint32_t i = 0; i < createInfoCount; i++) {
         if (!render_passes[i])
            continue;
         if (pPipelines[i] == VK_NULL_HANDLE) {
            device->dispatch_table.DestroyRenderPass(device->dispatch_handle,
                                                      render_passes[i], NULL);
            continue;
         }
         struct wrapper_dynamic_pipeline *pipeline = calloc(1, sizeof(*pipeline));
         if (!pipeline) {
            /* Keep the render pass alive until device teardown rather than
             * invalidate a successfully created pipeline. */
            continue;
         }
         pipeline->pipeline = pPipelines[i];
         pipeline->render_pass = render_passes[i];
         simple_mtx_lock(&device->resource_mutex);
         _mesa_hash_table_u64_insert(device->dynamic_pipeline_table,
                                     (uint64_t)pPipelines[i], pipeline);
         simple_mtx_unlock(&device->resource_mutex);
      }
   }
   free(legacy);
   free(render_passes);
   WRAPPER_LOG(info, "CreateGraphicsPipelines result %d", result);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyPipeline(VkDevice _device, VkPipeline pipeline,
                        const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   struct wrapper_dynamic_pipeline *dynamic = NULL;

   simple_mtx_lock(&device->resource_mutex);
   dynamic = _mesa_hash_table_u64_search(device->dynamic_pipeline_table,
                                         (uint64_t)pipeline);
   if (dynamic)
      _mesa_hash_table_u64_remove(device->dynamic_pipeline_table,
                                  (uint64_t)pipeline);
   simple_mtx_unlock(&device->resource_mutex);

   wrapper_emu_destroy_face_variants(device, pipeline, pAllocator);
   device->dispatch_table.DestroyPipeline(device->dispatch_handle, pipeline,
                                           pAllocator);
   if (dynamic) {
      device->dispatch_table.DestroyRenderPass(device->dispatch_handle,
                                                dynamic->render_pass, NULL);
      free(dynamic);
   }
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDraw(VkCommandBuffer commandBuffer, uint32_t vertexCount,
                uint32_t instanceCount, uint32_t firstVertex,
                uint32_t firstInstance)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wrapper_emu_draw_strip(wcb, vertexCount, instanceCount, firstVertex, firstInstance))
      return;
   WRAPPER_MV_REPLAY(wcb, wcb->device->dispatch_table.CmdDraw(
      wcb->dispatch_handle, vertexCount, instanceCount, firstVertex, firstInstance));
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawIndexed(VkCommandBuffer commandBuffer, uint32_t indexCount,
                       uint32_t instanceCount, uint32_t firstIndex,
                       int32_t vertexOffset, uint32_t firstInstance)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   WRAPPER_MV_REPLAY(wcb, wcb->device->dispatch_table.CmdDrawIndexed(
      wcb->dispatch_handle, indexCount, instanceCount, firstIndex,
      vertexOffset, firstInstance));
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_ResetCommandBuffer(VkCommandBuffer commandBuffer,
                          VkCommandBufferResetFlags flags)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wrapper_dynamic_render_objects_reset(wcb);
   if (wcb->device->emulate_push_descriptor)
      wrapper_push_pool_reset_all(wcb);
   return wcb->device->dispatch_table.ResetCommandBuffer(wcb->dispatch_handle,
                                                         flags);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_ResetCommandPool(VkDevice _device, VkCommandPool commandPool,
                        VkCommandPoolResetFlags flags)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   /* Both of these walk the device's whole command-buffer list under its lock,
    * so do it only when something can have put objects there. */
   if (device->emulate_push_descriptor ||
       device->physical->emulate_imageless_framebuffer ||
       device->physical->emulate_vulkan13) {
      simple_mtx_lock(&device->resource_mutex);
      list_for_each_entry(struct wrapper_command_buffer, wcb,
                          &device->command_buffer_list, link) {
         if (wcb->pool == commandPool) {
            wrapper_dynamic_render_objects_reset(wcb);
            if (device->emulate_push_descriptor)
               wrapper_push_pool_reset_all(wcb);
         }
      }
      simple_mtx_unlock(&device->resource_mutex);
   }
   return device->dispatch_table.ResetCommandPool(device->dispatch_handle,
                                                  commandPool, flags);
}

static const char *
wrapper_fault_addr_type_str(VkDeviceFaultAddressTypeEXT t)
{
   switch (t) {
   case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT:                        return "none";
   case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT:               return "read-invalid";
   case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT:              return "write-invalid";
   case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT:            return "execute-invalid";
   case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT: return "ip-unknown";
   case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT: return "ip-invalid";
   case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT:  return "ip-fault";
   default:                                                          return "unknown";
   }
}

/* On VK_ERROR_DEVICE_LOST, pull the VK_EXT_device_fault report so a black
 * screen / GPU hang shows WHERE it faulted (address + vendor codes) instead of
 * just a generic device-lost on the next submit. Emitted straight to stderr
 * under WRAPPER_DIAG -- exactly like wrapper_emit_diag's capability block -- so
 * it lands in the shared per-game diag file regardless of WRAPPER_LOG_LEVEL. A
 * device-lost is precisely when you most need this and least want it hidden
 * behind a log flag a tester forgot to set. */
static void
wrapper_log_device_fault(struct wrapper_device *device)
{
   PFN_vkGetDeviceFaultInfoEXT get_fault_info =
      device->dispatch_table.GetDeviceFaultInfoEXT;

   if (!device->device_fault_enabled || !get_fault_info)
      return;

   static int diag = -1;
   if (diag == -1)
      diag = getenv(WRAPPER_ENV_DIAG) ? atoi(getenv(WRAPPER_ENV_DIAG)) : 0;
   if (!diag)
      return;

   VkDeviceFaultCountsEXT counts = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT,
   };
   if (get_fault_info(device->dispatch_handle, &counts, NULL) != VK_SUCCESS)
      return;

   VkDeviceFaultInfoEXT info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
   };
   if (counts.addressInfoCount)
      info.pAddressInfos =
         calloc(counts.addressInfoCount, sizeof(VkDeviceFaultAddressInfoEXT));
   if (counts.vendorInfoCount)
      info.pVendorInfos =
         calloc(counts.vendorInfoCount, sizeof(VkDeviceFaultVendorInfoEXT));
   /* We don't consume the opaque vendor crash dump. */
   counts.vendorBinarySize = 0;

#define DF(...) fprintf(stderr, "[WRAPPER_DIAG] " __VA_ARGS__)
   if (get_fault_info(device->dispatch_handle, &counts, &info) == VK_SUCCESS) {
      DF("==== VK_ERROR_DEVICE_LOST: GPU fault report ====\n");
      DF("  description: %s\n", info.description);

      for (uint32_t i = 0; info.pAddressInfos && i < counts.addressInfoCount; i++) {
         const VkDeviceFaultAddressInfoEXT *a = &info.pAddressInfos[i];
         /* reportedAddress is only exact to addressPrecision (a power of two):
          * the faulting address lies within that aligned range. */
         DF("  address fault[%u]: type=%s reportedAddress=0x%llx precision=0x%llx\n",
            i, wrapper_fault_addr_type_str(a->addressType),
            (unsigned long long)a->reportedAddress,
            (unsigned long long)a->addressPrecision);
      }
      for (uint32_t i = 0; info.pVendorInfos && i < counts.vendorInfoCount; i++) {
         const VkDeviceFaultVendorInfoEXT *v = &info.pVendorInfos[i];
         DF("  vendor fault[%u]: %s code=0x%llx data=0x%llx\n",
            i, v->description,
            (unsigned long long)v->vendorFaultCode,
            (unsigned long long)v->vendorFaultData);
      }
      DF("================================================\n");
   }
#undef DF

   free(info.pAddressInfos);
   free(info.pVendorInfos);
}

/* ------------------------------------------------------------ frame timing
 *
 * One line per second (WRAPPER_LOG_LEVEL containing "info") says where the
 * frame time goes: how many frames were presented, and how long the calls an
 * application waits in took on average and at most -- vkQueuePresentKHR (a slow
 * one is a copy through the CPU), vkAcquireNextImageKHR (the display or the
 * compositor), vkQueueSubmit / vkQueueSubmit2 (the driver) and vkWaitForFences
 * (the GPU). A run that is slow for no visible reason shows its cause here.
 * With logging off the cost is one atomic load per call.
 *
 * Lock-free: the counters are added with relaxed atomics, and the first present
 * after a full second wins the right to take the numbers and write the line. */
#if WRAPPER_CONFIG_FRAME_STATS_LOG

static uint64_t
wrapper_now_ns(void)
{
   struct timespec ts;

   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void
wrapper_frame_stats_write(const uint64_t *calls, const uint64_t *total_ns,
                          const uint64_t *max_ns, uint64_t elapsed_ns)
{
#define AVG_MS(k) ((calls)[k] ? (double)(total_ns)[k] / (double)(calls)[k] / 1e6 : 0.0)
#define MAX_MS(k) ((double)(max_ns)[k] / 1e6)
   const double secs = (double)elapsed_ns / 1e9;
   const double frames = (double)calls[WRAPPER_FRAME_PRESENT];

   WRAPPER_LOG(info,
      "frame timing: %.0f frame(s) in %.2f s = %.1f fps (%.2f ms per frame) | "
      "per call, average / worst in ms: present %.2f / %.2f, "
      "acquire %.2f / %.2f (x%llu), submit %.2f / %.2f (x%llu), "
      "fence wait %.2f / %.2f (x%llu)",
      frames, secs, secs > 0.0 ? frames / secs : 0.0,
      frames > 0.0 ? secs * 1000.0 / frames : 0.0,
      AVG_MS(WRAPPER_FRAME_PRESENT), MAX_MS(WRAPPER_FRAME_PRESENT),
      AVG_MS(WRAPPER_FRAME_ACQUIRE), MAX_MS(WRAPPER_FRAME_ACQUIRE),
      (unsigned long long)calls[WRAPPER_FRAME_ACQUIRE],
      AVG_MS(WRAPPER_FRAME_SUBMIT), MAX_MS(WRAPPER_FRAME_SUBMIT),
      (unsigned long long)calls[WRAPPER_FRAME_SUBMIT],
      AVG_MS(WRAPPER_FRAME_WAIT), MAX_MS(WRAPPER_FRAME_WAIT),
      (unsigned long long)calls[WRAPPER_FRAME_WAIT]);
#undef AVG_MS
#undef MAX_MS
}

static void
wrapper_frame_stat(struct wrapper_frame_stats *s, enum wrapper_frame_call kind,
                   uint64_t t0, uint64_t t1)
{
   const uint64_t ns = t1 - t0;
   uint64_t max = __atomic_load_n(&s->max_ns[kind], __ATOMIC_RELAXED);
   uint64_t window;

   __atomic_fetch_add(&s->calls[kind], 1, __ATOMIC_RELAXED);
   __atomic_fetch_add(&s->total_ns[kind], ns, __ATOMIC_RELAXED);
   while (ns > max &&
          !__atomic_compare_exchange_n(&s->max_ns[kind], &max, ns, true,
                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      ;

   /* the line is written at a frame boundary */
   if (kind != WRAPPER_FRAME_PRESENT)
      return;

   window = __atomic_load_n(&s->window_ns, __ATOMIC_RELAXED);
   if (!window) {
      /* the first frame starts the first window; what start-up counted is dropped */
      if (__atomic_compare_exchange_n(&s->window_ns, &window, t1, false,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
         for (unsigned k = 0; k < WRAPPER_FRAME_CALL_COUNT; k++) {
            __atomic_store_n(&s->calls[k], 0, __ATOMIC_RELAXED);
            __atomic_store_n(&s->total_ns[k], 0, __ATOMIC_RELAXED);
            __atomic_store_n(&s->max_ns[k], 0, __ATOMIC_RELAXED);
         }
      }
      return;
   }

   if (t1 <= window || t1 - window < 1000000000ull ||
       !__atomic_compare_exchange_n(&s->window_ns, &window, t1, false,
                                    __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      return;

   uint64_t calls[WRAPPER_FRAME_CALL_COUNT];
   uint64_t total_ns[WRAPPER_FRAME_CALL_COUNT];
   uint64_t max_ns[WRAPPER_FRAME_CALL_COUNT];

   for (unsigned k = 0; k < WRAPPER_FRAME_CALL_COUNT; k++) {
      calls[k] = __atomic_exchange_n(&s->calls[k], 0, __ATOMIC_RELAXED);
      total_ns[k] = __atomic_exchange_n(&s->total_ns[k], 0, __ATOMIC_RELAXED);
      max_ns[k] = __atomic_exchange_n(&s->max_ns[k], 0, __ATOMIC_RELAXED);
   }
   wrapper_frame_stats_write(calls, total_ns, max_ns, t1 - window);
}

#endif /* WRAPPER_CONFIG_FRAME_STATS_LOG */

#if WRAPPER_CONFIG_FRAME_STATS_LOG

/* Presenting and acquiring are Mesa's WSI (wsi_QueuePresentKHR and the
 * wsi_AcquireNextImage* functions of wsi_device_entrypoints); these entry points
 * only time it, and only while the log level asks for "info". Nothing else about
 * the call changes. With the switch off they do not exist and the WSI entry
 * points are called directly, as before. */
VKAPI_ATTR VkResult VKAPI_CALL
wrapper_QueuePresentKHR(VkQueue _queue, const VkPresentInfoKHR *pPresentInfo)
{
   if (WRAPPER_LOG_LEVEL(info)) {
      VK_FROM_HANDLE(wrapper_queue, queue, _queue);
      const uint64_t t0 = wrapper_now_ns();
      const VkResult result = wsi_QueuePresentKHR(_queue, pPresentInfo);

      wrapper_frame_stat(&queue->device->frame_stats, WRAPPER_FRAME_PRESENT,
                         t0, wrapper_now_ns());
      return result;
   }
   return wsi_QueuePresentKHR(_queue, pPresentInfo);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_AcquireNextImageKHR(VkDevice _device, VkSwapchainKHR swapchain,
                            uint64_t timeout, VkSemaphore semaphore,
                            VkFence fence, uint32_t *pImageIndex)
{
   if (WRAPPER_LOG_LEVEL(info)) {
      VK_FROM_HANDLE(wrapper_device, device, _device);
      const uint64_t t0 = wrapper_now_ns();
      const VkResult result = wsi_AcquireNextImageKHR(
         _device, swapchain, timeout, semaphore, fence, pImageIndex);

      wrapper_frame_stat(&device->frame_stats, WRAPPER_FRAME_ACQUIRE,
                         t0, wrapper_now_ns());
      return result;
   }
   return wsi_AcquireNextImageKHR(
      _device, swapchain, timeout, semaphore, fence, pImageIndex);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_AcquireNextImage2KHR(VkDevice _device,
                             const VkAcquireNextImageInfoKHR *pAcquireInfo,
                             uint32_t *pImageIndex)
{
   if (WRAPPER_LOG_LEVEL(info)) {
      VK_FROM_HANDLE(wrapper_device, device, _device);
      const uint64_t t0 = wrapper_now_ns();
      const VkResult result = wsi_AcquireNextImage2KHR(
         _device, pAcquireInfo, pImageIndex);

      wrapper_frame_stat(&device->frame_stats, WRAPPER_FRAME_ACQUIRE,
                         t0, wrapper_now_ns());
      return result;
   }
   return wsi_AcquireNextImage2KHR(_device, pAcquireInfo, pImageIndex);
}

#endif /* WRAPPER_CONFIG_FRAME_STATS_LOG */

static VkResult
wrapper_queue_submit_impl(VkQueue _queue, uint32_t submitCount,
                          const VkSubmitInfo *pSubmits, VkFence fence);
static VkResult
wrapper_queue_submit2_impl(VkQueue _queue, uint32_t submitCount,
                           const VkSubmitInfo2 *pSubmits, VkFence fence);

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_QueueSubmit(VkQueue _queue, uint32_t submitCount,
                    const VkSubmitInfo *pSubmits, VkFence fence)
{
#if WRAPPER_CONFIG_FRAME_STATS_LOG
   if (WRAPPER_LOG_LEVEL(info)) {
      VK_FROM_HANDLE(wrapper_queue, queue, _queue);
      const uint64_t t0 = wrapper_now_ns();
      const VkResult result = wrapper_queue_submit_impl(_queue, submitCount, pSubmits, fence);

      wrapper_frame_stat(&queue->device->frame_stats, WRAPPER_FRAME_SUBMIT,
                         t0, wrapper_now_ns());
      return result;
   }
#endif
   return wrapper_queue_submit_impl(_queue, submitCount, pSubmits, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_QueueSubmit2(VkQueue _queue, uint32_t submitCount,
                     const VkSubmitInfo2 *pSubmits, VkFence fence)
{
#if WRAPPER_CONFIG_FRAME_STATS_LOG
   if (WRAPPER_LOG_LEVEL(info)) {
      VK_FROM_HANDLE(wrapper_queue, queue, _queue);
      const uint64_t t0 = wrapper_now_ns();
      const VkResult result = wrapper_queue_submit2_impl(_queue, submitCount, pSubmits, fence);

      wrapper_frame_stat(&queue->device->frame_stats, WRAPPER_FRAME_SUBMIT,
                         t0, wrapper_now_ns());
      return result;
   }
#endif
   return wrapper_queue_submit2_impl(_queue, submitCount, pSubmits, fence);
}

static VkResult
wrapper_queue_submit_impl(VkQueue _queue, uint32_t submitCount,
                          const VkSubmitInfo* pSubmits, VkFence fence)
{
   VK_FROM_HANDLE(wrapper_queue, queue, _queue);
   if (queue->device->query_reset_queue && vk_device_is_lost(&queue->device->vk))
      return VK_ERROR_DEVICE_LOST;
   const bool serialise = wrapper_query_reset_owns_queue(queue);
   /* A zero-length VLA is undefined; vkQueueSubmit(count = 0, fence) is legal. */
   VkSubmitInfo wrapper_submits[submitCount ? submitCount : 1];
   VkCommandBuffer *command_buffers;
   VkResult result;

   struct wrapper_fence *wf = get_wrapper_fence_from_handle(queue->device, fence);

   for (int i = 0; i < submitCount; i++) {
      const VkSubmitInfo *submit_info = &pSubmits[i];
      command_buffers = malloc(sizeof(VkCommandBuffer) *
         submit_info->commandBufferCount);
      for (int j = 0; j < submit_info->commandBufferCount; j++) {
         VK_FROM_HANDLE(wrapper_command_buffer, wcb,
                        submit_info->pCommandBuffers[j]);
         wcb->fence = wf;
         command_buffers[j] = wcb->dispatch_handle;
         
      }
      wrapper_submits[i] = pSubmits[i];
      wrapper_submits[i].pCommandBuffers = command_buffers;
   }

   if (serialise)
      simple_mtx_lock(&queue->device->query_reset_mutex);
   result = queue->device->dispatch_table.QueueSubmit(
      queue->dispatch_handle, submitCount, wrapper_submits, fence);
   if (serialise)
      simple_mtx_unlock(&queue->device->query_reset_mutex);

   if (result != VK_SUCCESS)
      WRAPPER_LOG(error, "vkQueueSubmit failed, res %d", result);

   if (result == VK_ERROR_DEVICE_LOST)
      wrapper_log_device_fault(queue->device);

   for (int i = 0; i < submitCount; i++)
      free((void *)wrapper_submits[i].pCommandBuffers);

   return result;
}

static VkResult
wrapper_queue_submit2_impl(VkQueue _queue, uint32_t submitCount,
                           const VkSubmitInfo2* pSubmits, VkFence fence)
{
   VK_FROM_HANDLE(wrapper_queue, queue, _queue);
   if (queue->device->query_reset_queue && vk_device_is_lost(&queue->device->vk))
      return VK_ERROR_DEVICE_LOST;
   const bool serialise = wrapper_query_reset_owns_queue(queue);
   VkSubmitInfo2 wrapper_submits[submitCount ? submitCount : 1];
   VkCommandBufferSubmitInfo *command_buffers;
   VkResult result;

   struct wrapper_fence *wf = get_wrapper_fence_from_handle(queue->device, fence);

   for (int i = 0; i < submitCount; i++) {
      const VkSubmitInfo2 *submit_info = &pSubmits[i];
      command_buffers = malloc(sizeof(VkCommandBufferSubmitInfo) *
         submit_info->commandBufferInfoCount);
      for (int j = 0; j < submit_info->commandBufferInfoCount; j++) {
         VK_FROM_HANDLE(wrapper_command_buffer, wcb,
                        submit_info->pCommandBufferInfos[j].commandBuffer);
         wcb->fence = wf;
         command_buffers[j] = pSubmits[i].pCommandBufferInfos[j];
         command_buffers[j].commandBuffer = wcb->dispatch_handle;
      }
      wrapper_submits[i] = pSubmits[i];
      wrapper_submits[i].pCommandBufferInfos = command_buffers;
   }

   if (serialise)
      simple_mtx_lock(&queue->device->query_reset_mutex);
   if (queue->device->dispatch_table.QueueSubmit2) {
      result = queue->device->dispatch_table.QueueSubmit2(
         queue->dispatch_handle, submitCount, wrapper_submits, fence);
   } else if (!wrapper_lowers_core13(queue->device)) {
      result = VK_ERROR_FEATURE_NOT_PRESENT;
   } else {
      /* GameNative may expose a newer Vulkan core version than the Android
       * driver implements.  Newer D8VK consequently uses the Vulkan 1.3
       * vkQueueSubmit2 entry point, but Tegra's 1.1-era ICD has no function
       * pointer for it.  Calling that NULL pointer used to surface in 32-bit
       * Wine as an assertion in loader_thunks.c rather than a useful Vulkan
       * error.  Translate synchronization2 submits to the legacy operation.
       *
       * VkSemaphoreSubmitInfo carries timeline values inline whereas legacy
       * submit uses VkTimelineSemaphoreSubmitInfo.  Stage masks added by sync2
       * that cannot be represented in 32 bits are conservatively widened to
       * ALL_COMMANDS; this is slower only for that submission and preserves
       * ordering. */

      VkSubmitInfo *legacy = calloc(submitCount, sizeof(*legacy));
      VkSemaphore **waits = calloc(submitCount, sizeof(*waits));
      VkPipelineStageFlags **wait_stages =
         calloc(submitCount, sizeof(*wait_stages));
      VkCommandBuffer **commands = calloc(submitCount, sizeof(*commands));
      VkSemaphore **signals = calloc(submitCount, sizeof(*signals));
      uint64_t **wait_values = calloc(submitCount, sizeof(*wait_values));
      uint64_t **signal_values = calloc(submitCount, sizeof(*signal_values));
      VkTimelineSemaphoreSubmitInfo *timeline =
         calloc(submitCount, sizeof(*timeline));
      VkProtectedSubmitInfo *protected =
         calloc(submitCount, sizeof(*protected));

      if ((!legacy || !waits || !wait_stages || !commands || !signals ||
           !wait_values || !signal_values || !timeline || !protected) &&
          submitCount) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto legacy_submit_cleanup;
      }

      bool timeline_supported =
         queue->device->physical->base_supported_features.timelineSemaphore;

      for (uint32_t i = 0; i < submitCount; i++) {
         const VkSubmitInfo2 *src = &wrapper_submits[i];
         bool has_timeline_value = false;

         waits[i] = calloc(src->waitSemaphoreInfoCount, sizeof(**waits));
         wait_stages[i] =
            calloc(src->waitSemaphoreInfoCount, sizeof(**wait_stages));
         wait_values[i] =
            calloc(src->waitSemaphoreInfoCount, sizeof(**wait_values));
         commands[i] =
            calloc(src->commandBufferInfoCount, sizeof(**commands));
         signals[i] =
            calloc(src->signalSemaphoreInfoCount, sizeof(**signals));
         signal_values[i] =
            calloc(src->signalSemaphoreInfoCount, sizeof(**signal_values));

         if ((!waits[i] || !wait_stages[i] || !wait_values[i]) &&
             src->waitSemaphoreInfoCount) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto legacy_submit_cleanup;
         }
         if (!commands[i] && src->commandBufferInfoCount) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto legacy_submit_cleanup;
         }
         if ((!signals[i] || !signal_values[i]) &&
             src->signalSemaphoreInfoCount) {
            result = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto legacy_submit_cleanup;
         }

         for (uint32_t j = 0; j < src->waitSemaphoreInfoCount; j++) {
            const VkSemaphoreSubmitInfo *sem = &src->pWaitSemaphoreInfos[j];
            waits[i][j] = sem->semaphore;
            wait_values[i][j] = sem->value;
            has_timeline_value |= sem->value != 0;
            wait_stages[i][j] = (VkPipelineStageFlags)sem->stageMask;
            if (!wait_stages[i][j] || (sem->stageMask >> 32))
               wait_stages[i][j] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
         }
         for (uint32_t j = 0; j < src->commandBufferInfoCount; j++)
            commands[i][j] = src->pCommandBufferInfos[j].commandBuffer;
         for (uint32_t j = 0; j < src->signalSemaphoreInfoCount; j++) {
            const VkSemaphoreSubmitInfo *sem = &src->pSignalSemaphoreInfos[j];
            signals[i][j] = sem->semaphore;
            signal_values[i][j] = sem->value;
            has_timeline_value |= sem->value != 0;
         }

         legacy[i] = (VkSubmitInfo) {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = src->pNext,
            .waitSemaphoreCount = src->waitSemaphoreInfoCount,
            .pWaitSemaphores = waits[i],
            .pWaitDstStageMask = wait_stages[i],
            .commandBufferCount = src->commandBufferInfoCount,
            .pCommandBuffers = commands[i],
            .signalSemaphoreCount = src->signalSemaphoreInfoCount,
            .pSignalSemaphores = signals[i],
         };

         if (has_timeline_value) {
            if (!timeline_supported) {
               WRAPPER_LOG(error,
                  "Cannot translate timeline semaphore submit: base driver lacks support");
               result = VK_ERROR_FEATURE_NOT_PRESENT;
               goto legacy_submit_cleanup;
            }
            timeline[i] = (VkTimelineSemaphoreSubmitInfo) {
               .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
               .pNext = legacy[i].pNext,
               .waitSemaphoreValueCount = src->waitSemaphoreInfoCount,
               .pWaitSemaphoreValues = wait_values[i],
               .signalSemaphoreValueCount = src->signalSemaphoreInfoCount,
               .pSignalSemaphoreValues = signal_values[i],
            };
            legacy[i].pNext = &timeline[i];
         }

         if (src->flags & VK_SUBMIT_PROTECTED_BIT) {
            protected[i] = (VkProtectedSubmitInfo) {
               .sType = VK_STRUCTURE_TYPE_PROTECTED_SUBMIT_INFO,
               .pNext = legacy[i].pNext,
               .protectedSubmit = VK_TRUE,
            };
            legacy[i].pNext = &protected[i];
         }
      }

      result = queue->device->dispatch_table.QueueSubmit(
         queue->dispatch_handle, submitCount, legacy, fence);

legacy_submit_cleanup:
      for (uint32_t i = 0; i < submitCount; i++) {
         free(waits ? waits[i] : NULL);
         free(wait_stages ? wait_stages[i] : NULL);
         free(commands ? commands[i] : NULL);
         free(signals ? signals[i] : NULL);
         free(wait_values ? wait_values[i] : NULL);
         free(signal_values ? signal_values[i] : NULL);
      }
      free(legacy);
      free(waits);
      free(wait_stages);
      free(commands);
      free(signals);
      free(wait_values);
      free(signal_values);
      free(timeline);
      free(protected);
   }
   if (serialise)
      simple_mtx_unlock(&queue->device->query_reset_mutex);

   if (result != VK_SUCCESS)
      WRAPPER_LOG(error, "vkQueueSubmit2 failed, res %d", result);

   if (result == VK_ERROR_DEVICE_LOST)
      wrapper_log_device_fault(queue->device);

   for (int i = 0; i < submitCount; i++)
      free((void *)wrapper_submits[i].pCommandBufferInfos);

   return result;
}

static void 
wrapper_fence_destroy(struct wrapper_device *device,
					  struct wrapper_fence *wf,
					  const VkAllocationCallbacks *pAllocator)
{
   if (wf == NULL)
      return;

   simple_mtx_lock(&device->resource_mutex);

   device->dispatch_table.DestroyFence(device->dispatch_handle,
      wf->dispatch_handle, pAllocator); 

   _mesa_hash_table_u64_remove(device->fence_table, (uint64_t)wf->dispatch_handle);
   list_del(&wf->link);
   
   simple_mtx_unlock(&device->resource_mutex);
   
   vk_object_free(&device->vk, &device->vk.alloc, wf);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateFence(VkDevice _device,
					const VkFenceCreateInfo *pCreateInfo,
					const VkAllocationCallbacks *pAllocator,
					VkFence *pFence)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   VkResult res = device->dispatch_table.CreateFence(device->dispatch_handle,
      pCreateInfo, pAllocator, pFence);

   if (res != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to create fence, res %d", res);
      return res;
   }

   simple_mtx_lock(&device->resource_mutex);
   
   struct wrapper_fence *wf = vk_object_zalloc(&device->vk,
      &device->vk.alloc, sizeof(struct wrapper_fence), VK_OBJECT_TYPE_FENCE);
   if (!wf) {
      WRAPPER_LOG(error, "Failed to allocate wrapper_fence");
      simple_mtx_unlock(&device->resource_mutex);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   wf->device = device;
   wf->dispatch_handle = *pFence;


   list_add(&wf->link, &device->fence_list);
   _mesa_hash_table_u64_insert(device->fence_table, (uint64_t)wf->dispatch_handle, wf);

   simple_mtx_unlock(&device->resource_mutex);

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_WaitForFences(VkDevice _device,
					  uint32_t fenceCount,
					  const VkFence *pFences,
					  VkBool32 waitAll,
					  uint64_t timeout)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
#if WRAPPER_CONFIG_FRAME_STATS_LOG
   if (WRAPPER_LOG_LEVEL(info)) {
      const uint64_t t0 = wrapper_now_ns();
      const VkResult result = device->dispatch_table.WaitForFences(
         device->dispatch_handle, fenceCount, pFences, waitAll, timeout);

      wrapper_frame_stat(&device->frame_stats, WRAPPER_FRAME_WAIT, t0, wrapper_now_ns());
      return result;
   }
#endif
   return device->dispatch_table.WaitForFences(
      device->dispatch_handle, fenceCount, pFences, waitAll, timeout);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyFence(VkDevice _device,
					 VkFence fence,
					 const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   struct wrapper_fence *wf = get_wrapper_fence_from_handle(device, fence);
   wrapper_fence_destroy(device, wf, pAllocator);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdExecuteCommands(VkCommandBuffer commandBuffer,
                           uint32_t commandBufferCount,
                           const VkCommandBuffer* pCommandBuffers)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   VkCommandBuffer command_buffers[commandBufferCount];

   for (int i = 0; i < commandBufferCount; i++) {
      command_buffers[i] =
         wrapper_command_buffer_from_handle(pCommandBuffers[i])->dispatch_handle;
   }
   wcb->device->dispatch_table.CmdExecuteCommands(
      wcb->dispatch_handle, commandBufferCount, command_buffers);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateShaderModule(VkDevice _device,
						   const VkShaderModuleCreateInfo *pCreateInfo,
						   const VkAllocationCallbacks *pAllocator,
						   VkShaderModule *pShaderModule)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   static int wrapper_no_remove_clip_distance = -1;
   static int wrapper_no_patch_OpConstComp = -1;

   /* the application's own SPIR-V, before any patch */
   wnir_dump_module(&device->wnir, pCreateInfo->pCode, pCreateInfo->codeSize);

   /* Read once.  Shader modules are created on several threads at once; the
    * atomics keep the first reads from racing on the plain ints (every thread
    * computes the same value). */
   int no_clip = __atomic_load_n(&wrapper_no_remove_clip_distance, __ATOMIC_RELAXED);
   if (no_clip == -1) {
      no_clip = getenv(WRAPPER_ENV_NO_REMOVE_CLIP_DISTANCE) &&
                atoi(getenv(WRAPPER_ENV_NO_REMOVE_CLIP_DISTANCE));
      __atomic_store_n(&wrapper_no_remove_clip_distance, no_clip, __ATOMIC_RELAXED);
   }

   int no_composite = __atomic_load_n(&wrapper_no_patch_OpConstComp, __ATOMIC_RELAXED);
   if (no_composite == -1) {
      no_composite = getenv(WRAPPER_ENV_NO_PATCH_OPCONSTCOMP) &&
                     atoi(getenv(WRAPPER_ENV_NO_PATCH_OPCONSTCOMP));
      __atomic_store_n(&wrapper_no_patch_OpConstComp, no_composite, __ATOMIC_RELAXED);
   }

   VkShaderModuleCreateInfo create_info = *pCreateInfo;
   uint32_t *patched_code = NULL;
   const bool arm_patch =
      device->physical->driver_properties.driverID == VK_DRIVER_ID_ARM_PROPRIETARY &&
      (!no_composite || !no_clip);
   const bool emu_fixup = wrapper_emu_module_fixup_wanted(device);

   /* ARM's compiler needs two SPIR-V workarounds, and the emulated features
    * need the module-level changes of wrapper_emu_fixup_module() (a viewport
    * index the GPU has no capability for, SPV_EXT_shader_viewport_index_layer,
    * ...). They edit a private copy of the module and read nothing the wrapper
    * shares, so they run without any lock.  They used to run under
    * resource_mutex, the lock every vkQueueSubmit (fence lookup),
    * vkCreateBuffer, vkCreateImage and vkAllocateCommandBuffers takes: DXVK
    * and vkd3d-proton compile their shaders on worker threads, every module was
    * copied and scanned twice while that lock was held, and the submit thread
    * waited behind each one of them. */
   if (arm_patch || emu_fixup) {
      uint32_t *code = malloc(create_info.codeSize);
      if (code) {
         size_t code_size = create_info.codeSize;

         memcpy(code, create_info.pCode, code_size);
         if (arm_patch) {
            if (!no_composite) patch_OpConstantComposite_to_OpSpecConstantComposite(code, code_size / sizeof(uint32_t));
            if (!no_clip) remove_ClipDistance(code, &code_size);
         }
         if (emu_fixup)
            wrapper_emu_fixup_module(device, &code, &code_size);   /* may replace `code` */
         create_info.pCode = code;
         create_info.codeSize = code_size;
         patched_code = code;
      }
   }

   if (WRAPPER_LOG_LEVEL(shader))
      dump_shader_code(create_info.pCode, create_info.codeSize);

   VkResult result = device->dispatch_table.CreateShaderModule(
      device->dispatch_handle, &create_info, pAllocator, pShaderModule);

   /* The driver copies the SPIR-V: the patched copy was leaked for every
    * shader module on Mali. */
   free(patched_code);

   /* The multi-draw engine only looks at the application's SPIR-V (does it
    * read DrawIndex?); it keeps nothing. */
   if (result == VK_SUCCESS)
      wrapper_multidraw_note_shader(device, pCreateInfo->pCode,
                                    pCreateInfo->codeSize);

   if (result == VK_SUCCESS && wrapper_emu_wants_shaders(device))
      wrapper_emu_add_shader(device, *pShaderModule,
                             pCreateInfo->pCode, pCreateInfo->codeSize);

   return result;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyShaderModule(VkDevice _device, VkShaderModule shaderModule,
                            const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   wrapper_emu_remove_shader(device, shaderModule);
   device->dispatch_table.DestroyShaderModule(device->dispatch_handle,
                                               shaderModule, pAllocator);
}						   						   

static VkResult
wrapper_command_buffer_create(struct wrapper_device *device,
                              VkCommandPool pool,
                              VkCommandBuffer dispatch_handle,
                              VkCommandBuffer *pCommandBuffers) {
   struct wrapper_command_buffer *wcb;
   wcb = vk_object_zalloc(&device->vk, &device->vk.alloc,
                          sizeof(struct wrapper_command_buffer),
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
   if (!wcb)
      return vk_error(&device->vk, VK_ERROR_OUT_OF_HOST_MEMORY);

   wcb->device = device;
   wcb->pool = pool;
   wcb->dispatch_handle = dispatch_handle;
   list_inithead(&wcb->dynamic_render_objects);
   list_add(&wcb->link, &device->command_buffer_list);

   *pCommandBuffers = wrapper_command_buffer_to_handle(wcb);

   return VK_SUCCESS;
}

static void
wrapper_command_buffer_destroy(struct wrapper_device *device,
                               struct wrapper_command_buffer *wcb) {
   if (wcb == NULL)
      return;

   if (device->emulate_push_descriptor)
      wrapper_push_pool_destroy_all(wcb);
   wrapper_dynamic_render_objects_reset(wcb);

   device->dispatch_table.FreeCommandBuffers(
      device->dispatch_handle, wcb->pool, 1, &wcb->dispatch_handle);

   list_del(&wcb->link);
   vk_object_free(&device->vk, &device->vk.alloc, wcb);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_AllocateCommandBuffers(VkDevice _device,
                               const VkCommandBufferAllocateInfo* pAllocateInfo,
                               VkCommandBuffer* pCommandBuffers)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   VkResult result;
   uint32_t i;
   
   result = device->dispatch_table.AllocateCommandBuffers(
      device->dispatch_handle, pAllocateInfo, pCommandBuffers);
   WRAPPER_LOG(info, "AllocateCommandBuffers driver result %d count=%u",
               result, pAllocateInfo->commandBufferCount);
   if (result != VK_SUCCESS)
      return result;

   simple_mtx_lock(&device->resource_mutex);

   for (i = 0; i < pAllocateInfo->commandBufferCount; i++) {
      result = wrapper_command_buffer_create(
         device, pAllocateInfo->commandPool, pCommandBuffers[i],
         pCommandBuffers + i);
      if (result != VK_SUCCESS)
         break;
   }

   if (result != VK_SUCCESS) {
      for (int q = 0; q < i; q++) {
         VK_FROM_HANDLE(wrapper_command_buffer, wcb, pCommandBuffers[q]);
         wrapper_command_buffer_destroy(device, wcb);
      }

      device->dispatch_table.FreeCommandBuffers(
         device->dispatch_handle, pAllocateInfo->commandPool,
         pAllocateInfo->commandBufferCount - i, pCommandBuffers + i);
      
      for (i = 0; i < pAllocateInfo->commandBufferCount; i++) {
         pCommandBuffers[i] = VK_NULL_HANDLE;
      }
   }

   simple_mtx_unlock(&device->resource_mutex);

   return result;
}

/* Append a line to the per-game diag file and mirror to logcat, when
 * WRAPPER_DIAG is set. Used for the copy-level texture log below. */
static int
wrapper_diag_on(void)
{
   static int on = -1;
   if (on == -1)
      on = getenv(WRAPPER_ENV_DIAG) ? atoi(getenv(WRAPPER_ENV_DIAG)) : 0;
   return on;
}

static void
wrapper_diag_append(const char *fmt, ...)
{
   if (!wrapper_diag_on())
      return;
   const char *aid = getenv(WRAPPER_ENV_DIAG_APPID);
   char tp[256];
   snprintf(tp, sizeof(tp),
      "/data/data/app.gamenative/files/imagefs/usr/tmp/wrapper_diag_%s.txt",
      (aid && aid[0]) ? aid : "unknown");
   FILE *f = fopen(tp, "a");
   va_list ap;
   va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
   if (f) { va_start(ap, fmt); vfprintf(f, fmt, ap); va_end(ap); fclose(f); }
}

/* Log every buffer->image copy that targets a tracked image (any format,
 * emulated or not) so nothing that could corrupt is invisible. */
VKAPI_ATTR void VKAPI_CALL
wrapper_CmdCopyBufferToImage(VkCommandBuffer commandBuffer,
							 VkBuffer srcBuffer,
							 VkImage dstImage,
							 VkImageLayout dstLayout,
							 uint32_t regionCount,
							 const VkBufferImageCopy *pRegions)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdCopyBufferToImage(
      wcb->dispatch_handle, srcBuffer, dstImage, dstLayout, regionCount, pRegions);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdCopyBufferToImage2(VkCommandBuffer commandBuffer,
                             const VkCopyBufferToImageInfo2 *pInfo)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdCopyBufferToImage2(wcb->dispatch_handle, pInfo);
}

VKAPI_ATTR void VKAPI_CALL 
wrapper_CmdBlitImage(
    VkCommandBuffer commandBuffer,
    VkImage srcImage, VkImageLayout srcImageLayout,
    VkImage dstImage, VkImageLayout dstImageLayout,
    uint32_t regionCount, const VkImageBlit* pRegions,
    VkFilter filter)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdBlitImage(wcb->dispatch_handle, srcImage,
      srcImageLayout, dstImage, dstImageLayout, regionCount, pRegions, filter);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdBlitImage2(
    VkCommandBuffer commandBuffer,
    const VkBlitImageInfo2 *pBlitImageInfo)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   if (wcb->device->dispatch_table.CmdBlitImage2)
      wcb->device->dispatch_table.CmdBlitImage2(wcb->dispatch_handle, pBlitImageInfo);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdPipelineBarrier(VkCommandBuffer commandBuffer,
                           VkPipelineStageFlags srcStageMask,
                           VkPipelineStageFlags dstStageMask,
                           VkDependencyFlags dependencyFlags,
                           uint32_t memoryBarrierCount,
                           const VkMemoryBarrier *pMemoryBarriers,
                           uint32_t bufferMemoryBarrierCount,
                           const VkBufferMemoryBarrier *pBufferMemoryBarriers,
                           uint32_t imageMemoryBarrierCount,
                           const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdPipelineBarrier(wcb->dispatch_handle,
      srcStageMask, dstStageMask, dependencyFlags, memoryBarrierCount, pMemoryBarriers,
      bufferMemoryBarrierCount, pBufferMemoryBarriers, imageMemoryBarrierCount,
      pImageMemoryBarriers);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdWaitEvents(VkCommandBuffer commandBuffer, uint32_t eventCount,
                      const VkEvent *pEvents, VkPipelineStageFlags srcStageMask,
                      VkPipelineStageFlags dstStageMask,
                      uint32_t memoryBarrierCount,
                      const VkMemoryBarrier *pMemoryBarriers,
                      uint32_t bufferMemoryBarrierCount,
                      const VkBufferMemoryBarrier *pBufferMemoryBarriers,
                      uint32_t imageMemoryBarrierCount,
                      const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdWaitEvents(wcb->dispatch_handle, eventCount,
      pEvents, srcStageMask, dstStageMask, memoryBarrierCount, pMemoryBarriers,
      bufferMemoryBarrierCount, pBufferMemoryBarriers, imageMemoryBarrierCount,
      pImageMemoryBarriers);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdWaitEvents2(VkCommandBuffer commandBuffer, uint32_t eventCount,
                       const VkEvent *pEvents,
                       const VkDependencyInfo *pDependencyInfos)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdWaitEvents2(wcb->dispatch_handle, eventCount,
      pEvents, pDependencyInfos);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdCopyImage(VkCommandBuffer commandBuffer,
                     VkImage srcImage, VkImageLayout srcImageLayout,
                     VkImage dstImage, VkImageLayout dstImageLayout,
                     uint32_t regionCount, const VkImageCopy *pRegions)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdCopyImage(wcb->dispatch_handle, srcImage,
      srcImageLayout, dstImage, dstImageLayout, regionCount, pRegions);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdCopyImage2(VkCommandBuffer commandBuffer,
                      const VkCopyImageInfo2 *pCopyImageInfo)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdCopyImage2(wcb->dispatch_handle, pCopyImageInfo);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdClearColorImage(VkCommandBuffer commandBuffer, VkImage image,
                           VkImageLayout imageLayout,
                           const VkClearColorValue *pColor,
                           uint32_t rangeCount,
                           const VkImageSubresourceRange *pRanges)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdClearColorImage(wcb->dispatch_handle, image,
      imageLayout, pColor, rangeCount, pRanges);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdCopyImageToBuffer(VkCommandBuffer commandBuffer, VkImage srcImage,
                             VkImageLayout srcImageLayout, VkBuffer dstBuffer,
                             uint32_t regionCount,
                             const VkBufferImageCopy *pRegions)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdCopyImageToBuffer(wcb->dispatch_handle,
      srcImage, srcImageLayout, dstBuffer, regionCount, pRegions);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdCopyImageToBuffer2(VkCommandBuffer commandBuffer,
                              const VkCopyImageToBufferInfo2 *pInfo)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->device->dispatch_table.CmdCopyImageToBuffer2(wcb->dispatch_handle, pInfo);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetImageSubresourceLayout(VkDevice _device, VkImage image,
                                  const VkImageSubresource *pSubresource,
                                  VkSubresourceLayout *pLayout)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);
   device->dispatch_table.GetImageSubresourceLayout(device->dispatch_handle,
      image, pSubresource, pLayout);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_FreeCommandBuffers(VkDevice _device,
                           VkCommandPool commandPool,
                           uint32_t commandBufferCount,
                           const VkCommandBuffer* pCommandBuffers)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   simple_mtx_lock(&device->resource_mutex);

   for (int i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(wrapper_command_buffer, wcb, pCommandBuffers[i]);
      wrapper_command_buffer_destroy(device, wcb);
   }

   simple_mtx_unlock(&device->resource_mutex);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyCommandPool(VkDevice _device, VkCommandPool commandPool,
                           const VkAllocationCallbacks* pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   simple_mtx_lock(&device->resource_mutex);

   list_for_each_entry_safe(struct wrapper_command_buffer, wcb,
                            &device->command_buffer_list, link) {
      if (wcb->pool == commandPool) {
         wrapper_command_buffer_destroy(device, wcb);
      }
   }

   simple_mtx_unlock(&device->resource_mutex);

   device->dispatch_table.DestroyCommandPool(device->dispatch_handle,
                                             commandPool, pAllocator);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyDevice(VkDevice _device, const VkAllocationCallbacks* pAllocator)
{
   VK_FROM_HANDLE(wrapper_device, device, _device);

   wrapper_query_reset_finish(device);

   simple_mtx_lock(&device->resource_mutex);

   list_for_each_entry_safe(struct wrapper_command_buffer, wcb,
                            &device->command_buffer_list, link) {
      wrapper_command_buffer_destroy(device, wcb);
   }
   wrapper_device_memory_destroy_all(device);
   
   simple_mtx_unlock(&device->resource_mutex);
   
   list_for_each_entry_safe(struct wrapper_buffer, wb,
                            &device->buffer_list, link) {
      wrapper_buffer_destroy(device, wb, pAllocator);
   }
   list_for_each_entry_safe(struct wrapper_image, wi,
                            &device->image_list, link) {
      wrapper_image_destroy(device, wi, pAllocator);
   }
   list_for_each_entry_safe(struct wrapper_fence, wf,
                            &device->fence_list, link) {
      wrapper_fence_destroy(device, wf, pAllocator);
   }

   hash_table_u64_foreach(device->dynamic_pipeline_table, entry) {
      struct wrapper_dynamic_pipeline *pipeline = entry.data;
      if (pipeline->render_pass)
         device->dispatch_table.DestroyRenderPass(device->dispatch_handle,
                                                   pipeline->render_pass, NULL);
      free(pipeline);
   }
   hash_table_u64_foreach(device->image_view_table, entry)
      free(entry.data);
   hash_table_u64_foreach(device->imageless_fb_table, entry)
      free(entry.data);
   _mesa_hash_table_u64_destroy(device->dynamic_pipeline_table);
   _mesa_hash_table_u64_destroy(device->image_view_table);
   _mesa_hash_table_u64_destroy(device->imageless_fb_table);

   list_for_each_entry_safe(struct vk_queue, queue, &device->vk.queues, link) {
      vk_queue_finish(queue);
      vk_free2(&device->vk.alloc, pAllocator, queue);
   }
   /* Every tracked buffer, image and fence is gone now, so the lookup tables
    * (which were never freed) can go too. */
   _mesa_hash_table_u64_destroy(device->buffer_table);
   _mesa_hash_table_u64_destroy(device->image_table);
   _mesa_hash_table_u64_destroy(device->fence_table);
   device->buffer_table = NULL;
   device->image_table = NULL;
   device->fence_table = NULL;

   if (device->dispatch_handle != VK_NULL_HANDLE) {
      /* Objects the wrapper made for itself must be released while the driver
       * device is still alive (VUID-vkDestroyDevice-device-05137). */
      wrapper_destroy_null_resources(device);
      wrapper_emu_destroy_xfb_buffers(device);

      /* Optional BCn -> ASTC compute transcoder state (members declared in
       * wrapper_private.h).  Nothing in this source tree creates it, but a build
       * that does must not leak it: the validation layer reported a VkPipeline,
       * a VkPipelineLayout and a VkDescriptorSetLayout still alive at
       * vkDestroyDevice. */
      if (device->bcn_pipeline != VK_NULL_HANDLE)
         device->dispatch_table.DestroyPipeline(device->dispatch_handle,
                                                device->bcn_pipeline, NULL);
      if (device->bcn_pipe_layout != VK_NULL_HANDLE)
         device->dispatch_table.DestroyPipelineLayout(device->dispatch_handle,
                                                      device->bcn_pipe_layout, NULL);
      if (device->bcn_set_layout != VK_NULL_HANDLE)
         device->dispatch_table.DestroyDescriptorSetLayout(device->dispatch_handle,
                                                           device->bcn_set_layout, NULL);
      if (device->bcn_shader != VK_NULL_HANDLE)
         device->dispatch_table.DestroyShaderModule(device->dispatch_handle,
                                                    device->bcn_shader, NULL);
      device->bcn_pipeline = VK_NULL_HANDLE;
      device->bcn_pipe_layout = VK_NULL_HANDLE;
      device->bcn_set_layout = VK_NULL_HANDLE;
      device->bcn_shader = VK_NULL_HANDLE;

      device->dispatch_table.DestroyDevice(device->dispatch_handle, pAllocator);
   }
   if (device->null_template_table) {
      hash_table_u64_foreach(device->null_template_table, e)
         free(e.data);
      _mesa_hash_table_u64_destroy(device->null_template_table);
      device->null_template_table = NULL;
      simple_mtx_destroy(&device->null_template_mutex);
   }
   if (device->emulate_push_descriptor) {
      hash_table_u64_foreach(device->push_dsl_table, e)
         free(e.data);
      hash_table_u64_foreach(device->push_pl_table, e) {
         struct wrapper_push_pl *r = e.data;
         free(r->set_layouts);
         free(r);
      }
      hash_table_u64_foreach(device->push_template_table, e)
         free(e.data);
      _mesa_hash_table_u64_destroy(device->push_dsl_table);
      _mesa_hash_table_u64_destroy(device->push_pl_table);
      _mesa_hash_table_u64_destroy(device->push_template_table);
      simple_mtx_destroy(&device->push_mutex);
   }
   wnir_finish(&device->wnir);
   if (device->emu_initialized) {
      wrapper_emu_finish_device(device);
      device->emu_initialized = false;
   }
   simple_mtx_destroy(&device->resource_mutex);
   simple_mtx_destroy(&device->query_reset_mutex);
   vk_device_finish(&device->vk);
   vk_free2(&device->vk.alloc, pAllocator, device);
}

static uint64_t
unwrap_device_object(VkObjectType objectType,
                     uint64_t objectHandle)
{
   switch(objectType) {
   case VK_OBJECT_TYPE_DEVICE:
      return (uint64_t)(uintptr_t)wrapper_device_from_handle((VkDevice)(uintptr_t)objectHandle)->dispatch_handle;
   case VK_OBJECT_TYPE_QUEUE:
      return (uint64_t)(uintptr_t)wrapper_queue_from_handle((VkQueue)(uintptr_t)objectHandle)->dispatch_handle;
   case VK_OBJECT_TYPE_COMMAND_BUFFER:
      return (uint64_t)(uintptr_t)wrapper_command_buffer_from_handle((VkCommandBuffer)(uintptr_t)objectHandle)->dispatch_handle;
   default:
      return objectHandle;
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_SetPrivateData(VkDevice _device, VkObjectType objectType,
                       uint64_t objectHandle,
                       VkPrivateDataSlot privateDataSlot,
                       uint64_t data) {
   VK_FROM_HANDLE(wrapper_device, device, _device);

   uint64_t object_handle = unwrap_device_object(objectType, objectHandle);
   return device->dispatch_table.SetPrivateData(device->dispatch_handle,
      objectType, object_handle, privateDataSlot, data);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPrivateData(VkDevice _device, VkObjectType objectType,
                       uint64_t objectHandle,
                       VkPrivateDataSlot privateDataSlot,
                       uint64_t* pData) {
   VK_FROM_HANDLE(wrapper_device, device, _device);

   uint64_t object_handle = unwrap_device_object(objectType, objectHandle);
   return device->dispatch_table.GetPrivateData(device->dispatch_handle,
      objectType, object_handle, privateDataSlot, pData);
}
