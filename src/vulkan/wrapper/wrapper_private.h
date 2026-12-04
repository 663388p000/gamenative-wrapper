#ifndef __WRAPPER_PRIVATE_H
#define __WRAPPER_PRIVATE_H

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

/*
 * Private WSI-to-wrapper hint used when Android's AHardwareBuffer path
 * emulates BGRA8. Keep this declaration in the shared wrapper header because
 * wsi_common_android.c is compiled as part of libvulkan_wsi.
 */
#ifndef VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EMULATED_B8G8R8A8_CREATE_INFO_EXT
#define VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EMULATED_B8G8R8A8_CREATE_INFO_EXT ((VkStructureType)1000701234)
typedef struct VkEmulatedB8G8R8A8CreateInfoExt {
   VkStructureType sType;
   const void *pNext;
} VkEmulatedB8G8R8A8CreateInfoExt;
#endif


/* Limit advertised for emulated VK_KHR_push_descriptor. 32 is the common
 * hardware value and comfortably covers what vkd3d/DXVK push. */
#define WRAPPER_MAX_PUSH_DESCRIPTORS 32

extern const struct vk_instance_extension_table wrapper_instance_extensions;
extern const struct vk_device_extension_table wrapper_wsi_extensions;
extern const struct vk_device_extension_table wrapper_filter_extensions;
extern const struct vk_device_extension_table wrapper_device_extensions;

struct wrapper_instance {
   struct vk_instance vk;

   VkInstance dispatch_handle;
   struct vk_instance_dispatch_table dispatch_table;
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
 *   multi_viewport       not emulated; native driver support is required
 *   multi_draw_indirect  not emulated; native driver support is required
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

struct wrapper_emu {
   bool clip_distance;
   bool cull_distance;
   bool fill_mode;
   bool depth_clamp;
   bool multi_viewport;
   bool multi_draw_indirect;
   bool viewport_index_layer;
};

struct wrapper_physical_device {
   struct vk_physical_device vk;

   bool is_vkd3d;
   int dma_heap_fd;
   char *resource_type;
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

   /* Core-version and imageless-framebuffer compatibility paths. */
   bool emulate_vulkan13;
   bool emulate_imageless_framebuffer;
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

struct wrapper_device {
   struct vk_device vk;

   VkDevice dispatch_handle;
   simple_mtx_t resource_mutex;
   struct list_head command_buffer_list;
   struct list_head device_memory_list;
   struct list_head image_list;
   struct list_head buffer_list;
   struct list_head fence_list;
   struct hash_table_u64 *memory_table;   /* VkDeviceMemory -> wrapper_device_memory (AHB imports only) */
   uint32_t ahb_memory_count;             /* entries in memory_table (atomic) */
   struct wrapper_physical_device *physical;
   struct vk_device_dispatch_table dispatch_table;

   /* Tracked Vulkan objects used by the wrapper's compatibility layers. */
   struct hash_table_u64 *buffer_table;
   struct hash_table_u64 *image_table;
   struct hash_table_u64 *fence_table;
   struct hash_table_u64 *image_view_table;
   struct hash_table_u64 *imageless_fb_table;
   struct hash_table_u64 *dynamic_pipeline_table;

   /* vkResetQueryPool emulation queue and synchronization objects. */
   VkQueue query_reset_queue;
   VkCommandPool query_reset_pool;
   VkCommandBuffer query_reset_cmd;
   VkFence query_reset_fence;
   uint32_t query_reset_queue_family;
   uint32_t query_reset_queue_index;
   bool query_reset_shared_queue;
   simple_mtx_t query_reset_mutex;

   bool device_fault_enabled;
   bool emulate_imageless_framebuffer;
   bool emulate_null_descriptor;
   bool emulate_push_descriptor;
   uint32_t max_push_descriptors;
   VkBuffer null_buffer;
   VkDeviceMemory null_buffer_memory;
   VkImage null_image;
   VkDeviceMemory null_image_memory;
   VkImageView null_image_view;
   VkSampler null_sampler;
   simple_mtx_t push_mutex;
   struct hash_table_u64 *push_dsl_table;
   struct hash_table_u64 *push_pl_table;
   struct hash_table_u64 *push_template_table;

   /* feature emulation (wrapper_emu.c) */
   struct wrapper_emu emu;
   bool emu_initialized;                  /* wrapper_emu_init_device completed */
   bool emu_depth_clip;                    /* VK_EXT_depth_clip_enable is enabled on the driver device */
   bool emu_gs;                            /* geometryShader is enabled on the driver device (cull / wireframe) */
   bool emu_gs_point_size;                 /* ... and a geometry shader may write PointSize */
   simple_mtx_t shader_mutex;              /* guards shader_table / shader_list */
   struct hash_table_u64 *shader_table;    /* VkShaderModule -> wrapper_emu_shader (only if emu needs SPIR-V) */
   struct list_head shader_list;           /* the same entries, for teardown */

   /* persistent pipeline cache shared by every pipeline the app creates without one */
   struct wrapper_pcache *pcache;
};

VK_DEFINE_HANDLE_CASTS(wrapper_device, vk.base, VkDevice,
                       VK_OBJECT_TYPE_DEVICE)

/* Wrapper-side records for Vulkan handles whose metadata is needed by
 * memory binding, image-view lowering, and fence/queue compatibility paths. */
struct wrapper_buffer {
   struct wrapper_device *device;
   struct list_head link;
   VkBuffer dispatch_handle;
   VkDeviceSize size;
   VkDeviceMemory memory;
   VkDeviceSize offset;
   VkExternalMemoryHandleTypeFlags handle_types;
};

struct wrapper_image {
   struct wrapper_device *device;
   struct list_head link;
   VkImage dispatch_handle;
   VkImageCreateInfo info;
   VkExternalMemoryHandleTypeFlags handle_types;
   bool is_emulated_bgra8;
   bool is_wsi_image;
};

struct wrapper_fence {
   struct wrapper_device *device;
   struct list_head link;
   VkFence dispatch_handle;
};

struct wrapper_image_view {
   VkImageView handle;
   VkImage image;
   VkFormat format;
   VkSampleCountFlagBits samples;
};

struct wrapper_imageless_framebuffer {
   uint32_t attachment_count;
   uint32_t width;
   uint32_t height;
   uint32_t layers;
};

struct wrapper_dynamic_render_object {
   struct list_head link;
   VkFramebuffer framebuffer;
   VkRenderPass render_pass;
};

struct wrapper_dynamic_pipeline {
   VkPipeline pipeline;
   VkRenderPass render_pass;
};

struct wrapper_push_dsl {
   bool is_push;
   uint32_t size_count;
   VkDescriptorPoolSize sizes[16];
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

struct wrapper_push_pool {
   struct wrapper_push_pool *next;
   VkDescriptorPool pool;
   VkDescriptorSetLayout layout;
   uint32_t remaining;
};

struct wrapper_command_buffer {
   struct vk_command_buffer vk;

   struct wrapper_device *device;
   struct list_head link;
   VkCommandPool pool;
   VkCommandBuffer dispatch_handle;
   struct list_head dynamic_render_objects;
   struct wrapper_push_pool *push_pools;
   struct wrapper_fence *fence;
   bool dynamic_rendering_active;
};

VK_DEFINE_HANDLE_CASTS(wrapper_command_buffer, vk.base, VkCommandBuffer,
                       VK_OBJECT_TYPE_COMMAND_BUFFER)

/* Only allocations that import an AHardwareBuffer are tracked: the wrapper
 * keeps its own reference on the buffer until vkFreeMemory(). Everything else
 * is plain driver memory and has no wrapper-side record. */
struct wrapper_device_memory {
   struct AHardwareBuffer *ahardware_buffer;
   struct wrapper_device *device;
   struct list_head link;
   int fd;
   void *map_address;
   size_t map_size;
   size_t alloc_size;
   VkDeviceMemory dispatch_handle;
   const VkAllocationCallbacks *alloc;
};


/* Resource handle lookups shared by wrapper_device.c and wrapper_device_memory.c. */
struct wrapper_buffer *
get_wrapper_buffer_from_handle(struct wrapper_device *device, VkBuffer buffer);
struct wrapper_buffer *
get_wrapper_buffer_from_handle_locked(struct wrapper_device *device, VkBuffer buffer);
struct wrapper_image *
get_wrapper_image_from_handle(struct wrapper_device *device, VkImage image);
struct wrapper_image *
get_wrapper_image_from_handle_locked(struct wrapper_device *device, VkImage image);

/* Initialized by the wrapper crash-diagnostics implementation. */
void
wrapper_crash_log_init(void);

VkResult enumerate_physical_device(struct vk_instance *_instance);
void destroy_physical_device(struct vk_physical_device *pdevice);

void
wrapper_setup_device_features(struct wrapper_physical_device *physical_device);

/* Drops the wrapper's AHardwareBuffer references of every still-tracked
 * allocation (device teardown). */
void
wrapper_device_memory_destroy_all(struct wrapper_device *device);

/* Destroy one tracked AHardwareBuffer allocation record. */
void
wrapper_device_memory_destroy(struct wrapper_device_memory *mem);

uint32_t
wrapper_select_device_memory_type(struct wrapper_device *device,
                                  VkMemoryPropertyFlags flags);

VkResult
wrapper_device_memory_create(struct wrapper_device *device,
                             const VkAllocationCallbacks *alloc,
                             struct wrapper_device_memory **out_mem);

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

/* SPIR-V changes every module bound for the driver needs (drops what the GPU
 * can not compile, translates SPV_EXT_shader_viewport_index_layer, ...).
 * *words is a malloc'ed writable module that may be shrunk or replaced. */
void wrapper_emu_fixup_module(const struct wrapper_device *device,
                              uint32_t **words, size_t *bytes);

/* Applies the driver-specific SPIR-V workarounds (shared with
 * wrapper_CreateShaderModule). */
void wrapper_shader_driver_patch(const struct wrapper_device *device,
                                 uint32_t *code, size_t *size_bytes);

#endif /* WRAPPER_PRIVATE_H */
