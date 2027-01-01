/*
 * Feature emulation.
 *
 * The Mali driver is asked first. A feature it reports is passed through
 * untouched; a feature it lacks is implemented here, for real, and only then
 * reported to the application. Nothing is ever claimed that nothing backs.
 *
 *   feature              what the GPU does not have, and what stands in for it
 *   -------------------  ---------------------------------------------------
 *   shaderClipDistance   vertex shader: gl_ClipDistance[] -> plain float[N]
 *                        varying; fragment shader: discard when any element is
 *                        negative (a fragment is inside the clipped polygon
 *                        exactly when every plane distance is >= 0).
 *   shaderCullDistance   vertex shader: gl_CullDistance[] -> float[N] varying;
 *                        a geometry shader built from the vertex shader's own
 *                        interface drops the primitive when, for one plane,
 *                        every vertex is negative (that is the definition).
 *   fillModeNonSolid     polygonMode LINE / POINT: the same geometry shader
 *                        turns each triangle into its three edges (a closed
 *                        line strip) or its three corners.
 *   multiDrawIndirect    vkCmdDrawIndirect / vkCmdDrawIndexedIndirect with
 *                        drawCount > 1: the multi-draw engine
 *                        (wrapper_multidraw.c) sends one native draw per
 *                        entry, in order, after removing the entries the GPU
 *                        could not read safely. DrawIndex/gl_DrawID reads 0
 *                        there (wrapper_config.h says who is offered it).
 *                        Only when the driver does not have it: a driver has
 *                        it when it reports the feature AND a
 *                        maxDrawIndirectCount of at least
 *                        WRAPPER_CONFIG_NATIVE_MIN_DRAW_INDIRECT_COUNT (3).
 *   VK_EXT_multi_draw    vkCmdDrawMultiEXT / vkCmdDrawMultiIndexedEXT on the
 *                        same multi-draw engine and the same switches
 *                        (wrapper_multidraw.c): one native draw per entry, in
 *                        order. Only when the driver does not have it: the
 *                        extension, its multiDraw feature AND a
 *                        maxMultiDrawCount of at least
 *                        WRAPPER_CONFIG_NATIVE_MIN_MULTI_DRAW_COUNT (3).
 *                        DrawIndex reads 0 there.
 *   multiViewport        a driver has it when it reports the feature AND a
 *                        maxViewports of at least
 *                        WRAPPER_CONFIG_NATIVE_MIN_VIEWPORTS (3); otherwise
 *                        the application is
 *                        offered it with maxViewports raised, and the draws
 *                        use viewport 0 / scissor 0 (viewport and scissor
 *                        counts are cut to 1 in pipelines and in the
 *                        vkCmdSetViewport / Scissor calls). A shader that
 *                        writes ViewportIndex > 0 still lands in viewport 0.
 *                        VK_KHR_multiview (view masks) is a different thing
 *                        and is never touched: the driver's own.
 *   textureCompressionBC the wrapper's answer, not the driver's
 *                        (WRAPPER_CONFIG_TEXTURE_COMPRESSION_BC_REPORT): the
 *                        feature is reported and kept as the application asked
 *                        for it; there is no BC decoder behind it, so the BC
 *                        formats stay as the driver reports them.
 *   depthClamp           only when the driver lacks it: depthClampEnable
 *                        becomes depthClipEnable = false (VK_EXT_depth_clip_enable).
 *   VK_EXT_shader_viewport_index_layer
 *                        the Vulkan 1.2 core form (shaderOutputViewportIndex /
 *                        shaderOutputLayer) of the same thing; the extension
 *                        name is advertised and the SPIR-V capability is
 *                        translated.
 *
 * depthBiasClamp is native on the GPU this wrapper targets; where a driver
 * lacks it, it stays off (it can not be reproduced outside the rasterizer).
 *
 * Everything per pipeline happens in vkCreateGraphicsPipelines(). A pipeline
 * is only rewritten when it needs it, and if a rewrite can not be done
 * completely the pipeline is created exactly as the application described it
 * (apart from state the driver would refuse).
 */

#include "wrapper_private.h"
#include "wrapper_config.h"
#include "wrapper_log.h"
#include "wrapper_multidraw.h"
#include "wrapper_entrypoints.h"
#include "wrapper_spirv_emu.h"
#include "spirv_patcher.hpp"
#include "vk_alloc.h"
#include "vk_util.h"
#include "util/hash_table.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/simple_mtx.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if WRAPPER_CONFIG_MULTIVIEWPORT_ADVERTISED_MAX < 16
#error "WRAPPER_CONFIG_MULTIVIEWPORT_ADVERTISED_MAX must be at least 16 (the Vulkan minimum when multiViewport is supported)"
#endif

#if WRAPPER_CONFIG_NATIVE_MIN_DRAW_INDIRECT_COUNT < 1 || \
    WRAPPER_CONFIG_NATIVE_MIN_MULTI_DRAW_COUNT < 1 || \
    WRAPPER_CONFIG_NATIVE_MIN_VIEWPORTS < 1
#error "WRAPPER_CONFIG_NATIVE_MIN_* must be at least 1 (1 = the feature bit alone decides)"
#endif

/* ------------------------------------------------------------------ plan */

static const char *
state_str(bool native, bool emulated)
{
   return native ? "native" : (emulated ? "emulated" : "off");
}

/* What the driver really offers, judged by its numbers and not by the feature
 * bit alone. A feature that comes with "one or two draws per call" or "one or
 * two viewports" buys the application nothing, so it does not count as native
 * (the minimums are WRAPPER_CONFIG_NATIVE_MIN_*, 3 each). */
struct emu_native {
   bool multi_draw_indirect;   /* feature && maxDrawIndirectCount >= MIN_DRAW_INDIRECT_COUNT */
   bool multi_draw;            /* extension && feature && maxMultiDrawCount >= MIN_MULTI_DRAW_COUNT */
   bool multi_viewport;        /* feature && maxViewports >= MIN_VIEWPORTS             */
};

static const char *
bc_state_str(const struct vk_features *base, const struct vk_features *sup)
{
   return base->textureCompressionBC ? "native" :
          sup->textureCompressionBC ? "reported by the wrapper, no decoder" : "off";
}

/* Which features the application will see, and how each one is backed. One
 * line, once per physical device; every number is the driver's and, after the
 * arrow, the one the application is shown. */
static void
log_feature_plan(const struct wrapper_physical_device *pdevice, const struct emu_native *nat)
{
   const struct vk_features *base = &pdevice->base_supported_features;
   const struct vk_device_extension_table *ext = &pdevice->base_supported_extensions;
   const struct vk_features *sup = &pdevice->vk.supported_features;
   const struct vk_device_extension_table *sup_ext = &pdevice->vk.supported_extensions;
   const struct wrapper_emu *emu = &pdevice->emu;
   const VkPhysicalDeviceLimits *drv = &pdevice->properties2.properties.limits;
   VkPhysicalDeviceLimits seen = *drv;

   wrapper_emu_patch_limits(pdevice, &seen);

   WRAPPER_LOG(info,
      "Features: clip=%d(%s) cull=%d(%s) depthClamp=%d(%s) depthBiasClamp=%d(%s) "
      "fillModeNonSolid=%d(%s) viewportIndexExt=%d(%s) | "
      "multiViewport=%d(%s, maxViewports %u -> %u) "
      "multiDrawIndirect=%d(%s, maxDrawIndirectCount %u -> %u) "
      "multiDraw=%d(%s, maxMultiDrawCount %u -> %u) "
      "textureCompressionBC=%d(%s) robustBufferAccess2=%d(%s) robustImageAccess2=%d(%s) | "
      "geometry=%d tessellation=%d "
      "shaderInt64=%d shaderFloat64=%d drawIndirectFirstInstance=%d imageGatherExtended=%d",
      sup->shaderClipDistance, state_str(base->shaderClipDistance, emu->clip_distance),
      sup->shaderCullDistance, state_str(base->shaderCullDistance, emu->cull_distance),
      sup->depthClamp, state_str(base->depthClamp, emu->depth_clamp),
      sup->depthBiasClamp, state_str(base->depthBiasClamp, false),
      sup->fillModeNonSolid, state_str(base->fillModeNonSolid, emu->fill_mode),
      sup_ext->EXT_shader_viewport_index_layer,
      state_str(ext->EXT_shader_viewport_index_layer, emu->viewport_index_layer),
      sup->multiViewport, state_str(nat->multi_viewport, emu->multi_viewport),
      drv->maxViewports, seen.maxViewports,
      sup->multiDrawIndirect, state_str(nat->multi_draw_indirect, emu->multi_draw_indirect),
      drv->maxDrawIndirectCount, seen.maxDrawIndirectCount,
      sup->multiDraw, state_str(nat->multi_draw, emu->multi_draw_ext),
      pdevice->native_max_multi_draw_count,
      emu->multi_draw_ext ? WRAPPER_CONFIG_MULTIDRAW_ADVERTISED_MAX_COUNT
                          : pdevice->native_max_multi_draw_count,
      sup->textureCompressionBC, bc_state_str(base, sup),
      sup->robustBufferAccess2, state_str(base->robustBufferAccess2, emu->robust_buffer_access2),
      sup->robustImageAccess2,
      base->robustImageAccess2 ? "native" :
         emu->robust_image_access2 ? "claimed on robustImageAccess, not rebuilt" : "off",
      sup->geometryShader, sup->tessellationShader,
      sup->shaderInt64, sup->shaderFloat64,
      sup->drawIndirectFirstInstance, sup->shaderImageGatherExtended);

   /* A feature bit the driver reports that is not worth anything: say so, this
    * is the line that explains "the driver has it, why is the engine on". */
   if (base->multiDrawIndirect && !nat->multi_draw_indirect)
      WRAPPER_LOG(info, "multiDrawIndirect: the driver reports the feature but "
                        "maxDrawIndirectCount is %u, below the %u needed to count as "
                        "native: not used as native",
                  drv->maxDrawIndirectCount, WRAPPER_CONFIG_NATIVE_MIN_DRAW_INDIRECT_COUNT);
   if (ext->EXT_multi_draw && !nat->multi_draw)
      WRAPPER_LOG(info, "VK_EXT_multi_draw: the driver has the extension but "
                        "multiDraw=%d maxMultiDrawCount=%u (%u needed to count as native): "
                        "not used as native",
                  base->multiDraw, pdevice->native_max_multi_draw_count,
                  WRAPPER_CONFIG_NATIVE_MIN_MULTI_DRAW_COUNT);
   if (base->multiViewport && !nat->multi_viewport)
      WRAPPER_LOG(info, "multiViewport: the driver reports the feature but "
                        "maxViewports is %u, below the %u needed to count as native: "
                        "not used as native",
                  drv->maxViewports, WRAPPER_CONFIG_NATIVE_MIN_VIEWPORTS);
   if (!base->robustBufferAccess2 && !emu->robust_buffer_access2 && !base->robustBufferAccess)
      WRAPPER_LOG(info, "robustBufferAccess2: not emulated, the driver lacks robustBufferAccess "
                        "that it has to be built on");
   if (emu->robust_buffer_access2)
      WRAPPER_LOG(info, "robustBufferAccess2: emulated on the driver's robustBufferAccess: reads "
                        "past the end of a buffer are the driver's, stores and atomics past the end "
                        "of a storage buffer's runtime array are dropped by a shader guard");
   if (sup->textureCompressionBC && !base->textureCompressionBC)
      WRAPPER_LOG(info, "textureCompressionBC: reported true by the wrapper (the driver says "
                        "false). There is no BC decoder in this build: the BC formats stay "
                        "unsupported, as the driver reports them");
}

/* Is the emulated multiViewport offered to this application? Policy only:
 * WRAPPER_CONFIG_MULTIVIEWPORT_EMULATION / _D3D_ONLY. */
static bool
multi_viewport_wanted(const struct wrapper_physical_device *pdevice)
{
#if !WRAPPER_CONFIG_MULTIVIEWPORT_EMULATION
   (void)pdevice;
   return false;
#elif WRAPPER_CONFIG_MULTIVIEWPORT_D3D_ONLY
   const char *eng = pdevice->instance->vk.app_info.engine_name;

   return eng && (strstr(eng, "DXVK") || strstr(eng, "vkd3d"));
#else
   (void)pdevice;
   return true;
#endif
}

/* Is the emulated robustBufferAccess2 offered to this application? Policy only:
 * WRAPPER_CONFIG_ROBUST_BUFFER_ACCESS2_EMULATION / _D3D_ONLY. */
static bool
robust_buffer_access2_wanted(const struct wrapper_physical_device *pdevice)
{
#if !WRAPPER_CONFIG_ROBUST_BUFFER_ACCESS2_EMULATION
   (void)pdevice;
   return false;
#elif WRAPPER_CONFIG_ROBUST_BUFFER_ACCESS2_D3D_ONLY
   const char *eng = pdevice->instance->vk.app_info.engine_name;

   return eng && (strstr(eng, "DXVK") || strstr(eng, "vkd3d"));
#else
   (void)pdevice;
   return true;
#endif
}

void
wrapper_emu_init_physical(struct wrapper_physical_device *pdevice)
{
   const struct vk_features *base = &pdevice->base_supported_features;
   const struct vk_device_extension_table *ext = &pdevice->base_supported_extensions;
   const VkPhysicalDeviceLimits *drv = &pdevice->properties2.properties.limits;
   struct vk_features *sup = &pdevice->vk.supported_features;
   struct wrapper_emu *emu = &pdevice->emu;
   const char *env = getenv("WRAPPER_FEATURE_EMULATION");
   uint32_t api = pdevice->instance->vk.app_info.api_version;
   if (!api)
      api = VK_API_VERSION_1_0;
   api = MIN2(api, pdevice->properties2.properties.apiVersion);

   /* Asked first: what does the driver really have? A feature bit alone is not
    * enough, the limit that gives it a meaning has to reach the minimum in
    * wrapper_config.h (3) as well. */
   const struct emu_native nat = {
      .multi_draw_indirect = base->multiDrawIndirect &&
                             drv->maxDrawIndirectCount >= WRAPPER_CONFIG_NATIVE_MIN_DRAW_INDIRECT_COUNT,
      .multi_draw = ext->EXT_multi_draw && base->multiDraw &&
                    pdevice->native_max_multi_draw_count >= WRAPPER_CONFIG_NATIVE_MIN_MULTI_DRAW_COUNT,
      .multi_viewport = base->multiViewport &&
                        drv->maxViewports >= WRAPPER_CONFIG_NATIVE_MIN_VIEWPORTS,
   };

   memset(emu, 0, sizeof(*emu));

   /* WRAPPER_FEATURE_EMULATION=0: report exactly what the driver reports */
   if (!env || atoi(env)) {
      if (!base->shaderClipDistance) {
         emu->clip_distance = true;
         sup->shaderClipDistance = true;
      }

      /* cull distance and wireframe are built on a geometry shader */
      if (base->geometryShader) {
         if (!base->shaderCullDistance) {
            emu->cull_distance = true;
            sup->shaderCullDistance = true;
         }
         if (!base->fillModeNonSolid) {
            emu->fill_mode = true;
            sup->fillModeNonSolid = true;
         }
      }

      if (!base->depthClamp && ext->EXT_depth_clip_enable && base->depthClipEnable) {
         emu->depth_clamp = true;
         sup->depthClamp = true;
      }

      /* multiDrawIndirect: the driver does not have it (feature off, or a
       * maxDrawIndirectCount below the minimum) and the multi-draw engine stands in for it
       * (one native draw per entry). Whether it is offered is policy:
       * WRAPPER_CONFIG_MULTI_DRAW_INDIRECT_EMULATION and
       * WRAPPER_CONFIG_MULTIDRAW_D3D_ONLY, see wrapper_multidraw_wanted(). */
      if (!nat.multi_draw_indirect && wrapper_multidraw_wanted(pdevice))
         emu->multi_draw_indirect = true;

      /* VK_EXT_multi_draw: the driver does not have the extension, its
       * feature, or a maxMultiDrawCount of at least the minimum, and the same engine stands in
       * for it (one native draw per entry), under the same policy as
       * multiDrawIndirect: wrapper_multidraw_wanted(). */
      if (!nat.multi_draw && wrapper_multidraw_wanted(pdevice)) {
         emu->multi_draw_ext = true;
         pdevice->vk.supported_extensions.EXT_multi_draw = true;
         sup->multiDraw = true;
      }

      /* multiViewport: the driver does not have it (feature off, or a
       * maxViewports below the minimum). Offered with the Vulkan minimum of 16 viewports;
       * the draws use viewport 0 (see rewrite_viewports and the
       * vkCmdSetViewport / Scissor entry points below). */
      if (!nat.multi_viewport && multi_viewport_wanted(pdevice)) {
         emu->multi_viewport = true;
         sup->multiViewport = true;
      }

      /* robustBufferAccess2: the driver does not have it but has the
       * robustBufferAccess it is built on (reads past the end of a buffer are
       * zero there); the shader guard adds the dropped stores and atomics.
       * Policy: robust_buffer_access2_wanted(). */
      if (!base->robustBufferAccess2 && base->robustBufferAccess &&
          robust_buffer_access2_wanted(pdevice))
         emu->robust_buffer_access2 = true;

      /* robustImageAccess2: not rebuilt, see wrapper_config.h. The claim made
       * for vkd3d stays, on top of a driver that has robustImageAccess. */
#if WRAPPER_CONFIG_ROBUST_IMAGE_ACCESS2_VKD3D_CLAIM
      if (!base->robustImageAccess2 && base->robustImageAccess && pdevice->is_vkd3d)
         emu->robust_image_access2 = true;
#endif

      /* textureCompressionBC is the wrapper's answer, not the driver's. The
       * application's request for it is kept (wrapper_device.c puts its value
       * back after the driver was called). No decoder stands behind it. */
#if WRAPPER_CONFIG_TEXTURE_COMPRESSION_BC_REPORT
      sup->textureCompressionBC = true;
#endif

      /* promoted to core in 1.2: same capability, spelled shaderOutput*  */
      if (!ext->EXT_shader_viewport_index_layer && api >= VK_API_VERSION_1_2 &&
          base->shaderOutputViewportIndex && base->shaderOutputLayer) {
         emu->viewport_index_layer = true;
         pdevice->vk.supported_extensions.EXT_shader_viewport_index_layer = true;
      }
   }

   /* What the application is told is exactly what is backed: the driver, or the
    * multi-draw engine / the viewport clamp. A bare "supported" flag left behind
    * by a per-driver workaround would promise something nothing carries out. */
   sup->multiDrawIndirect = base->multiDrawIndirect || emu->multi_draw_indirect;
   sup->multiDraw = base->multiDraw || emu->multi_draw_ext;
   sup->multiViewport = base->multiViewport || emu->multi_viewport;

   /* Experiment, off by default: WRAPPER_TESS_GS_POINT_SIZE=1 reports point
    * size from tessellation / geometry stages that the driver does not report.
    * The shaders reach the driver unchanged and nothing is emulated, so only a
    * test on the device says whether the compiler honours it. */
   const char *ps = getenv("WRAPPER_TESS_GS_POINT_SIZE");
   if (pdevice->is_mali && ps && atoi(ps))
      sup->shaderTessellationAndGeometryPointSize = true;
   sup->robustBufferAccess2 = base->robustBufferAccess2 || emu->robust_buffer_access2;
   sup->robustImageAccess2 = base->robustImageAccess2 || emu->robust_image_access2;
   if (emu->robust_buffer_access2 || emu->robust_image_access2)
      pdevice->vk.supported_extensions.EXT_robustness2 = true;

   log_feature_plan(pdevice, &nat);
}

void
wrapper_emu_patch_limits(const struct wrapper_physical_device *pdevice,
                         VkPhysicalDeviceLimits *limits)
{
   const struct wrapper_emu *emu = &pdevice->emu;

   /* the Vulkan minimums that go with the features */
   if (emu->clip_distance || emu->cull_distance) {
      if (emu->clip_distance)
         limits->maxClipDistances = MAX2(limits->maxClipDistances, 8);
      if (emu->cull_distance)
         limits->maxCullDistances = MAX2(limits->maxCullDistances, 8);
      limits->maxCombinedClipAndCullDistances =
         MAX2(limits->maxCombinedClipAndCullDistances, 8);
   }

   /* multiDrawIndirect: the minimum that goes with the feature (a driver
    * without it reports 1). The engine takes any drawCount up to the cap. */
   if (emu->multi_draw_indirect)
      limits->maxDrawIndirectCount = MAX2(limits->maxDrawIndirectCount,
                                          WRAPPER_CONFIG_MULTIDRAW_ADVERTISED_MAX_COUNT);

   /* multiViewport: the minimum that goes with the feature (a driver without it
    * reports 1). Every viewport past the first is dropped before the driver. */
   if (emu->multi_viewport)
      limits->maxViewports = MAX2(limits->maxViewports,
                                  WRAPPER_CONFIG_MULTIVIEWPORT_ADVERTISED_MAX);
}

/* ------------------------------------------------------- SPIR-V registry */

struct wrapper_emu_shader {
   struct list_head link;
   VkShaderModule module;
   uint32_t *code;      /* the application's SPIR-V, before any workaround; NULL for a fragment
                         * shader that is only registered for its flags */
   size_t size;         /* bytes */
   uint32_t scan_flags; /* wrapper_spv_scan() of the module */
   /* what wrapper_spv_analyze() says about the "main" vertex entry, once */
   bool vs_info_valid;
   bool vs_info_ok;
   struct wrapper_spv_stage_info vs_info;
};

/* a message that is worth one line, not one per pipeline */
#define EMU_LOG_ONCE(...) do { \
   static bool once_; \
   if (!once_) { once_ = true; WRAPPER_LOG(info, __VA_ARGS__); } \
} while (0)

/* the first `limit` times: for a message whose arguments differ from one
 * pipeline to the next, where the first one alone does not tell the story */
#define EMU_LOG_FIRST(limit, ...) do { \
   static unsigned n_; \
   if (__atomic_fetch_add(&n_, 1, __ATOMIC_RELAXED) < (limit)) \
      WRAPPER_LOG(info, __VA_ARGS__); \
} while (0)

bool
wrapper_emu_wants_shaders(const struct wrapper_device *device)
{
   return device->emu.clip_distance || device->emu.cull_distance || device->emu.fill_mode ||
          device->emu_xfb_strip || device->emu.multi_viewport ||
          device->wnir.mode == WNIR_ALL;
}

VkResult
wrapper_emu_init_device(struct wrapper_device *device)
{
   device->emu = device->physical->emu;

   /* A physical-device capability is only active for this VkDevice when the
    * application enabled the corresponding feature. */
   device->emu.clip_distance &= device->vk.enabled_features.shaderClipDistance;
   device->emu.cull_distance &= device->vk.enabled_features.shaderCullDistance;
   device->emu.fill_mode &= device->vk.enabled_features.fillModeNonSolid;
   device->emu.depth_clamp &= device->vk.enabled_features.depthClamp;
   device->emu.multi_viewport &= device->vk.enabled_features.multiViewport;
   device->emu.multi_draw_indirect &= device->vk.enabled_features.multiDrawIndirect;
   device->emu.multi_draw_ext &= device->vk.enabled_features.multiDraw;
   device->emu.robust_buffer_access2 &= device->vk.enabled_features.robustBufferAccess2;

   device->emu_depth_clip =
      device->emu.depth_clamp &&
      device->vk.enabled_extensions.EXT_depth_clip_enable &&
      device->vk.enabled_features.depthClipEnable;
   /* The cull-distance and wireframe emulations are built on a geometry shader
    * the application never asked for. While one of them is active the native
    * device gets the geometry-shader feature, and the point-size feature that
    * lets the geometry stage forward gl_PointSize, whatever the application
    * enabled (wrapper_device.c, wrapper_enable_native_gs()). Keying this on
    * what the application enabled switched both emulations off for every
    * application that only asks for fillModeNonSolid / shaderCullDistance. */
   /* The Mali driver captures the odd triangles of a strip in the wrong vertex
    * order, also through a geometry shader: such draws become indexed list
    * draws (WRAPPER_XFB_STRIP_FIX=0 turns it off). */
   const char *xfb_env = getenv("WRAPPER_XFB_STRIP_FIX");
   device->emu_xfb_strip = device->physical->is_mali &&
                           device->vk.enabled_features.transformFeedback &&
                           (!xfb_env || atoi(xfb_env));
   device->emu_gs = device->physical->base_supported_features.geometryShader &&
                    (device->emu.cull_distance || device->emu.fill_mode);
   device->emu_gs_point_size =
      device->emu_gs &&
      device->physical->base_supported_features.shaderTessellationAndGeometryPointSize;

   simple_mtx_init(&device->shader_mutex, mtx_plain);

   if (device->emu.fill_mode && device->emu_gs) {
      list_inithead(&device->face_list);
      device->face_table = _mesa_hash_table_u64_create(NULL);
      if (!device->face_table) {
         simple_mtx_destroy(&device->shader_mutex);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
   }

   if (device->emu.multi_viewport) {
      list_inithead(&device->mv_list);
      device->mv_table = _mesa_hash_table_u64_create(NULL);
   }

   if (device->emu_xfb_strip) {
      list_inithead(&device->xfb_list);
      list_inithead(&device->xfb_indices);
      device->xfb_table = _mesa_hash_table_u64_create(NULL);
      if (!device->xfb_table)
         device->emu_xfb_strip = false;
   }

   if (wrapper_emu_wants_shaders(device)) {
      list_inithead(&device->shader_list);
      device->shader_table = _mesa_hash_table_u64_create(NULL);

      if (!device->shader_table) {
         WRAPPER_LOG(error, "Failed to allocate shader emulation table");
         simple_mtx_destroy(&device->shader_mutex);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
   }

   return VK_SUCCESS;
}

static void
shader_free(struct wrapper_emu_shader *s)
{
   free(s->code);
   free(s);
}

/* multiViewport: one pipeline per viewport (see that section) */
struct wrapper_mv_set {
   struct list_head link;
   uint32_t count;
   bool dyn_viewport, dyn_scissor;
   VkPipeline pipeline[WRAPPER_MV_MAX];        /* [0]: the application's */
};

/* transform feedback strips (see that section) */
struct wrapper_xfb_strip {
   struct list_head link;
   VkPipeline pipeline;
   VkPrimitiveTopology topology;               /* the application's */
};

struct wrapper_xfb_indices {
   struct list_head link;
   VkBuffer buffer;
   VkDeviceMemory memory;
   uint32_t prims;
   bool adjacency;
};

/* app pipeline -> its face-culling variants (see the polygonMode section) */
struct wrapper_face_set {
   struct list_head link;
   VkPipeline handle;                          /* the application's */
   VkPipeline pipeline[WRAPPER_CULL_SIGN_COUNT];
   struct wrapper_face_state state;
};

void
wrapper_emu_finish_device(struct wrapper_device *device)
{
   wrapper_multidraw_finish_device(device);

   if (device->shader_table) {
      list_for_each_entry_safe(struct wrapper_emu_shader, s, &device->shader_list, link) {
         list_del(&s->link);
         shader_free(s);
      }
      _mesa_hash_table_u64_destroy(device->shader_table);
      device->shader_table = NULL;
   }
   if (device->face_table) {
      /* sets of pipelines the application never destroyed */
      list_for_each_entry_safe(struct wrapper_face_set, set, &device->face_list, link) {
         list_del(&set->link);
         free(set);
      }
      _mesa_hash_table_u64_destroy(device->face_table);
      device->face_table = NULL;
   }
   if (device->mv_table) {
      list_for_each_entry_safe(struct wrapper_mv_set, set, &device->mv_list, link) {
         list_del(&set->link);
         free(set);
      }
      _mesa_hash_table_u64_destroy(device->mv_table);
      device->mv_table = NULL;
   }
   if (device->xfb_table) {
      list_for_each_entry_safe(struct wrapper_xfb_strip, x, &device->xfb_list, link) {
         list_del(&x->link);
         free(x);
      }
      _mesa_hash_table_u64_destroy(device->xfb_table);
      device->xfb_table = NULL;
   }
   simple_mtx_destroy(&device->shader_mutex);
}

void
wrapper_emu_add_shader(struct wrapper_device *device, VkShaderModule module,
                       const uint32_t *code, size_t size_bytes)
{
   struct wrapper_emu_shader *s, *old;
   uint32_t flags;

   if (!device->shader_table || module == VK_NULL_HANDLE)
      return;

   /* A rewrite starts from a vertex shader (clip / cull / wireframe) or, for
    * clip distance, from the fragment shader that goes with it. A fragment
    * shader is also registered, without its code, for what the geometry
    * shader of the rewrite has to know about it (does it read gl_PrimitiveID).
    * Nothing else is worth keeping. */
   flags = wrapper_spv_scan(code, size_bytes);
   /* the multiViewport passes need any pre-rasterization stage and the
    * fragment shader */
   const bool keep_code = (flags & WSPV_SCAN_VERTEX) ||
                          ((flags & WSPV_SCAN_FRAGMENT) &&
                           (device->emu.clip_distance || device->emu.multi_viewport ||
                            device->wnir.mode == WNIR_ALL)) ||
                          ((flags & (WSPV_SCAN_GEOMETRY | WSPV_SCAN_TESS)) &&
                           device->emu.multi_viewport);
   if (!keep_code && !((flags & WSPV_SCAN_FRAGMENT) && device->emu_gs))
      return;

   s = calloc(1, sizeof(*s));
   if (!s)
      return;
   if (keep_code) {
      s->code = malloc(size_bytes);
      if (!s->code) {
         free(s);
         return;
      }
      memcpy(s->code, code, size_bytes);
      s->size = size_bytes;
   }
   s->scan_flags = flags;
   s->module = module;

   simple_mtx_lock(&device->shader_mutex);
   old = _mesa_hash_table_u64_search(device->shader_table, (uint64_t)module);
   if (old) {
      list_del(&old->link);
      _mesa_hash_table_u64_remove(device->shader_table, (uint64_t)module);
   }
   list_add(&s->link, &device->shader_list);
   _mesa_hash_table_u64_insert(device->shader_table, (uint64_t)module, s);
   simple_mtx_unlock(&device->shader_mutex);

   if (old)
      shader_free(old);
}

void
wrapper_emu_remove_shader(struct wrapper_device *device, VkShaderModule module)
{
   struct wrapper_emu_shader *s;

   if (!device->shader_table || module == VK_NULL_HANDLE)
      return;

   simple_mtx_lock(&device->shader_mutex);
   s = _mesa_hash_table_u64_search(device->shader_table, (uint64_t)module);
   if (s) {
      list_del(&s->link);
      _mesa_hash_table_u64_remove(device->shader_table, (uint64_t)module);
   }
   simple_mtx_unlock(&device->shader_mutex);

   if (s)
      shader_free(s);
}

static struct wrapper_emu_shader *
shader_lookup(struct wrapper_device *device, VkShaderModule module)
{
   struct wrapper_emu_shader *s;

   if (!device->shader_table || module == VK_NULL_HANDLE)
      return NULL;
   simple_mtx_lock(&device->shader_mutex);
   s = _mesa_hash_table_u64_search(device->shader_table, (uint64_t)module);
   simple_mtx_unlock(&device->shader_mutex);
   return s;
}

/* Vertex-stage facts about a registered module; "main" (what every compiler
 * of interest uses) is analysed once per module, anything else every time.
 *
 * Pipelines are created from several threads at once and they can share a
 * vertex shader, so the lazy fill happens under the shader mutex: without it a
 * second thread can see vs_info_valid before the analysis result is visible
 * to it (weak memory ordering on ARM64) or read it while it is being written. */
static bool
shader_vs_info(struct wrapper_device *device, struct wrapper_emu_shader *s,
               const char *entry, struct wrapper_spv_stage_info *out)
{
   if (entry && !strcmp(entry, "main")) {
      bool ok;

      simple_mtx_lock(&device->shader_mutex);
      if (!s->vs_info_valid) {
         s->vs_info_ok = wrapper_spv_analyze(s->code, s->size, WSPV_VERTEX, "main", &s->vs_info);
         s->vs_info_valid = true;
      }
      *out = s->vs_info;
      ok = s->vs_info_ok;
      simple_mtx_unlock(&device->shader_mutex);
      return ok && out->found;
   }
   return wrapper_spv_analyze(s->code, s->size, WSPV_VERTEX, entry, out) && out->found;
}

/* Is there any module-level change this device can need? (False for a driver
 * that has all of it natively; the scan in wrapper_emu_fixup_module() is cheap
 * either way: it reads the capabilities and entry points only.) */
bool
wrapper_emu_module_fixup_wanted(const struct wrapper_device *device)
{
   const struct vk_features *base = &device->physical->base_supported_features;
   const struct vk_device_extension_table *ext = &device->physical->base_supported_extensions;

   return !base->shaderClipDistance || !base->shaderCullDistance ||
          !base->multiViewport || device->emu.multi_viewport ||
          !ext->EXT_shader_viewport_index_layer ||
          device->emu.robust_buffer_access2;
}

/*
 * SPIR-V changes every module bound for the driver needs, whichever pipeline
 * ends up using it. *words is a malloc'ed, writable module; it may be shrunk
 * or replaced (the old buffer is freed).
 *
 *  - ClipDistance / CullDistance the GPU can not compile are dropped: this is
 *    the fallback for a pipeline the emulation could not lower
 *  - SPV_EXT_shader_viewport_index_layer becomes the Vulkan 1.2 capabilities
 *  - a geometry shader writing gl_ViewportIndex without multiViewport keeps
 *    running, the index goes to a private variable (viewport 0)
 *  - robustBufferAccess2: a store or an atomic past the end of a storage
 *    buffer's runtime array is skipped (only when the application enabled it)
 */
void
wrapper_emu_fixup_module(const struct wrapper_device *device, uint32_t **words, size_t *bytes)
{
   const struct vk_features *base = &device->physical->base_supported_features;
   const struct vk_device_extension_table *ext = &device->physical->base_supported_extensions;
   uint32_t flags;
   uint32_t *n;
   size_t nsize;

   if (*bytes < 5 * sizeof(uint32_t))
      return;
   flags = wrapper_spv_scan(*words, *bytes);
   if (!flags)
      return;

   if ((flags & (WSPV_SCAN_CLIP_DISTANCE | WSPV_SCAN_CLIP_BUILTIN)) &&
       !base->shaderClipDistance &&
       !(flags & WSPV_SCAN_CLIP_BUILTIN))
      remove_ClipDistance(*words, bytes);

   if ((flags & (WSPV_SCAN_CULL_DISTANCE | WSPV_SCAN_CULL_BUILTIN)) &&
       !base->shaderCullDistance &&
       !(flags & WSPV_SCAN_CULL_BUILTIN))
      remove_CullDistance(*words, bytes);

   if ((flags & WSPV_SCAN_VIEWPORT_LAYER_EXT) && !ext->EXT_shader_viewport_index_layer &&
       wrapper_spv_translate_viewport_layer(*words, *bytes, &n, &nsize)) {
      free(*words);
      *words = n;
      *bytes = nsize;
   }

   /* the viewport index goes when the driver has no multiViewport, and also
    * when the wrapper's own multiViewport stands in for a driver value that is
    * too small to count as native (only viewport 0 reaches the driver) */
   if ((flags & WSPV_SCAN_GEOMETRY) && (flags & WSPV_SCAN_MULTI_VIEWPORT) &&
       (!base->multiViewport || device->emu.multi_viewport) &&
       wrapper_spv_strip_viewport_index_gs(*words, *bytes, NULL, &n, &nsize)) {
      free(*words);
      *words = n;
      *bytes = nsize;
   }

   /* last: this also covers the modules the passes above produced */
   if ((flags & WSPV_SCAN_STORAGE_BUFFER) && device->emu.robust_buffer_access2) {
      static bool logged_guard, logged_skip;
      struct wrapper_spv_guard_stats gs;

      if (wrapper_spv_guard_buffer_writes(*words, *bytes, &n, &nsize, &gs)) {
         free(*words);
         *words = n;
         *bytes = nsize;
         if (!logged_guard) {
            logged_guard = true;
            WRAPPER_LOG(info, "robustBufferAccess2: guarded %u store(s) and %u atomic(s) in the "
                              "first shader that writes a storage buffer (%u left as written)",
                        gs.stores, gs.atomics, gs.skipped);
         }
      }
      if (gs.skipped && !logged_skip) {
         logged_skip = true;
         WRAPPER_LOG(info, "robustBufferAccess2: %u storage-buffer write(s) in a shader can not be "
                           "guarded (fixed-size member, array of buffers, loop header, ...): left "
                           "as the application wrote them", gs.skipped);
      }
   }
}

static void *rw_alloc(struct wrapper_emu_rewrite *rw, size_t size);
static struct wrapper_xfb_strip *find_xfb_strip(struct wrapper_device *device,
                                                VkPipeline pipeline);
static struct wrapper_mv_set *find_mv_set(struct wrapper_device *device,
                                          VkPipeline pipeline);

/* ------------------------------------------ face culling of polygonMode GS */

/* A wireframe / point geometry shader culls faces itself, and which faces are
 * front depends on the cull mode, the front face and the sign of the viewport
 * height. When any of those is dynamic state, the pipeline gets one variant per
 * outcome and the command buffer binds the matching one. */

static uint32_t
face_sign(VkCullModeFlags cull, VkFrontFace front, bool flip_y)
{
   cull &= VK_CULL_MODE_FRONT_AND_BACK;
   if (cull == VK_CULL_MODE_NONE)
      return WRAPPER_CULL_SIGN_NONE;
   if (cull == VK_CULL_MODE_FRONT_AND_BACK)
      return WRAPPER_CULL_SIGN_ALL;

   /* see make_gs(): front means det < 0 when front_cw == flip_y */
   const bool front_negative = (front == VK_FRONT_FACE_CLOCKWISE) == flip_y;
   const bool cull_negative = cull == VK_CULL_MODE_FRONT_BIT ? front_negative
                                                             : !front_negative;
   return cull_negative ? WRAPPER_CULL_SIGN_NEGATIVE : WRAPPER_CULL_SIGN_POSITIVE;
}

static void
face_sign_params(uint32_t sign, struct wrapper_spv_gs_params *gp)
{
   gp->face_cull = sign == WRAPPER_CULL_SIGN_NONE ? WSPV_FACE_CULL_NONE :
                   sign == WRAPPER_CULL_SIGN_ALL ? WSPV_FACE_CULL_BOTH : WSPV_FACE_CULL_FRONT;
   gp->front_cw = false;
   gp->flip_y = sign == WRAPPER_CULL_SIGN_POSITIVE;
}

static bool
face_variants_wanted(const struct wrapper_face_state *st)
{
   const VkCullModeFlags cull = st->cull & VK_CULL_MODE_FRONT_AND_BACK;

   return st->dyn_cull ||
          (cull != VK_CULL_MODE_NONE && cull != VK_CULL_MODE_FRONT_AND_BACK &&
           (st->dyn_front || st->dyn_viewport));
}

void
wrapper_emu_face_apply(struct wrapper_command_buffer *wcb)
{
   struct wrapper_device *device = wcb->device;
   struct wrapper_face_set *set;

   if (wcb->emu_pipeline == VK_NULL_HANDLE || !device->face_table)
      return;
   simple_mtx_lock(&device->shader_mutex);
   set = _mesa_hash_table_u64_search(device->face_table, (uint64_t)wcb->emu_pipeline);
   simple_mtx_unlock(&device->shader_mutex);
   if (!set)
      return;

   const struct wrapper_face_state *st = &set->state;
   const uint32_t sign =
      face_sign(st->dyn_cull ? wcb->emu_cull : st->cull,
                st->dyn_front ? wcb->emu_front : st->front,
                st->dyn_viewport ? wcb->emu_flip_y : st->flip_y);
   const VkPipeline p = set->pipeline[sign] ? set->pipeline[sign] : set->handle;

   if (p != wcb->emu_applied) {
      device->dispatch_table.CmdBindPipeline(wcb->dispatch_handle,
                                             VK_PIPELINE_BIND_POINT_GRAPHICS, p);
      wcb->emu_applied = p;
   }
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdBindPipeline(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint,
                        VkPipeline pipeline)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;

   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      wcb->emu_pipeline = VK_NULL_HANDLE;
      wcb->xfb_strip = false;
      wcb->mv_set = find_mv_set(device, pipeline);

      const struct wrapper_xfb_strip *x = find_xfb_strip(device, pipeline);
      if (x) {
         device->dispatch_table.CmdBindPipeline(wcb->dispatch_handle, pipelineBindPoint,
                                                pipeline);
         device->dispatch_table.CmdSetPrimitiveTopology(wcb->dispatch_handle, x->topology);
         wcb->xfb_strip = true;
         wcb->xfb_topology = x->topology;
         return;
      }
      if (device->face_table &&
          __atomic_load_n(&device->face_set_count, __ATOMIC_RELAXED)) {
         struct wrapper_face_set *set;

         simple_mtx_lock(&device->shader_mutex);
         set = _mesa_hash_table_u64_search(device->face_table, (uint64_t)pipeline);
         simple_mtx_unlock(&device->shader_mutex);
         if (set) {
            wcb->emu_pipeline = pipeline;
            wcb->emu_applied = VK_NULL_HANDLE;
            wrapper_emu_face_apply(wcb);
            return;
         }
      }
   }
   device->dispatch_table.CmdBindPipeline(wcb->dispatch_handle, pipelineBindPoint, pipeline);
}

/* ------------------------------------- transform feedback of triangle strips */

/* The Mali driver captures the odd triangles of a strip in the wrong vertex
 * order (a geometry shader did not change it either). While transform feedback
 * is active, a draw of such a pipeline becomes an indexed triangle-list draw
 * with the Vulkan order: the pipeline has a dynamic topology, the draw sets
 * TRIANGLE_LIST, binds an index buffer of the strip's triangles and puts the
 * application's state back. Rasterization is unchanged (same triangles, same
 * winding, same first vertex). */

static bool
add_dynamic_state(struct wrapper_emu_rewrite *rw, VkGraphicsPipelineCreateInfo *info,
                  VkDynamicState state)
{
   const VkPipelineDynamicStateCreateInfo *old = info->pDynamicState;
   const uint32_t n = old ? old->dynamicStateCount : 0;
   VkPipelineDynamicStateCreateInfo *ds = rw_alloc(rw, sizeof(*ds));
   VkDynamicState *states = rw_alloc(rw, (n + 1) * sizeof(*states));

   if (!ds || !states)
      return false;
   if (old)
      *ds = *old;
   else
      *ds = (VkPipelineDynamicStateCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
   if (n)
      memcpy(states, old->pDynamicStates, n * sizeof(*states));
   states[n] = state;
   ds->dynamicStateCount = n + 1;
   ds->pDynamicStates = states;
   info->pDynamicState = ds;
   return true;
}

static void
request_strip(struct wrapper_emu_rewrite *rw, uint32_t index, VkPrimitiveTopology topology)
{
   if (rw->strip_count == rw->strip_cap) {
      const uint32_t cap = rw->strip_cap ? rw->strip_cap * 2 : 4;
      struct wrapper_strip_request *p = realloc(rw->strips, cap * sizeof(*p));
      if (!p)
         return;
      rw->strips = p;
      rw->strip_cap = cap;
   }
   rw->strips[rw->strip_count].index = index;
   rw->strips[rw->strip_count].topology = topology;
   rw->strip_count++;
}

void
wrapper_emu_destroy_xfb_buffers(struct wrapper_device *device)
{
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;

   if (!device->xfb_table)
      return;
   list_for_each_entry_safe(struct wrapper_xfb_indices, b, &device->xfb_indices, link) {
      list_del(&b->link);
      dt->DestroyBuffer(device->dispatch_handle, b->buffer, NULL);
      dt->FreeMemory(device->dispatch_handle, b->memory, NULL);
      free(b);
   }
}

void
wrapper_emu_register_xfb_strips(struct wrapper_device *device, struct wrapper_emu_rewrite *rw,
                                const VkPipeline *pipelines)
{
   for (uint32_t i = 0; i < rw->strip_count; i++) {
      const VkPipeline pipeline = pipelines[rw->strips[i].index];
      struct wrapper_xfb_strip *x;

      if (pipeline == VK_NULL_HANDLE || !device->xfb_table)
         continue;
      x = calloc(1, sizeof(*x));
      if (!x)
         continue;
      x->pipeline = pipeline;
      x->topology = rw->strips[i].topology;
      simple_mtx_lock(&device->shader_mutex);
      _mesa_hash_table_u64_insert(device->xfb_table, (uint64_t)pipeline, x);
      list_add(&x->link, &device->xfb_list);
      simple_mtx_unlock(&device->shader_mutex);
      __atomic_fetch_add(&device->xfb_strip_count, 1, __ATOMIC_RELAXED);
   }
}

static struct wrapper_xfb_strip *
find_xfb_strip(struct wrapper_device *device, VkPipeline pipeline)
{
   struct wrapper_xfb_strip *x;

   if (!device->xfb_table ||
       !__atomic_load_n(&device->xfb_strip_count, __ATOMIC_RELAXED))
      return NULL;
   simple_mtx_lock(&device->shader_mutex);
   x = _mesa_hash_table_u64_search(device->xfb_table, (uint64_t)pipeline);
   simple_mtx_unlock(&device->shader_mutex);
   return x;
}

/* indices of strip triangle i in the Vulkan order (first vertex provoking) */
static void
fill_strip_indices(uint32_t *out, uint32_t prims, bool adjacency)
{
   for (uint32_t i = 0; i < prims; i++) {
      const uint32_t odd = i & 1;
      if (adjacency) {
         out[3 * i + 0] = 2 * i;
         out[3 * i + 1] = 2 * i + (odd ? 4 : 2);
         out[3 * i + 2] = 2 * i + (odd ? 2 : 4);
      } else {
         out[3 * i + 0] = i;
         out[3 * i + 1] = i + 1 + odd;
         out[3 * i + 2] = i + 2 - odd;
      }
   }
}

/* A buffer with at least `prims` triangles; the pattern is the same for every
 * draw, so buffers are shared and only freed with the device. */
static VkBuffer
strip_index_buffer(struct wrapper_device *device, uint32_t prims, bool adjacency)
{
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;
   const VkPhysicalDeviceMemoryProperties *mp = &device->physical->memory_properties;
   struct wrapper_xfb_indices *b = NULL;
   VkBuffer result = VK_NULL_HANDLE;
   uint32_t cap = 4096, type = UINT32_MAX;

   if (prims > (1u << 22))
      return VK_NULL_HANDLE;
   while (cap < prims)
      cap *= 2;

   simple_mtx_lock(&device->shader_mutex);
   list_for_each_entry(struct wrapper_xfb_indices, it, &device->xfb_indices, link) {
      if (it->adjacency == adjacency && it->prims >= prims) {
         result = it->buffer;
         goto unlock;
      }
   }

   b = calloc(1, sizeof(*b));
   if (!b)
      goto unlock;
   const VkBufferCreateInfo bci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = (VkDeviceSize)cap * 3 * sizeof(uint32_t),
      .usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
   };
   if (dt->CreateBuffer(device->dispatch_handle, &bci, NULL, &b->buffer) != VK_SUCCESS)
      goto unlock;
   VkMemoryRequirements mr;
   dt->GetBufferMemoryRequirements(device->dispatch_handle, b->buffer, &mr);
   for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
      const VkMemoryPropertyFlags want =
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      if ((mr.memoryTypeBits & (1u << i)) &&
          (mp->memoryTypes[i].propertyFlags & want) == want) {
         type = i;
         break;
      }
   }
   const VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = mr.size,
      .memoryTypeIndex = type,
   };
   void *map = NULL;
   if (type == UINT32_MAX ||
       dt->AllocateMemory(device->dispatch_handle, &mai, NULL, &b->memory) != VK_SUCCESS) {
      dt->DestroyBuffer(device->dispatch_handle, b->buffer, NULL);
      goto unlock;
   }
   if (dt->BindBufferMemory(device->dispatch_handle, b->buffer, b->memory, 0) != VK_SUCCESS ||
       dt->MapMemory(device->dispatch_handle, b->memory, 0, VK_WHOLE_SIZE, 0, &map) !=
       VK_SUCCESS) {
      dt->DestroyBuffer(device->dispatch_handle, b->buffer, NULL);
      dt->FreeMemory(device->dispatch_handle, b->memory, NULL);
      goto unlock;
   }
   fill_strip_indices(map, cap, adjacency);
   dt->UnmapMemory(device->dispatch_handle, b->memory);
   b->prims = cap;
   b->adjacency = adjacency;
   list_add(&b->link, &device->xfb_indices);
   result = b->buffer;
   b = NULL;

unlock:
   simple_mtx_unlock(&device->shader_mutex);
   free(b);
   return result;
}

bool
wrapper_emu_draw_strip(struct wrapper_command_buffer *wcb, uint32_t vertexCount,
                       uint32_t instanceCount, uint32_t firstVertex,
                       uint32_t firstInstance)
{
   struct wrapper_device *device = wcb->device;
   const struct vk_device_dispatch_table *dt = &device->dispatch_table;

   if (!wcb->xfb_strip || !wcb->xfb_active)
      return false;

   const bool adj = wcb->xfb_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
   const uint32_t prims = adj ? (vertexCount >= 6 ? (vertexCount - 4) / 2 : 0)
                              : (vertexCount >= 3 ? vertexCount - 2 : 0);
   if (!prims)
      return false;                  /* draws nothing either way */

   const VkBuffer ib = strip_index_buffer(device, prims, adj);
   if (ib == VK_NULL_HANDLE)
      return false;

   dt->CmdSetPrimitiveTopology(wcb->dispatch_handle, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
   dt->CmdBindIndexBuffer(wcb->dispatch_handle, ib, 0, VK_INDEX_TYPE_UINT32);
   dt->CmdDrawIndexed(wcb->dispatch_handle, prims * 3, instanceCount, 0,
                      (int32_t)firstVertex, firstInstance);
   dt->CmdSetPrimitiveTopology(wcb->dispatch_handle, wcb->xfb_topology);
   if (wcb->ib_valid) {
      if (wcb->ib_size != VK_WHOLE_SIZE && dt->CmdBindIndexBuffer2KHR)
         dt->CmdBindIndexBuffer2KHR(wcb->dispatch_handle, wcb->ib_buffer, wcb->ib_offset,
                                    wcb->ib_size, wcb->ib_type);
      else
         dt->CmdBindIndexBuffer(wcb->dispatch_handle, wcb->ib_buffer, wcb->ib_offset,
                                wcb->ib_type);
   }
   return true;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdBeginTransformFeedbackEXT(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                                     uint32_t counterBufferCount,
                                     const VkBuffer *pCounterBuffers,
                                     const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->xfb_active = true;
   wcb->device->dispatch_table.CmdBeginTransformFeedbackEXT(
      wcb->dispatch_handle, firstCounterBuffer, counterBufferCount, pCounterBuffers,
      pCounterBufferOffsets);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdEndTransformFeedbackEXT(VkCommandBuffer commandBuffer, uint32_t firstCounterBuffer,
                                   uint32_t counterBufferCount,
                                   const VkBuffer *pCounterBuffers,
                                   const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->xfb_active = false;
   wcb->device->dispatch_table.CmdEndTransformFeedbackEXT(
      wcb->dispatch_handle, firstCounterBuffer, counterBufferCount, pCounterBuffers,
      pCounterBufferOffsets);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdBindIndexBuffer(VkCommandBuffer commandBuffer, VkBuffer buffer,
                           VkDeviceSize offset, VkIndexType indexType)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   wcb->ib_valid = buffer != VK_NULL_HANDLE;
   wcb->ib_buffer = buffer;
   wcb->ib_offset = offset;
   wcb->ib_size = VK_WHOLE_SIZE;
   wcb->ib_type = indexType;
   wcb->device->dispatch_table.CmdBindIndexBuffer(wcb->dispatch_handle, buffer, offset,
                                                  indexType);
}

static void
request_face_variants(struct wrapper_emu_rewrite *rw, uint32_t index,
                      const struct wrapper_face_state *st, const VkShaderModule *gs,
                      uint32_t initial)
{
   struct wrapper_face_request *r;

   if (rw->face_count == rw->face_cap) {
      uint32_t cap = rw->face_cap ? rw->face_cap * 2 : 4;
      r = realloc(rw->faces, cap * sizeof(*r));
      if (!r)
         return;
      rw->faces = r;
      rw->face_cap = cap;
   }
   r = &rw->faces[rw->face_count++];
   r->index = index;
   r->initial = initial;
   r->state = *st;
   memcpy(r->gs, gs, sizeof(r->gs));
}

void
wrapper_emu_create_face_variants(struct wrapper_device *device, struct wrapper_emu_rewrite *rw,
                                 VkPipelineCache cache,
                                 const VkGraphicsPipelineCreateInfo *native_infos,
                                 const VkAllocationCallbacks *alloc,
                                 const VkPipeline *pipelines)
{
   for (uint32_t i = 0; i < rw->face_count; i++) {
      const struct wrapper_face_request *r = &rw->faces[i];
      const VkGraphicsPipelineCreateInfo *base = &native_infos[r->index];
      const VkPipeline handle = pipelines[r->index];
      VkPipelineShaderStageCreateInfo *stages;
      struct wrapper_face_set *set;
      int gs = -1;

      if (handle == VK_NULL_HANDLE)
         continue;
      for (uint32_t j = 0; j < base->stageCount; j++)
         if (base->pStages[j].stage == VK_SHADER_STAGE_GEOMETRY_BIT)
            gs = j;
      if (gs < 0)
         continue;

      set = calloc(1, sizeof(*set));
      stages = malloc(base->stageCount * sizeof(*stages));
      if (!set || !stages) {
         free(set);
         free(stages);
         continue;
      }
      set->handle = handle;
      set->state = r->state;
      set->pipeline[r->initial] = handle;

      for (uint32_t s = 0; s < WRAPPER_CULL_SIGN_COUNT; s++) {
         if (s == r->initial || r->gs[s] == VK_NULL_HANDLE)
            continue;
         VkGraphicsPipelineCreateInfo ci = *base;
         memcpy(stages, base->pStages, base->stageCount * sizeof(*stages));
         stages[gs].module = r->gs[s];
         ci.pStages = stages;
         ci.flags &= ~VK_PIPELINE_CREATE_DERIVATIVE_BIT;
         ci.basePipelineHandle = VK_NULL_HANDLE;
         ci.basePipelineIndex = -1;
         if (device->dispatch_table.CreateGraphicsPipelines(device->dispatch_handle, cache, 1,
                                                            &ci, alloc,
                                                            &set->pipeline[s]) != VK_SUCCESS) {
            set->pipeline[s] = VK_NULL_HANDLE;
            EMU_LOG_FIRST(4, "polygonMode: a face-culling variant could not be created");
         }
      }
      free(stages);

      simple_mtx_lock(&device->shader_mutex);
      _mesa_hash_table_u64_insert(device->face_table, (uint64_t)handle, set);
      list_add(&set->link, &device->face_list);
      simple_mtx_unlock(&device->shader_mutex);
      __atomic_fetch_add(&device->face_set_count, 1, __ATOMIC_RELAXED);
   }
}

void
wrapper_emu_destroy_face_variants(struct wrapper_device *device, VkPipeline pipeline,
                                  const VkAllocationCallbacks *alloc)
{
   struct wrapper_face_set *set;
   struct wrapper_xfb_strip *x = find_xfb_strip(device, pipeline);
   struct wrapper_mv_set *mv = find_mv_set(device, pipeline);

   if (mv) {
      simple_mtx_lock(&device->shader_mutex);
      _mesa_hash_table_u64_remove(device->mv_table, (uint64_t)pipeline);
      list_del(&mv->link);
      simple_mtx_unlock(&device->shader_mutex);
      for (uint32_t p = 1; p < mv->count; p++)
         device->dispatch_table.DestroyPipeline(device->dispatch_handle, mv->pipeline[p], alloc);
      free(mv);
      __atomic_fetch_sub(&device->mv_set_count, 1, __ATOMIC_RELAXED);
   }
   if (x) {
      simple_mtx_lock(&device->shader_mutex);
      _mesa_hash_table_u64_remove(device->xfb_table, (uint64_t)pipeline);
      list_del(&x->link);
      simple_mtx_unlock(&device->shader_mutex);
      free(x);
      __atomic_fetch_sub(&device->xfb_strip_count, 1, __ATOMIC_RELAXED);
   }

   if (!device->face_table || pipeline == VK_NULL_HANDLE ||
       !__atomic_load_n(&device->face_set_count, __ATOMIC_RELAXED))
      return;
   simple_mtx_lock(&device->shader_mutex);
   set = _mesa_hash_table_u64_search(device->face_table, (uint64_t)pipeline);
   if (set) {
      _mesa_hash_table_u64_remove(device->face_table, (uint64_t)pipeline);
      list_del(&set->link);
   }
   simple_mtx_unlock(&device->shader_mutex);
   if (!set)
      return;
   for (uint32_t s = 0; s < WRAPPER_CULL_SIGN_COUNT; s++)
      if (set->pipeline[s] != VK_NULL_HANDLE && set->pipeline[s] != set->handle)
         device->dispatch_table.DestroyPipeline(device->dispatch_handle, set->pipeline[s], alloc);
   free(set);
   __atomic_fetch_sub(&device->face_set_count, 1, __ATOMIC_RELAXED);
}

/* ------------------------------------------------------ pipeline rewrite */

static void *
rw_alloc(struct wrapper_emu_rewrite *rw, size_t size)
{
   void *p;

   if (rw->block_count == rw->block_cap) {
      uint32_t cap = rw->block_cap ? rw->block_cap * 2 : 16;
      void **n = realloc(rw->blocks, cap * sizeof(*n));
      if (!n)
         return NULL;
      rw->blocks = n;
      rw->block_cap = cap;
   }
   p = calloc(1, size);
   if (p)
      rw->blocks[rw->block_count++] = p;
   return p;
}

/* Hands a temporary shader module to `rw`; it is destroyed with the rewrite. */
static bool
rw_track_module(struct wrapper_emu_rewrite *rw, VkShaderModule m)
{
   if (rw->module_count + 1 > rw->module_cap) {
      uint32_t cap = rw->module_cap ? rw->module_cap * 2 : 8;
      VkShaderModule *n = realloc(rw->modules, cap * sizeof(*n));
      if (!n)
         return false;
      rw->modules = n;
      rw->module_cap = cap;
   }
   rw->modules[rw->module_count++] = m;
   return true;
}

/* A module for the driver out of SPIR-V the wrapper produced or kept. `tag`
 * names it in the shader dump (WRAPPER_LOG_LEVEL=shader). */
static bool
rw_make_module(struct wrapper_device *device, struct wrapper_emu_rewrite *rw,
               const char *tag, const uint32_t *code, size_t size, VkShaderModule *out)
{
   VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
   uint32_t *words = malloc(size);
   VkResult res;

   *out = VK_NULL_HANDLE;
   if (!words)
      return false;
   memcpy(words, code, size);
   wrapper_shader_driver_patch(device, words, &size);
   wrapper_emu_fixup_module(device, &words, &size);

   if (WRAPPER_LOG_LEVEL(shader))
      dump_shader_code_tagged(tag, words, size);

   ci.codeSize = size;
   ci.pCode = words;
   res = device->dispatch_table.CreateShaderModule(device->dispatch_handle, &ci, NULL, out);
   free(words);
   if (res != VK_SUCCESS) {
      WRAPPER_LOG(error, "Pipeline rewrite: the driver refused the generated %s module (%d)",
                  tag, (int)res);
      *out = VK_NULL_HANDLE;
      return false;
   }
   if (!rw_track_module(rw, *out)) {
      device->dispatch_table.DestroyShaderModule(device->dispatch_handle, *out, NULL);
      *out = VK_NULL_HANDLE;
      return false;
   }
   return true;
}

static bool has_dynamic_state(const VkGraphicsPipelineCreateInfo *info, VkDynamicState state);

/* depthClamp -> depth clip control, polygonMode LINE/POINT -> FILL (the
 * geometry shader draws the lines / points; the driver must never be asked for
 * a polygon mode it lacks). One copy of the rasterization state. */
static void
rewrite_rasterization(struct wrapper_device *device, struct wrapper_emu_rewrite *rw,
                      VkGraphicsPipelineCreateInfo *info, bool gs_fill_ready)
{
   const struct wrapper_emu *emu = &device->emu;
   const VkPipelineRasterizationStateCreateInfo *rs = info->pRasterizationState;
   const bool clamp = emu->depth_clamp && device->emu_depth_clip && rs && rs->depthClampEnable;
   const bool fill = emu->fill_mode && gs_fill_ready && rs &&
                     rs->polygonMode != VK_POLYGON_MODE_FILL &&
                     !has_dynamic_state(info, VK_DYNAMIC_STATE_POLYGON_MODE_EXT);
   VkPipelineRasterizationStateCreateInfo *n;

   if (!clamp && !fill)
      return;

   n = rw_alloc(rw, sizeof(*n));
   if (!n)
      return;
   *n = *rs;
   if (clamp)
      rw->n_depth_clamp++;

   if (fill)
      n->polygonMode = VK_POLYGON_MODE_FILL;

   if (clamp) {
      n->depthClampEnable = VK_FALSE;
      /* clamp on means clip off, unless the application said otherwise itself */
      if (!vk_find_struct_const(rs->pNext, PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT)) {
         VkPipelineRasterizationDepthClipStateCreateInfoEXT *dc = rw_alloc(rw, sizeof(*dc));
         if (!dc)
            return;
         dc->sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT;
         dc->pNext = n->pNext;
         dc->depthClipEnable = VK_FALSE;
         n->pNext = dc;
      }
   }

   info->pRasterizationState = n;
}

static void
rewrite_viewports(struct wrapper_emu_rewrite *rw, VkGraphicsPipelineCreateInfo *info)
{
   const VkPipelineViewportStateCreateInfo *vp = info->pViewportState;
   VkPipelineViewportStateCreateInfo *n;

   if (!vp || (vp->viewportCount <= 1 && vp->scissorCount <= 1))
      return;

   n = rw_alloc(rw, sizeof(*n));
   if (!n)
      return;
   *n = *vp;
   rw->n_viewports++;
   n->viewportCount = MIN2(n->viewportCount, 1);
   n->scissorCount = MIN2(n->scissorCount, 1);
   info->pViewportState = n;
}

static bool
has_dynamic_state(const VkGraphicsPipelineCreateInfo *info, VkDynamicState state)
{
   const VkPipelineDynamicStateCreateInfo *ds = info->pDynamicState;

   for (uint32_t i = 0; ds && i < ds->dynamicStateCount; i++)
      if (ds->pDynamicStates[i] == state)
         return true;
   return false;
}

/* the code of a stage as the rewrite currently has it */
struct stage_code {
   const uint32_t *code;    /* registry's copy or `owned` */
   size_t size;
   uint32_t *owned;         /* malloc'ed by a lowering, or NULL */
   bool changed;
};

static void
stage_replace(struct stage_code *s, uint32_t *words, size_t size);

/* back to the application's module (a half done NIR attempt) */
static void
stage_reset(struct stage_code *s, const struct wrapper_emu_shader *app)
{
   if (s->owned)
      wrapper_spv_free(s->owned);
   s->owned = NULL;
   s->code = app->code;
   s->size = app->size;
   s->changed = false;
}

static void
stage_replace(struct stage_code *s, uint32_t *words, size_t size)
{
   if (s->owned)
      wrapper_spv_free(s->owned);
   s->owned = words;
   s->code = words;
   s->size = size;
   s->changed = true;
}

/*
 * The distances can't be reproduced for this pipeline: the vertex shader keeps
 * running, the distances go to a private variable and are ignored. The point
 * is the driver: it must never be handed a ClipDistance / CullDistance builtin
 * it can not compile (the Mali compiler crashes on them).
 */
static bool
stage_drop_distance(struct stage_code *vs, const char *entry, bool cull)
{
   uint32_t *code = NULL;
   size_t size = 0;
   const bool ok = cull ? wrapper_spv_lower_cull_vs(vs->code, vs->size, entry,
                                                    WSPV_LOCATION_NONE, &code, &size)
                        : wrapper_spv_lower_clip_vs(vs->code, vs->size, entry,
                                                    WSPV_LOCATION_NONE, &code, &size);

   if (ok)
      stage_replace(vs, code, size);
   return ok;
}

/*
 * What the polygonMode geometry shader needs to cull faces the way the
 * fixed-function stage would have: cullMode, frontFace and the orientation of
 * the viewport. The three can be dynamic state; a value the pipeline does not
 * carry is not guessed -- no face culling then -- except for the viewport of a
 * D3D layer: DXVK and vkd3d always flip it (negative height) and set it
 * dynamically.
 */
static void
gs_face_state(const struct wrapper_device *device, const VkGraphicsPipelineCreateInfo *info,
              struct wrapper_spv_gs_params *gp)
{
   const VkPipelineRasterizationStateCreateInfo *rs = info->pRasterizationState;
   const VkPipelineViewportStateCreateInfo *vp = info->pViewportState;
   const char *eng = device->physical->instance->vk.app_info.engine_name;
   const bool d3d = eng && (strstr(eng, "DXVK") || strstr(eng, "vkd3d"));

   gp->face_cull = WSPV_FACE_CULL_NONE;
   gp->front_cw = false;
   gp->flip_y = false;
   if (!rs)
      return;

   if (!has_dynamic_state(info, VK_DYNAMIC_STATE_CULL_MODE) &&
       !has_dynamic_state(info, VK_DYNAMIC_STATE_FRONT_FACE))
      gp->face_cull = (uint32_t)rs->cullMode & WSPV_FACE_CULL_BOTH;
   gp->front_cw = rs->frontFace == VK_FRONT_FACE_CLOCKWISE;

   if (has_dynamic_state(info, VK_DYNAMIC_STATE_VIEWPORT) ||
       has_dynamic_state(info, VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT))
      gp->flip_y = d3d;
   else if (vp && vp->pViewports && vp->viewportCount > 0)
      gp->flip_y = vp->pViewports[0].height < 0.0f;
}

/*
 * The shader side of a pipeline:
 *
 *  1. clip distance      VS + FS lowered (vertex + fragment pipelines only)
 *  2. cull distance /    a geometry shader built from the vertex shader's
 *     polygonMode        outputs is added; the vertex shader first exports the
 *     LINE / POINT       cull distances as a varying the geometry shader reads
 *
 * Whatever can't be done exactly (no fragment shader, a pipeline that already
 * has geometry / tessellation stages, no room for the extra varying, ...) is
 * done approximately: the distances are dropped from the vertex shader (the
 * planes are ignored) and polygonMode is left to the driver. The driver never
 * sees ClipDistance / CullDistance; the pipeline is never refused for this.
 */
static void
rewrite_shaders(struct wrapper_device *device, struct wrapper_emu_rewrite *rw,
                VkGraphicsPipelineCreateInfo *info, VkPolygonMode app_polygon_mode,
                uint32_t index)
{
   const struct wrapper_emu *emu = &device->emu;
   const VkPhysicalDeviceLimits *lim = &device->physical->properties2.properties.limits;
   const VkPipelineRasterizationStateCreateInfo *rs = info->pRasterizationState;
   struct wrapper_emu_shader *vss, *fss = NULL;
   struct wrapper_spv_stage_info vi, fi;
   struct stage_code vsc = {0}, fsc = {0}, vs_cull = {0}, gsc = {0};
   VkPipelineShaderStageCreateInfo *stages;
   VkShaderModule vm = VK_NULL_HANDLE, fm = VK_NULL_HANDLE, gm = VK_NULL_HANDLE;
   const char *vs_name;
   int vs = -1, fs = -1;
   bool extra_stage = false;
   uint32_t prim = 0;
   struct wrapper_face_state face = {0};
   bool vs_nir = false, fs_nir = false;
   VkShaderModule face_gs[WRAPPER_CULL_SIGN_COUNT] = {0};
   uint32_t face_initial = 0;
   bool face_variants = false;
   /* what this pipeline got; added to `rw` once the rewrite is committed */
   uint32_t c_clip = 0, c_clip_drop = 0, c_cull = 0, c_cull_drop = 0, c_fill = 0;

   for (uint32_t i = 0; i < info->stageCount; i++) {
      switch (info->pStages[i].stage) {
      case VK_SHADER_STAGE_VERTEX_BIT:
         vs = i;
         break;
      case VK_SHADER_STAGE_FRAGMENT_BIT:
         fs = i;
         break;
      case VK_SHADER_STAGE_GEOMETRY_BIT:
      case VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT:
      case VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT:
         extra_stage = true;
         break;
      default:
         break;
      }
   }
   if (vs < 0)
      return;

   vs_name = info->pStages[vs].pName;
   vss = shader_lookup(device, info->pStages[vs].module);
   if (!vss || !shader_vs_info(device, vss, vs_name, &vi))
      return;

   /* the exact emulations are written for a plain vertex (+ fragment) pipeline
    * that rasterizes */
   const bool plain = !extra_stage && !(rs && rs->rasterizerDiscardEnable);

   /* A dynamic topology has to stay in the class of the pipeline's own (point,
    * line, triangle) unless the application enabled the unrestricted variant,
    * which this wrapper does not offer: the class is all the geometry shader
    * needs, list / strip / fan are the same triangles to it. */
   if (info->pInputAssemblyState) {
      switch (info->pInputAssemblyState->topology) {
      case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
         prim = 1;
         break;
      case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
         prim = 2;
         break;
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
         prim = 3;
         break;
      default:
         break;
      }
   }

   if (emu->clip_distance && vi.clip_unknown)
      EMU_LOG_ONCE("clip distance: unsupported BuiltIn type, skipping emulation");

   if (emu->cull_distance && vi.cull_unknown)
      EMU_LOG_ONCE("cull distance: unsupported BuiltIn type, skipping emulation");

   const bool has_clip = emu->clip_distance && !vi.clip_unknown &&
                         vi.has_clip && vi.clip_count > 0;
   const bool has_cull = emu->cull_distance && !vi.cull_unknown &&
                         vi.has_cull && vi.cull_count > 0;
   const bool xfb = vi.xfb && !extra_stage;
   const bool want_fill = emu->fill_mode && device->emu_gs && plain && prim == 3 &&
                          (app_polygon_mode == VK_POLYGON_MODE_LINE ||
                           app_polygon_mode == VK_POLYGON_MODE_POINT) &&
                          !has_dynamic_state(info, VK_DYNAMIC_STATE_POLYGON_MODE_EXT);
   /* triangle strips captured by transform feedback: see emu_xfb_strip. A
    * pipeline with a dynamic topology is left to the driver. */
   VkPrimitiveTopology strip_topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
   bool want_strip = false;
   if (xfb && device->emu_xfb_strip && info->pInputAssemblyState &&
       device->dispatch_table.CmdSetPrimitiveTopology &&
       !has_dynamic_state(info, VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY)) {
      strip_topology = info->pInputAssemblyState->topology;
      want_strip = strip_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
                   strip_topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
   }
   if (!has_clip && !has_cull && !want_fill && !want_strip)
      return;

   vsc.code = vss->code;
   vsc.size = vss->size;

   if (xfb) {
      /* Transform feedback captures the distances too, so they are kept as
       * float[N] outputs with their XFB decorations, never dropped. No culling
       * or wireframe geometry shader here: everything must be captured. */
      uint32_t loc = vi.slots_end, fs_end = 0;
      uint32_t *vcode = NULL, *fcode = NULL;
      size_t vsize = 0, fsize = 0;

      if (fs >= 0 && plain) {
         fss = shader_lookup(device, info->pStages[fs].module);
         if (fss && wrapper_spv_analyze(fss->code, fss->size, WSPV_FRAGMENT,
                                        info->pStages[fs].pName, &fi) && fi.found)
            fs_end = fi.slots_end;
         else
            fss = NULL;
      }
      if (loc != WSPV_SLOTS_UNKNOWN && fs_end != WSPV_SLOTS_UNKNOWN)
         loc = MAX2(loc, fs_end);

      if (has_clip) {
         if (loc != WSPV_SLOTS_UNKNOWN &&
             wrapper_spv_lower_clip_vs(vsc.code, vsc.size, vs_name, loc, &vcode, &vsize)) {
            stage_replace(&vsc, vcode, vsize);
            c_clip++;
            if (fss && wrapper_spv_lower_clip_fs(fss->code, fss->size, info->pStages[fs].pName,
                                                 vi.clip_count, loc, &fcode, &fsize))
               stage_replace(&fsc, fcode, fsize);
            loc += vi.clip_count;
         } else if (stage_drop_distance(&vsc, vs_name, false)) {
            c_clip_drop++;
         }
      }
      if (has_cull) {
         if (loc != WSPV_SLOTS_UNKNOWN &&
             wrapper_spv_lower_cull_vs(vsc.code, vsc.size, vs_name, loc, &vcode, &vsize)) {
            stage_replace(&vsc, vcode, vsize);
            loc += vi.cull_count;
         } else {
            stage_drop_distance(&vsc, vs_name, true);
         }
         c_cull_drop++;       /* captured, but no primitive is culled */
      }

      if (want_strip && add_dynamic_state(rw, info, VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY)) {
         request_strip(rw, index, strip_topology);
         EMU_LOG_FIRST(8, "transform feedback: triangle strips drawn as indexed lists");
      }
      goto build;
   }

   /* ---- 1. clip distance ---- */
   if (has_clip) {
      bool done = false;

      if (!plain || fs < 0) {
         EMU_LOG_ONCE("clip distance: %s, the clip planes are ignored for it",
                      fs < 0 ? "pipeline without fragment shader" :
                               "pipeline with geometry / tessellation stages or rasterizer discard");
      } else {
         uint32_t *vcode = NULL, *fcode = NULL;
         size_t vsize = 0, fsize = 0;
         uint32_t loc, budget;

         fss = shader_lookup(device, info->pStages[fs].module);
         if (!fss || !wrapper_spv_analyze(fss->code, fss->size, WSPV_FRAGMENT,
                                          info->pStages[fs].pName, &fi) || !fi.found) {
            EMU_LOG_ONCE("clip distance: fragment shader unknown, the clip planes are ignored");
         } else if (vi.slots_end == WSPV_SLOTS_UNKNOWN || fi.slots_end == WSPV_SLOTS_UNKNOWN) {
            EMU_LOG_ONCE("clip distance: shader interface not understood, the clip planes are ignored");
         } else {
            loc = MAX2(vi.slots_end, fi.slots_end);
            budget = MIN2(lim->maxVertexOutputComponents, lim->maxFragmentInputComponents) / 4;
            if (loc + vi.clip_count > budget) {
               EMU_LOG_ONCE("clip distance: no room for %u more varyings (%u used, %u available), "
                            "the clip planes are ignored", vi.clip_count, loc, budget);
            } else if (nir_stage(device, &vsc, &info->pStages[vs], vss,
                                 &(struct wnir_patch){ .clip_vs = true, .location = loc }) &&
                       nir_stage(device, &fsc, &info->pStages[fs], fss,
                                 &(struct wnir_patch){ .clip_fs = true, .location = loc,
                                                       .clip_count = vi.clip_count })) {
               vs_nir = fs_nir = true;
               vs_name = "main";
               done = true;
               c_clip++;
            } else if (!(stage_reset(&vsc, vss), stage_reset(&fsc, fss),
                         wrapper_spv_lower_clip_vs(vss->code, vss->size, vs_name, loc,
                                                   &vcode, &vsize)) ||
                       !wrapper_spv_lower_clip_fs(fss->code, fss->size, info->pStages[fs].pName,
                                                  vi.clip_count, loc, &fcode, &fsize)) {
               EMU_LOG_ONCE("clip distance: shader pattern not supported, the clip planes are ignored");
               if (vcode)
                  wrapper_spv_free(vcode);
               if (fcode)
                  wrapper_spv_free(fcode);
            } else {
               stage_replace(&vsc, vcode, vsize);
               stage_replace(&fsc, fcode, fsize);
               done = true;
               c_clip++;
            }
         }
      }

      if (!done) {
         if (stage_drop_distance(&vsc, vs_name, false))
            c_clip_drop++;
         else
            EMU_LOG_ONCE("clip distance: the vertex shader's ClipDistance can not be removed, "
                         "the pipeline is created as it is");
      }
   }

   /* ---- 2. geometry shader: cull distance and polygon mode ---- */
   bool cull_handled = !has_cull;     /* in the geometry shader, or dropped */

   if ((has_cull || want_fill) && plain && device->emu_gs && prim != 0 &&
       !vi.has_layer && !vi.has_viewport_index) {
      /* the geometry shader forwards gl_PrimitiveID only for a fragment shader
       * that reads it (unknown fragment shader: forward it) */
      bool fs_pid = true;
      if (fs < 0) {
         fs_pid = false;
      } else {
         struct wrapper_emu_shader *fsr = shader_lookup(device, info->pStages[fs].module);
         if (fsr)
            fs_pid = (fsr->scan_flags & WSPV_SCAN_PRIMITIVE_ID) != 0;
      }

      struct wrapper_spv_gs_params gp = {
         .in_prim = prim,
         .out_mode = want_fill ? (app_polygon_mode == VK_POLYGON_MODE_LINE ? WSPV_GS_WIRE
                                                                           : WSPV_GS_POINTS)
                               : WSPV_GS_PASS,
         .cull_location = WSPV_GS_NO_CULL,
         .cull_count = 0,
         .forward_primitive_id = fs_pid,
         .shader_int16 = device->vk.enabled_features.shaderInt16,
         .shader_int64 = device->vk.enabled_features.shaderInt64,
         .shader_float16 = device->vk.enabled_features.shaderFloat16,
         .shader_float64 = device->vk.enabled_features.shaderFloat64,
         .storage_input_output16 = device->vk.enabled_features.storageInputOutput16,
         .forward_point_size = device->emu_gs_point_size,
      };
      struct wrapper_spv_stage_info cur;
      const struct stage_code *gs_vs = &vsc;
      uint32_t out_vertices = gp.out_mode == WSPV_GS_WIRE ? 4 : prim;
      uint32_t out_comps;

      if (want_fill) {
         gs_face_state(device, info, &gp);
         if (rs && device->face_table) {
            face.dyn_cull = has_dynamic_state(info, VK_DYNAMIC_STATE_CULL_MODE);
            face.dyn_front = has_dynamic_state(info, VK_DYNAMIC_STATE_FRONT_FACE);
            face.dyn_viewport =
               has_dynamic_state(info, VK_DYNAMIC_STATE_VIEWPORT) ||
               has_dynamic_state(info, VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT);
            face.cull = rs->cullMode;
            face.front = rs->frontFace;
            face.flip_y = gp.flip_y;
            face_variants = face_variants_wanted(&face);
            if (face_variants) {
               face_initial = face_sign(face.cull, face.front, face.flip_y);
               face_sign_params(face_initial, &gp);
            }
         }
      }

      if (!wrapper_spv_analyze(vsc.code, vsc.size, WSPV_VERTEX, vs_name, &cur) || !cur.found ||
          cur.slots_end == WSPV_SLOTS_UNKNOWN) {
         EMU_LOG_FIRST(8, "geometry shader emulation: vertex shader interface not understood");
         goto gs_done;
      }

      /* what a geometry shader would have to carry per vertex */
      out_comps = cur.slots_end * 4 + 8;
      if (out_vertices > lim->maxGeometryOutputVertices ||
          out_comps > lim->maxGeometryOutputComponents ||
          out_comps * out_vertices > lim->maxGeometryTotalOutputComponents) {
         EMU_LOG_FIRST(8, "geometry shader emulation: %u components x %u vertices exceed the geometry limits",
                       out_comps, out_vertices);
         goto gs_done;
      }

      if (has_cull) {
         /* the cull varying only travels from the vertex shader to the geometry
          * shader (it is not forwarded), so it only has to clear the vertex
          * shader's own outputs -- the clip varyings included */
         uint32_t loc = cur.slots_end, budget, *code = NULL;
         size_t size = 0;
         const uint32_t vecs = (cur.cull_count + 3) / 4;

         budget = MIN2(lim->maxVertexOutputComponents, lim->maxGeometryInputComponents) / 4;
         if (loc + vecs > budget) {
            EMU_LOG_FIRST(8, "cull distance: no room for %u more varyings (%u used, %u available)",
                          vecs, loc, budget);
         } else if (nir_stage(device, &vsc, &info->pStages[vs], vss,
                              &(struct wnir_patch){ .cull_vs = true, .location = loc })) {
            vs_nir = true;
            vs_name = "main";
            cull_handled = true;      /* the built-in is gone either way */
            gp.cull_location = loc;
            gp.cull_count = cur.cull_count;
         } else if (!wrapper_spv_export_cull_vs(vsc.code, vsc.size, vs_name, loc, &code, &size)) {
            EMU_LOG_FIRST(8, "cull distance: vertex shader pattern not supported");
         } else {
            vs_cull.code = code;
            vs_cull.size = size;
            vs_cull.owned = code;
            gp.cull_location = loc;
            gp.cull_count = cur.cull_count;
            gs_vs = &vs_cull;
         }

         /* no cull varying: the cull distance goes (the wireframe geometry
          * shader below can not forward the builtin) */
         if (gs_vs == &vsc && gp.cull_location == WSPV_GS_NO_CULL) {
            cull_handled = stage_drop_distance(&vsc, vs_name, true);
            if (!cull_handled)
               goto gs_done;
            c_cull_drop++;
         }
      }

      if (gp.cull_location == WSPV_GS_NO_CULL && !want_fill)
         goto gs_done;

      {
         uint32_t *gcode = NULL;
         size_t gsize = 0;

         if (!wrapper_spv_make_gs(gs_vs->code, gs_vs->size, vs_name, &gp, &gcode, &gsize)) {
            EMU_LOG_FIRST(8, "geometry shader emulation (%s): this vertex shader's outputs can not be "
                             "forwarded (struct varyings, layer / viewport index, a clip / cull "
                             "distance it writes)",
                          want_fill ? (gp.out_mode == WSPV_GS_WIRE ? "polygonMode LINE"
                                                                   : "polygonMode POINT")
                                    : "cull distance");
         } else {
            gsc.code = gsc.owned = gcode;
            gsc.size = gsize;
            gsc.changed = true;
            if (gs_vs == &vs_cull) {           /* the vertex shader now exports the cull varying */
               stage_replace(&vsc, vs_cull.owned, vs_cull.size);
               vs_cull.owned = NULL;
               cull_handled = true;
               c_cull++;
            } else if (gp.cull_location != WSPV_GS_NO_CULL) {
               c_cull++;                        /* exported by the NIR path */
            }
            if (want_fill)
               c_fill++;

            /* the other face-culling outcomes, from the same vertex shader */
            for (uint32_t sg = 0; face_variants && sg < WRAPPER_CULL_SIGN_COUNT; sg++) {
               if (sg == face_initial ||
                   (!face.dyn_cull && (sg == WRAPPER_CULL_SIGN_NONE ||
                                       sg == WRAPPER_CULL_SIGN_ALL)))
                  continue;
               struct wrapper_spv_gs_params vp = gp;
               uint32_t *vcode = NULL;
               size_t vsize = 0;

               face_sign_params(sg, &vp);
               if (wrapper_spv_make_gs(gs_vs->code, gs_vs->size, vs_name, &vp, &vcode, &vsize)) {
                  rw_make_module(device, rw, "gs_face", vcode, vsize, &face_gs[sg]);
                  wrapper_spv_free(vcode);
               }
            }
            EMU_LOG_FIRST(12, "geometry shader built: %s%s%s, input %s, face cull %u (frontFace %s, "
                              "%s viewport), cull varying %s, primitive id %s, %zu bytes",
                          want_fill ? (gp.out_mode == WSPV_GS_WIRE ? "polygonMode LINE"
                                                                   : "polygonMode POINT")
                                    : "",
                          want_fill && gp.cull_location != WSPV_GS_NO_CULL ? " + " : "",
                          gp.cull_location != WSPV_GS_NO_CULL ? "cull distance" : "",
                          prim == 3 ? "triangles" : prim == 2 ? "lines" : "points",
                          want_fill ? gp.face_cull : 0,
                          gp.front_cw ? "CW" : "CCW", gp.flip_y ? "flipped" : "normal",
                          gp.cull_location != WSPV_GS_NO_CULL ? "yes" : "no",
                          gp.forward_primitive_id ? "forwarded" : "not read", gsize);
         }
      }
   }

gs_done:
   if (emu->fill_mode && app_polygon_mode != VK_POLYGON_MODE_FILL && !c_fill) {
      /* the driver gets the polygon mode it does not support: it draws something
       * else, or nothing -- the one line that explains an invisible wireframe */
      EMU_LOG_FIRST(12, "polygonMode %s: no geometry shader for this pipeline (%s); the application's "
                        "polygon mode goes to the driver",
                    app_polygon_mode == VK_POLYGON_MODE_LINE ? "LINE" : "POINT",
                    has_dynamic_state(info, VK_DYNAMIC_STATE_POLYGON_MODE_EXT) ? "dynamic polygon mode" :
                    !device->emu_gs ? "no geometry shader on the device" :
                    !plain ? "geometry / tessellation stages or rasterizer discard" :
                    prim != 3 ? "not a triangle topology" :
                    "the vertex shader could not be forwarded or the limits do not fit, see above");
   }

   /* the cull distance did not make it into a geometry shader: drop it */
   if (!cull_handled) {
      if (stage_drop_distance(&vsc, vs_name, true))
         c_cull_drop++;
      else
         EMU_LOG_ONCE("cull distance: the vertex shader's CullDistance can not be removed, "
                      "the pipeline is created as it is");
   }

build:
   if (!vsc.changed && !fsc.changed && !gsc.changed)
      goto out;

   if (vsc.changed && !rw_make_module(device, rw, "vs_lowered", vsc.code, vsc.size, &vm))
      goto out;
   if (fsc.changed && !rw_make_module(device, rw, "fs_lowered", fsc.code, fsc.size, &fm))
      goto out;
   if (gsc.changed && !rw_make_module(device, rw, "gs_generated", gsc.code, gsc.size, &gm))
      goto out;

   stages = rw_alloc(rw, (info->stageCount + 1) * sizeof(*stages));
   if (!stages)
      goto out;
   {
      /* the stages stay in pipeline order: the geometry shader goes right
       * behind the vertex shader (vertex, geometry, fragment) */
      uint32_t n = 0;

      for (uint32_t i = 0; i < info->stageCount; i++) {
         stages[n] = info->pStages[i];
         if ((int)i == vs && vm)
            stages[n].module = vm;
         if ((int)i == fs && fm)
            stages[n].module = fm;
         if (((int)i == vs && vm && vs_nir) || ((int)i == fs && fm && fs_nir)) {
            stages[n].pName = "main";
            stages[n].pSpecializationInfo = NULL;
         }
         n++;
         if ((int)i == vs && gm) {
            memset(&stages[n], 0, sizeof(stages[n]));
            stages[n].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[n].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
            stages[n].module = gm;
            stages[n].pName = "main";
            n++;
         }
      }
      info->stageCount = n;
   }
   info->pStages = stages;
   if (gm && face_variants) {
      face_gs[face_initial] = gm;
      request_face_variants(rw, index, &face, face_gs, face_initial);
   }
   rw->n_clip += c_clip;
   rw->n_clip_dropped += c_clip_drop;
   rw->n_cull += c_cull;
   rw->n_cull_dropped += c_cull_drop;
   rw->n_fill += c_fill;

out:
   if (vsc.owned)
      wrapper_spv_free(vsc.owned);
   if (fsc.owned)
      wrapper_spv_free(fsc.owned);
   if (vs_cull.owned)
      wrapper_spv_free(vs_cull.owned);
   if (gsc.owned)
      wrapper_spv_free(gsc.owned);
}

/* The NIR path for one stage, starting from the application's own module.
 * false: the caller patches the SPIR-V instead. */
static bool
nir_stage(struct wrapper_device *device, struct stage_code *sc,
          const VkPipelineShaderStageCreateInfo *stage,
          const struct wrapper_emu_shader *app, const struct wnir_patch *patch)
{
   uint32_t *code = NULL;
   size_t size = 0;

   if (device->wnir.mode == WNIR_OFF || !app || !app->code || sc->changed)
      return false;
   if (!wnir_transform(&device->wnir, app->code, app->size, stage->stage, stage->pName,
                       stage->pSpecializationInfo, patch, &code, &size))
      return false;
   stage_replace(sc, code, size);
   return true;
}

/* WRAPPER_NIR=all: every vertex and fragment module goes through NIR, patched
 * or not (modules already replaced by a rewrite are not in the registry) */
static void
nir_all_stages(struct wrapper_device *device, struct wrapper_emu_rewrite *rw,
               VkGraphicsPipelineCreateInfo *info)
{
   VkPipelineShaderStageCreateInfo *stages = NULL;

   for (uint32_t i = 0; i < info->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *st = &info->pStages[i];
      struct stage_code sc = {0};
      const struct wnir_patch none = {0};
      VkShaderModule module = VK_NULL_HANDLE;

      if (st->module == VK_NULL_HANDLE ||
          (st->stage != VK_SHADER_STAGE_VERTEX_BIT &&
           st->stage != VK_SHADER_STAGE_FRAGMENT_BIT))
         continue;
      const struct wrapper_emu_shader *app = shader_lookup(device, st->module);
      if (!nir_stage(device, &sc, st, app, &none))
         continue;
      if (rw_make_module(device, rw, "nir", sc.code, sc.size, &module)) {
         if (!stages) {
            stages = rw_alloc(rw, info->stageCount * sizeof(*stages));
            if (stages)
               memcpy(stages, info->pStages, info->stageCount * sizeof(*stages));
         }
         if (stages) {
            stages[i].module = module;
            stages[i].pName = "main";
            stages[i].pSpecializationInfo = NULL;
         }
      }
      wrapper_spv_free(sc.owned);
   }
   if (stages)
      info->pStages = stages;
}

/* ------------------------------------------------------- multiViewport */

/*
 * The driver has one viewport. A pipeline whose last pre-rasterization stage
 * writes gl_ViewportIndex becomes one pipeline per viewport: pass i has
 * viewport i as its only viewport and a shader that keeps only the primitives
 * of viewport i (wrapper_spv_viewport_pass). Every draw is replayed once per
 * pass (WRAPPER_MV_REPLAY).
 */
struct wrapper_mv_request {
   uint32_t index, count;
   int stage, fs;                              /* stage indices, fs < 0: none */
   VkShaderModule pre[WRAPPER_MV_MAX], frag[WRAPPER_MV_MAX];
   const VkPipelineViewportStateCreateInfo *app_viewport;
   bool dyn_viewport, dyn_scissor;
};

static bool
mv_module(struct wrapper_device *device, struct wrapper_emu_rewrite *rw,
          const struct wrapper_emu_shader *app, uint32_t model, const char *entry,
          uint32_t pass, VkShaderModule *module)
{
   uint32_t *code = NULL;
   size_t size = 0;
   bool ok;

   if (!wrapper_spv_viewport_pass(app->code, app->size, model, entry, pass, &code, &size))
      return false;
   ok = rw_make_module(device, rw, "viewport", code, size, module);
   wrapper_spv_free(code);
   return ok;
}

static void
mv_prepare(struct wrapper_device *device, struct wrapper_emu_rewrite *rw,
           VkGraphicsPipelineCreateInfo *info, uint32_t index)
{
   const VkPipelineViewportStateCreateInfo *vp = info->pViewportState;
   const struct wrapper_emu_shader *app, *app_fs = NULL;
   int stage = -1, fs = -1;
   uint32_t model = WSPV_VERTEX;

   if (!device->mv_table || !vp || vp->viewportCount < 2 ||
       vp->viewportCount > WRAPPER_MV_MAX ||
       has_dynamic_state(info, VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT))
      return;

   /* the last pre-rasterization stage: GS, else TES, else VS */
   const VkShaderStageFlagBits order[] = {
      VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
      VK_SHADER_STAGE_VERTEX_BIT,
   };
   const uint32_t models[] = { WSPV_GEOMETRY, 2 /* TessellationEvaluation */, WSPV_VERTEX };
   for (uint32_t k = 0; k < 3 && stage < 0; k++) {
      for (uint32_t i = 0; i < info->stageCount; i++) {
         if (info->pStages[i].stage == order[k]) {
            stage = i;
            model = models[k];
         }
      }
   }
   for (uint32_t i = 0; i < info->stageCount; i++)
      if (info->pStages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
         fs = i;
   if (stage < 0 || info->pStages[stage].module == VK_NULL_HANDLE)
      return;
   app = shader_lookup(device, info->pStages[stage].module);
   if (!app || !app->code)
      return;
   if (fs >= 0 && info->pStages[fs].module != VK_NULL_HANDLE)
      app_fs = shader_lookup(device, info->pStages[fs].module);

   struct wrapper_mv_request req = {
      .index = index,
      .count = vp->viewportCount,
      .stage = stage,
      .fs = fs,
      .app_viewport = vp,
      .dyn_viewport = has_dynamic_state(info, VK_DYNAMIC_STATE_VIEWPORT),
      .dyn_scissor = has_dynamic_state(info, VK_DYNAMIC_STATE_SCISSOR),
   };
   for (uint32_t p = 0; p < req.count; p++) {
      if (!mv_module(device, rw, app, model, info->pStages[stage].pName, p, &req.pre[p]))
         return;                 /* writes no gl_ViewportIndex: viewport 0 only */
      if (app_fs && app_fs->code)
         mv_module(device, rw, app_fs, WSPV_FRAGMENT, info->pStages[fs].pName, p,
                   &req.frag[p]);    /* only if it reads gl_ViewportIndex */
   }

   VkPipelineShaderStageCreateInfo *stages =
      rw_alloc(rw, info->stageCount * sizeof(*stages));
   VkPipelineViewportStateCreateInfo *one = rw_alloc(rw, sizeof(*one));
   if (!stages || !one)
      return;
   if (rw->mv_count == rw->mv_cap) {
      const uint32_t cap = rw->mv_cap ? rw->mv_cap * 2 : 4;
      struct wrapper_mv_request *r = realloc(rw->mvs, cap * sizeof(*r));
      if (!r)
         return;
      rw->mvs = r;
      rw->mv_cap = cap;
   }
   memcpy(stages, info->pStages, info->stageCount * sizeof(*stages));
   stages[stage].module = req.pre[0];
   if (fs >= 0 && req.frag[0] != VK_NULL_HANDLE)
      stages[fs].module = req.frag[0];
   *one = *vp;
   one->viewportCount = 1;
   one->scissorCount = MIN2(vp->scissorCount, 1);
   info->pStages = stages;
   info->pViewportState = one;
   rw->mvs[rw->mv_count++] = req;
   EMU_LOG_FIRST(8, "multiViewport: %u passes per draw", req.count);
}

void
wrapper_emu_create_mv_variants(struct wrapper_device *device, struct wrapper_emu_rewrite *rw,
                               VkPipelineCache cache,
                               const VkGraphicsPipelineCreateInfo *native_infos,
                               const VkAllocationCallbacks *alloc,
                               const VkPipeline *pipelines)
{
   for (uint32_t r = 0; r < rw->mv_count; r++) {
      const struct wrapper_mv_request *req = &rw->mvs[r];
      const VkGraphicsPipelineCreateInfo *base = &native_infos[req->index];
      const VkPipelineViewportStateCreateInfo *app = req->app_viewport;
      const VkPipeline handle = pipelines[req->index];
      VkPipelineShaderStageCreateInfo *stages;
      struct wrapper_mv_set *set;
      uint32_t p;

      if (handle == VK_NULL_HANDLE || !base->pViewportState)
         continue;
      set = calloc(1, sizeof(*set));
      stages = malloc(base->stageCount * sizeof(*stages));
      if (!set || !stages) {
         free(set);
         free(stages);
         continue;
      }
      set->count = req->count;
      set->dyn_viewport = req->dyn_viewport;
      set->dyn_scissor = req->dyn_scissor;
      set->pipeline[0] = handle;

      for (p = 1; p < req->count; p++) {
         VkGraphicsPipelineCreateInfo ci = *base;
         VkPipelineViewportStateCreateInfo one = *base->pViewportState;

         memcpy(stages, base->pStages, base->stageCount * sizeof(*stages));
         stages[req->stage].module = req->pre[p];
         if (req->fs >= 0 && req->frag[p] != VK_NULL_HANDLE)
            stages[req->fs].module = req->frag[p];
         one.pViewports = app->pViewports && !req->dyn_viewport ? &app->pViewports[p] : NULL;
         one.pScissors = app->pScissors && !req->dyn_scissor && p < app->scissorCount
                            ? &app->pScissors[p] : NULL;
         ci.pStages = stages;
         ci.pViewportState = &one;
         ci.flags &= ~VK_PIPELINE_CREATE_DERIVATIVE_BIT;
         ci.basePipelineHandle = VK_NULL_HANDLE;
         ci.basePipelineIndex = -1;
         if (device->dispatch_table.CreateGraphicsPipelines(device->dispatch_handle, cache, 1,
                                                            &ci, alloc,
                                                            &set->pipeline[p]) != VK_SUCCESS)
            break;
      }
      free(stages);
      if (p < req->count) {
         WRAPPER_LOG(error, "multiViewport: pass %u could not be created", p);
         for (uint32_t q = 1; q < p; q++)
            device->dispatch_table.DestroyPipeline(device->dispatch_handle, set->pipeline[q],
                                                   alloc);
         set->count = 1;                        /* viewport 0 only */
      }
      simple_mtx_lock(&device->shader_mutex);
      _mesa_hash_table_u64_insert(device->mv_table, (uint64_t)handle, set);
      list_add(&set->link, &device->mv_list);
      simple_mtx_unlock(&device->shader_mutex);
      __atomic_fetch_add(&device->mv_set_count, 1, __ATOMIC_RELAXED);
   }
}

static struct wrapper_mv_set *
find_mv_set(struct wrapper_device *device, VkPipeline pipeline)
{
   struct wrapper_mv_set *set;

   if (!device->mv_table || !__atomic_load_n(&device->mv_set_count, __ATOMIC_RELAXED))
      return NULL;
   simple_mtx_lock(&device->shader_mutex);
   set = _mesa_hash_table_u64_search(device->mv_table, (uint64_t)pipeline);
   simple_mtx_unlock(&device->shader_mutex);
   return set;
}

uint32_t
wrapper_emu_mv_passes(const struct wrapper_command_buffer *wcb)
{
   return wcb->mv_set && wcb->mv_set->count > 1 ? wcb->mv_set->count : 0;
}

/* viewport i as viewport 0 (dynamic state) */
static void
mv_set_dynamic(struct wrapper_command_buffer *wcb, uint32_t i)
{
   const struct vk_device_dispatch_table *dt = &wcb->device->dispatch_table;

   if (wcb->mv_set->dyn_viewport)
      dt->CmdSetViewport(wcb->dispatch_handle, 0, 1, &wcb->mv_vp[i]);
   if (wcb->mv_set->dyn_scissor)
      dt->CmdSetScissor(wcb->dispatch_handle, 0, 1, &wcb->mv_sc[i]);
}

void
wrapper_emu_mv_pass(struct wrapper_command_buffer *wcb, uint32_t pass)
{
   wcb->device->dispatch_table.CmdBindPipeline(wcb->dispatch_handle,
                                               VK_PIPELINE_BIND_POINT_GRAPHICS,
                                               wcb->mv_set->pipeline[pass]);
   mv_set_dynamic(wcb, pass);
}

void
wrapper_emu_mv_end(struct wrapper_command_buffer *wcb)
{
   wrapper_emu_mv_pass(wcb, 0);      /* the state the application expects */
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawIndirectCount(VkCommandBuffer commandBuffer, VkBuffer buffer,
                             VkDeviceSize offset, VkBuffer countBuffer,
                             VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
                             uint32_t stride)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   WRAPPER_MV_REPLAY(wcb, wcb->device->dispatch_table.CmdDrawIndirectCount(
      wcb->dispatch_handle, buffer, offset, countBuffer, countBufferOffset, maxDrawCount,
      stride));
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawIndexedIndirectCount(VkCommandBuffer commandBuffer, VkBuffer buffer,
                                    VkDeviceSize offset, VkBuffer countBuffer,
                                    VkDeviceSize countBufferOffset, uint32_t maxDrawCount,
                                    uint32_t stride)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   WRAPPER_MV_REPLAY(wcb, wcb->device->dispatch_table.CmdDrawIndexedIndirectCount(
      wcb->dispatch_handle, buffer, offset, countBuffer, countBufferOffset, maxDrawCount,
      stride));
}

/* Does this create info need anything from the emulation layer at all? */
static bool
info_needs_rewrite(const struct wrapper_device *device, const VkGraphicsPipelineCreateInfo *info)
{
   const struct wrapper_emu *emu = &device->emu;
   const VkPipelineRasterizationStateCreateInfo *rs = info->pRasterizationState;
   const VkPipelineViewportStateCreateInfo *vp = info->pViewportState;

   if (rs && ((emu->depth_clamp && device->emu_depth_clip && rs->depthClampEnable) ||
              (emu->fill_mode && rs->polygonMode != VK_POLYGON_MODE_FILL)))
      return true;
   if (emu->multi_viewport && vp && (vp->viewportCount > 1 || vp->scissorCount > 1))
      return true;
   /* clip / cull distance live in the shaders: only the registry can tell */
   return device->shader_table != NULL && info->stageCount > 0;
}

const VkGraphicsPipelineCreateInfo *
wrapper_emu_rewrite_graphics(struct wrapper_device *device, uint32_t count,
                             const VkGraphicsPipelineCreateInfo *infos,
                             struct wrapper_emu_rewrite *rw)
{
   const struct wrapper_emu *emu = &device->emu;
   uint32_t changed = 0;

   memset(rw, 0, sizeof(*rw));

   if (!emu->clip_distance && !emu->cull_distance && !emu->fill_mode &&
       !emu->multi_viewport && !(emu->depth_clamp && device->emu_depth_clip) &&
       !device->emu_xfb_strip && device->wnir.mode != WNIR_ALL)
      return infos;

   for (uint32_t i = 0; i < count; i++) {
      /* work on a private copy of this one create info; the array of the
       * application is only duplicated once something really changed */
      VkGraphicsPipelineCreateInfo info = infos[i];
      const VkPolygonMode mode = info.pRasterizationState ? info.pRasterizationState->polygonMode
                                                          : VK_POLYGON_MODE_FILL;

      if (!info_needs_rewrite(device, &infos[i]))
         continue;

      const uint32_t fills = rw->n_fill;

      rewrite_shaders(device, rw, &info, mode, i);
      if (emu->multi_viewport)
         mv_prepare(device, rw, &info, i);
      if (device->wnir.mode == WNIR_ALL)
         nir_all_stages(device, rw, &info);
      /* only the polygonMode geometry shader (not the XFB one) allows FILL */
      rewrite_rasterization(device, rw, &info, rw->n_fill > fills);
      if (emu->multi_viewport)
         rewrite_viewports(rw, &info);

      if (info.pRasterizationState == infos[i].pRasterizationState &&
          info.pViewportState == infos[i].pViewportState &&
          info.pStages == infos[i].pStages && info.stageCount == infos[i].stageCount &&
          info.pDynamicState == infos[i].pDynamicState)
         continue;                       /* nothing to hand to the driver but the original */

      if (!rw->infos) {
         rw->infos = malloc(count * sizeof(*infos));
         if (!rw->infos)
            return infos;
         memcpy(rw->infos, infos, count * sizeof(*infos));
      }
      rw->infos[i] = info;
      changed++;
   }

   if (rw->n_clip || rw->n_clip_dropped || rw->n_cull || rw->n_cull_dropped || rw->n_fill ||
       rw->n_depth_clamp || rw->n_viewports)
      WRAPPER_LOG(info, "Pipeline rewrite (%u of %u): clipDistance lowered %u / ignored %u, "
                        "cullDistance geometry shader %u / ignored %u, polygonMode geometry shader %u, "
                        "depthClamp %u, viewport clamp %u",
                  changed, count, rw->n_clip, rw->n_clip_dropped, rw->n_cull, rw->n_cull_dropped,
                  rw->n_fill, rw->n_depth_clamp, rw->n_viewports);

   return rw->infos ? rw->infos : infos;
}

void
wrapper_emu_rewrite_free(struct wrapper_device *device, struct wrapper_emu_rewrite *rw)
{
   for (uint32_t i = 0; i < rw->module_count; i++)
      device->dispatch_table.DestroyShaderModule(device->dispatch_handle, rw->modules[i], NULL);
   for (uint32_t i = 0; i < rw->block_count; i++)
      free(rw->blocks[i]);
   free(rw->modules);
   free(rw->blocks);
   free(rw->infos);
   free(rw->faces);
   free(rw->strips);
   free(rw->mvs);
   memset(rw, 0, sizeof(*rw));
}

/* ----------------------------------------------------- indirect draw dispatch */

/* vkCmdDrawIndirect / vkCmdDrawIndexedIndirect (the generated trampolines call
 * wrapper_CmdDrawIndirect and wrapper_CmdDrawIndexedIndirect) live in the
 * multi-draw engine: wrapper_multidraw.c. */

/* ------------------------------------------------- viewport / scissor cmds */

/* A driver with a real multiViewport (feature and maxViewports >=
 * WRAPPER_CONFIG_NATIVE_MIN_VIEWPORTS) gets every viewport / scissor call untouched. Where the wrapper stands in for it
 * (device->emu.multi_viewport) only viewport 0 / scissor 0 reaches the driver:
 * a call that does not start at 0 is dropped, a longer array is cut to one entry. */
VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetViewport(VkCommandBuffer commandBuffer, uint32_t firstViewport,
                       uint32_t viewportCount, const VkViewport *pViewports)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;

   if (firstViewport == 0 && viewportCount > 0 && pViewports)
      wcb->emu_flip_y = pViewports[0].height < 0.0f;
   for (uint32_t i = 0; pViewports && i < viewportCount &&
                        firstViewport + i < WRAPPER_MV_MAX; i++)
      wcb->mv_vp[firstViewport + i] = pViewports[i];
   if (device->emu.multi_viewport) {
      if (firstViewport != 0 || viewportCount == 0)
         return;
      viewportCount = 1;
   }
   device->dispatch_table.CmdSetViewport(wcb->dispatch_handle, firstViewport,
                                         viewportCount, pViewports);
   wrapper_emu_face_apply(wcb);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetScissor(VkCommandBuffer commandBuffer, uint32_t firstScissor,
                      uint32_t scissorCount, const VkRect2D *pScissors)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;

   for (uint32_t i = 0; pScissors && i < scissorCount &&
                        firstScissor + i < WRAPPER_MV_MAX; i++)
      wcb->mv_sc[firstScissor + i] = pScissors[i];
   if (device->emu.multi_viewport) {
      if (firstScissor != 0 || scissorCount == 0)
         return;
      scissorCount = 1;
   }
   device->dispatch_table.CmdSetScissor(wcb->dispatch_handle, firstScissor,
                                        scissorCount, pScissors);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetViewportWithCount(VkCommandBuffer commandBuffer, uint32_t viewportCount,
                                const VkViewport *pViewports)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;

   if (viewportCount > 0 && pViewports)
      wcb->emu_flip_y = pViewports[0].height < 0.0f;
   if (device->emu.multi_viewport)
      viewportCount = MIN2(viewportCount, 1);
   device->dispatch_table.CmdSetViewportWithCount(wcb->dispatch_handle,
                                                  viewportCount, pViewports);
   wrapper_emu_face_apply(wcb);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdSetScissorWithCount(VkCommandBuffer commandBuffer, uint32_t scissorCount,
                               const VkRect2D *pScissors)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;

   if (device->emu.multi_viewport)
      scissorCount = MIN2(scissorCount, 1);
   device->dispatch_table.CmdSetScissorWithCount(wcb->dispatch_handle,
                                                 scissorCount, pScissors);
}
