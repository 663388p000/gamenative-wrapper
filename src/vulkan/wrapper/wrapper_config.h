/*
 * Wrapper feature policy.
 * Change these switches here instead of editing capability logic in multiple files.
 * 1 = enabled, 0 = disabled.
 */
#ifndef WRAPPER_CONFIG_H
#define WRAPPER_CONFIG_H

/* Permit the wrapper's null-descriptor compatibility path for D3D engines
 * when the native driver does not expose VK_EXT_robustness2. */
#define WRAPPER_CONFIG_D3D_NULL_DESCRIPTOR_EMULATION 1

/* robustBufferAccess2 and robustImageAccess2 are native-only: bounds checking
 * cannot be reproduced outside the GPU, so there are deliberately no fake
 * switches for them. multiDrawIndirect is different -- it has a real
 * emulation (wrapper_multidraw.c) and its own switches below. */

/* ------------------------------------------------------------------------
 * multiDrawIndirect engine (wrapper_multidraw.c)
 *
 * Plain compile-time switches: edit the number, rebuild. Nothing in this
 * section is read from the environment.
 * ---------------------------------------------------------------------- */

/* Master switch.
 * 1: when the driver has no multiDrawIndirect, the engine backs it and the
 *    wrapper reports it (feature and maxDrawIndirectCount) to the application.
 * 0: the feature is reported only when the driver has it, and
 *    vkCmdDrawIndirect / vkCmdDrawIndexedIndirect are forwarded untouched. */
#define WRAPPER_CONFIG_MULTI_DRAW_INDIRECT_EMULATION 1

/* Report the emulated feature to Direct3D translation layers (DXVK, vkd3d)
 * only.
 * 1: other applications keep seeing "no multiDrawIndirect" and use their own
 *    single-draw path. The emulation cannot reproduce DrawIndex (gl_DrawID),
 *    which native Vulkan renderers do read.
 * 0: every application sees the feature. */
#define WRAPPER_CONFIG_MULTIDRAW_D3D_ONLY 1

/* Check every multi-draw command before it reaches the driver and drop the
 * draws the GPU could not read safely (past the end of the indirect buffer, on
 * a misaligned address).
 * 0: send the draws exactly as the application gave them. */
#define WRAPPER_CONFIG_MULTIDRAW_FIX_DRAWS 1

/* The driver has multiDrawIndirect natively: merge the draws of a command that
 * exceeds maxDrawIndirectCount into the fewest legal native calls instead of
 * one illegal call.
 * 0: native drivers get every command untouched. */
#define WRAPPER_CONFIG_MULTIDRAW_MERGE_NATIVE 1

/* Log lines (level "info"): first use, each kind of fix once, a shader that
 * reads DrawIndex, and a summary when the device is destroyed. */
#define WRAPPER_CONFIG_MULTIDRAW_DIAG_LOG 1

/* maxDrawIndirectCount reported while emulating. 65535 is the Vulkan minimum
 * for a driver that has the feature; it cannot be set lower. */
#define WRAPPER_CONFIG_MULTIDRAW_ADVERTISED_MAX_COUNT 65535u

/* Safety cap, always on: the most draws one command may send (the rest is
 * dropped and logged). Must not be lower than the advertised maximum. */
#define WRAPPER_CONFIG_MULTIDRAW_MAX_SUBDRAWS (1u << 20)

/* ------------------------------------------------------------------------
 * Which GPUs the wrapper runs on
 *
 * Plain compile-time switch: edit the number, rebuild.
 * ---------------------------------------------------------------------- */

/* Arm Mali (and Immortalis) GPUs only.
 * 1: vkCreateInstance fails with VK_ERROR_INCOMPATIBLE_DRIVER when the driver
 *    underneath offers no Mali GPU, so the wrapper does not start at all on
 *    anything else; a non-Mali GPU that shows up next to a Mali one is hidden
 *    from the application.  The decision is made from what the native driver
 *    reports about itself (vendor ID 0x13B5, driver ID or device name), never
 *    from a WRAPPER_VENDOR_ID / WRAPPER_DEVICE_NAME override.
 * 0: no check; the per-vendor branches for other GPUs become reachable. */
#define WRAPPER_CONFIG_MALI_ONLY 1

/* ------------------------------------------------------------------------
 * Vulkan 1.3
 *
 * Plain compile-time switch: edit the number, rebuild.
 * ---------------------------------------------------------------------- */

/* Lowering of the core 1.3 calls (dynamic rendering, synchronization2, ...)
 * onto a 1.1 / 1.2 driver.
 * 1: possible, and only for a driver that reports less than Vulkan 1.3; even
 *    then it stays opt-in (WRAPPER_EMULATE_VULKAN_1_3=1 in the environment).
 *    A driver that reports 1.3 or newer ALWAYS gets its own entry points
 *    called, whatever the environment says: nothing is lowered, and the log
 *    says so once per GPU.
 * 0: never lowered. */
#define WRAPPER_CONFIG_VULKAN13_EMULATION 1

/* ------------------------------------------------------------------------
 * VK_EXT_multi_draw (wrapper_multidraw.c)
 *
 * Native first: when the driver exposes the extension it is forwarded as it
 * is and none of this is used.  Plain compile-time switches.
 * ---------------------------------------------------------------------- */

/* 1: a driver without VK_EXT_multi_draw gets the extension from the wrapper
 *    (extension, multiDraw feature, maxMultiDrawCount property;
 *    vkCmdDrawMultiEXT / vkCmdDrawMultiIndexedEXT become a run of native
 *    single draws, in the original order).
 * 0: the extension is reported only when the driver has it. */
#define WRAPPER_CONFIG_MULTI_DRAW_EXT_EMULATION 1

/* Report the emulated extension to Direct3D translation layers (DXVK, vkd3d)
 * only.  The emulation cannot reproduce DrawIndex (gl_DrawID): it reads 0 for
 * every draw of the command, which a Vulkan-native renderer might use.
 * 0: every application sees the extension. */
#define WRAPPER_CONFIG_MULTI_DRAW_EXT_D3D_ONLY 0

/* maxMultiDrawCount reported while emulating (the Vulkan minimum is 1; real
 * drivers report 2048).  A larger command is split transparently, so the value
 * is only a hint to the application. */
#define WRAPPER_CONFIG_MULTI_DRAW_EXT_MAX_COUNT 2048u

/* Safety cap, always on: the most draws one vkCmdDrawMultiEXT may send (the
 * rest is dropped and logged). */
#define WRAPPER_CONFIG_MULTI_DRAW_EXT_MAX_SUBDRAWS (1u << 20)

/* ------------------------------------------------------------------------
 * Device memory (wrapper_device_memory.c)
 *
 * Host-visible memory is dma-buf only: the wrapper allocates from a dma-buf
 * heap, imports the buffer into the driver (VK_EXT_external_memory_dma_buf)
 * and maps the file descriptor itself.  Plain compile-time switches.
 * ---------------------------------------------------------------------- */

/* Which host-visible allocations the wrapper backs with a dma-buf.
 * 0: only on a device whose application enabled VK_EXT_map_memory_placed (the
 *    reason the wrapper has to own the CPU mapping); everything else goes to
 *    the driver untouched.
 * 1: every host-visible allocation of every device, whatever the application
 *    enabled.  Allocations with an import / export structure (swapchain
 *    images, shared resources) always stay with the driver. */
#define WRAPPER_CONFIG_DMABUF_ALL_HOST_VISIBLE 0

/* Keep the CPU mapping of an allocation after vkUnmapMemory and hand the same
 * mapping out at the next vkMapMemory.  Mapping a write-combined dma-buf again
 * makes the kernel fault every page in once more, which is what makes
 * map / write / unmap per frame slow.  Mappings the application placed itself
 * are always really unmapped.
 * 0: vkUnmapMemory unmaps. */
#define WRAPPER_CONFIG_DMABUF_KEEP_MAPPED 1

/* Back HOST_CACHED, non-HOST_COHERENT memory types with the cached "system"
 * heap, so the CPU can read it at normal speed.  The wrapper then performs the
 * CPU cache maintenance the Vulkan rules require (vkFlushMappedMemoryRanges /
 * vkInvalidateMappedMemoryRanges).
 * Every other host-visible type stays on the uncached heap, which needs no
 * maintenance.
 * 0: everything host-visible uses the uncached heap (slow CPU reads). */
#define WRAPPER_CONFIG_DMABUF_CACHED_HEAP 1

/* Also use the cached heap for HOST_CACHED | HOST_COHERENT types.  Only valid
 * when the GPU snoops the CPU caches (an I/O coherent SoC); on any other SoC the
 * application never calls a flush and the GPU reads stale data.
 * 0: those types stay on the uncached heap (always correct). */
#define WRAPPER_CONFIG_DMABUF_CACHED_HEAP_FOR_COHERENT 0

/* Log lines (level "info"): slow allocations, and a summary of allocation /
 * mapping / cache-maintenance counters and the time spent when the device is
 * destroyed. */
#define WRAPPER_CONFIG_MEMORY_DIAG_LOG 1

/* An allocation or import that takes longer than this many microseconds is
 * logged (when the diagnostics above are on). */
#define WRAPPER_CONFIG_MEMORY_SLOW_ALLOC_US 4000u

/* Central registry of all runtime environment-variable names used by this ZIP.
 * Source files reference these macros; edit names here if the external API ever
 * needs renaming. Values/default behavior are still handled at each call site. */
#define WRAPPER_ENV_BYPASS_SWAPCHAIN_PLACED "WRAPPER_BYPASS_SWAPCHAIN_PLACED"
#define WRAPPER_ENV_DEVICE_FAULT "WRAPPER_DEVICE_FAULT"
#define WRAPPER_ENV_DEVICE_ID "WRAPPER_DEVICE_ID"
#define WRAPPER_ENV_DEVICE_NAME "WRAPPER_DEVICE_NAME"
#define WRAPPER_ENV_DIAG "WRAPPER_DIAG"
#define WRAPPER_ENV_DIAG_APPID "WRAPPER_DIAG_APPID"
#define WRAPPER_ENV_DIAG_FILE "WRAPPER_DIAG_FILE"
#define WRAPPER_ENV_DISABLE_PLACED "WRAPPER_DISABLE_PLACED"
#define WRAPPER_ENV_DISABLE_PRESENT_WAIT "WRAPPER_DISABLE_PRESENT_WAIT"
#define WRAPPER_ENV_DRIVER_ID "WRAPPER_DRIVER_ID"
#define WRAPPER_ENV_EMULATE_HOST_QUERY_RESET "WRAPPER_EMULATE_HOST_QUERY_RESET"
#define WRAPPER_ENV_EMULATE_IMAGELESS_FRAMEBUFFER "WRAPPER_EMULATE_IMAGELESS_FRAMEBUFFER"
#define WRAPPER_ENV_EMULATE_VULKAN_1_3 "WRAPPER_EMULATE_VULKAN_1_3"
#define WRAPPER_ENV_ENGINE_NAME "WRAPPER_ENGINE_NAME"
#define WRAPPER_ENV_ENGINE_VK_VERSION "WRAPPER_ENGINE_VK_VERSION"
#define WRAPPER_ENV_EXTENSION_BLACKLIST "WRAPPER_EXTENSION_BLACKLIST"
#define WRAPPER_ENV_LAYER_PATH "WRAPPER_LAYER_PATH"
#define WRAPPER_ENV_LOG_FILE "WRAPPER_LOG_FILE"
#define WRAPPER_ENV_LOG_LEVEL "WRAPPER_LOG_LEVEL"
#define WRAPPER_ENV_NO_PATCH_OPCONSTCOMP "WRAPPER_NO_PATCH_OPCONSTCOMP"
#define WRAPPER_ENV_NO_REMOVE_CLIP_DISTANCE "WRAPPER_NO_REMOVE_CLIP_DISTANCE"
#define WRAPPER_ENV_SAFE_CREATE_DEVICE "WRAPPER_SAFE_CREATE_DEVICE"
#define WRAPPER_ENV_VENDOR_ID "WRAPPER_VENDOR_ID"
#define WRAPPER_ENV_VK_VERSION "WRAPPER_VK_VERSION"
#define WRAPPER_ENV_VMEM_MAX_SIZE "WRAPPER_VMEM_MAX_SIZE"

#endif /* WRAPPER_CONFIG_H */
