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
#define WRAPPER_ENV_DMAHEAP_CACHED "WRAPPER_DMAHEAP_CACHED"
#define WRAPPER_ENV_DRIVER_ID "WRAPPER_DRIVER_ID"
#define WRAPPER_ENV_EMULATE_HOST_QUERY_RESET "WRAPPER_EMULATE_HOST_QUERY_RESET"
#define WRAPPER_ENV_EMULATE_IMAGELESS_FRAMEBUFFER "WRAPPER_EMULATE_IMAGELESS_FRAMEBUFFER"
#define WRAPPER_ENV_EMULATE_PUSH_DESCRIPTOR "WRAPPER_EMULATE_PUSH_DESCRIPTOR"
#define WRAPPER_ENV_EMULATE_VULKAN_1_3 "WRAPPER_EMULATE_VULKAN_1_3"
#define WRAPPER_ENV_ENGINE_NAME "WRAPPER_ENGINE_NAME"
#define WRAPPER_ENV_ENGINE_VK_VERSION "WRAPPER_ENGINE_VK_VERSION"
#define WRAPPER_ENV_EXTENSION_BLACKLIST "WRAPPER_EXTENSION_BLACKLIST"
#define WRAPPER_ENV_LAYER_PATH "WRAPPER_LAYER_PATH"
#define WRAPPER_ENV_LOG_FILE "WRAPPER_LOG_FILE"
#define WRAPPER_ENV_LOG_LEVEL "WRAPPER_LOG_LEVEL"
#define WRAPPER_ENV_NO_PATCH_OPCONSTCOMP "WRAPPER_NO_PATCH_OPCONSTCOMP"
#define WRAPPER_ENV_NO_REMOVE_CLIP_DISTANCE "WRAPPER_NO_REMOVE_CLIP_DISTANCE"
#define WRAPPER_ENV_RESOURCE_TYPE "WRAPPER_RESOURCE_TYPE"
#define WRAPPER_ENV_SAFE_CREATE_DEVICE "WRAPPER_SAFE_CREATE_DEVICE"
#define WRAPPER_ENV_VENDOR_ID "WRAPPER_VENDOR_ID"
#define WRAPPER_ENV_VK_VERSION "WRAPPER_VK_VERSION"
#define WRAPPER_ENV_VMEM_MAX_SIZE "WRAPPER_VMEM_MAX_SIZE"

#endif /* WRAPPER_CONFIG_H */
