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

/* ------------------------------------------------------------------------
 * robustBufferAccess2 and robustImageAccess2 (VK_EXT_robustness2)
 *
 * Native first, like every feature: a driver that reports the bit is used as it
 * is. Nothing is reported that nothing backs.
 *
 * robustBufferAccess2 is emulated on top of the driver's robustBufferAccess (the
 * driver must have that one; the application has to enable it too, as the
 * specification demands). On the GPU this wrapper serves, a READ past the end of
 * a buffer already returns zero; a WRITE or an ATOMIC past the end of the
 * descriptor range does not, it lands in whatever follows the range. The
 * wrapper adds that missing strict half inside the shader: every store or
 * atomic to a storage buffer's trailing runtime array is wrapped in
 * "if (index < OpArrayLength)", and an atomic that is skipped yields zero
 * (wrapper_spirv_emu.cpp, wrapper_spv_guard_buffer_writes). Only shaders of an
 * application that enabled robustBufferAccess2 are touched.
 *
 * What the pass can not reach is left exactly as the application wrote it (the
 * first such shader is logged): stores to fixed-size members of a buffer block,
 * arrays of buffer descriptors, loop-header blocks, pointers that are not an
 * access chain on a variable, a 64-bit index. Uniform buffers, vertex buffers
 * and images keep what the driver does. D3D translation layers (DXVK, vkd3d)
 * declare structured and raw buffers as exactly the runtime array this covers.
 *
 *   WRAPPER_CONFIG_ROBUST_BUFFER_ACCESS2_EMULATION
 *       1: back robustBufferAccess2 when the driver lacks it and report it
 *       0: report only what the driver reports
 *   WRAPPER_CONFIG_ROBUST_BUFFER_ACCESS2_D3D_ONLY
 *       0: every application is offered it (default, like multiViewport)
 *       1: only DXVK and vkd3d
 *
 * robustImageAccess2 can not be rebuilt in the shader: the strict rules depend
 * on the image view's format (which components are missing, what alpha is read
 * outside), and a shader does not know it. What exists is the claim that was
 * always made for vkd3d, now only made on top of a driver that really has
 * robustImageAccess (out-of-range reads return zero there):
 *
 *   WRAPPER_CONFIG_ROBUST_IMAGE_ACCESS2_VKD3D_CLAIM
 *       1: report it to vkd3d when the driver has robustImageAccess
 *       0: never report it unless the driver has it
 *
 * Plain compile-time switches: edit the number, rebuild.
 * ---------------------------------------------------------------------- */
#define WRAPPER_CONFIG_ROBUST_BUFFER_ACCESS2_EMULATION 1
#define WRAPPER_CONFIG_ROBUST_BUFFER_ACCESS2_D3D_ONLY 0
#define WRAPPER_CONFIG_ROBUST_IMAGE_ACCESS2_VKD3D_CLAIM 1

/* multiDrawIndirect and VK_EXT_multi_draw have a real emulation too, the
 * multi-draw engine (wrapper_multidraw.c), and its switches below. */

/* ------------------------------------------------------------------------
 * Native or emulated? The driver is asked first, and its number decides.
 *
 * A feature bit alone does not make a driver "have" the feature: the limit
 * that gives it a meaning has to be big enough too. A driver whose number is
 * below the minimum here is treated as lacking the feature: the wrapper backs
 * it itself and reports its own (larger) limit; the log line of the physical
 * device says "not used as native" and why.
 *
 *   WRAPPER_CONFIG_NATIVE_MIN_DRAW_INDIRECT_COUNT   maxDrawIndirectCount
 *                                                   (multiDrawIndirect)
 *   WRAPPER_CONFIG_NATIVE_MIN_MULTI_DRAW_COUNT      maxMultiDrawCount
 *                                                   (VK_EXT_multi_draw)
 *   WRAPPER_CONFIG_NATIVE_MIN_VIEWPORTS             maxViewports
 *                                                   (multiViewport)
 *
 * 3 is the value asked for: one or two draws / viewports per call is not worth
 * using natively. 1 accepts every driver that reports the bit; 0 is not valid.
 * Vulkan 1.1 multiview (VK_KHR_multiview, view masks) is a different thing
 * and always the driver's own.
 *
 * Plain compile-time switches: edit the number, rebuild.
 * ---------------------------------------------------------------------- */
#define WRAPPER_CONFIG_NATIVE_MIN_DRAW_INDIRECT_COUNT 3u
#define WRAPPER_CONFIG_NATIVE_MIN_MULTI_DRAW_COUNT 3u
#define WRAPPER_CONFIG_NATIVE_MIN_VIEWPORTS 3u

/* ------------------------------------------------------------------------
 * Multi-draw engine (wrapper_multidraw.c)
 *
 * One engine and one set of switches for both ways of drawing many things
 * with one command:
 *   multiDrawIndirect   vkCmdDrawIndirect / vkCmdDrawIndexedIndirect
 *   VK_EXT_multi_draw   vkCmdDrawMultiEXT / vkCmdDrawMultiIndexedEXT
 * Native first: a driver that has the feature or the extension is used as it
 * is; the engine only backs what the driver lacks.
 *
 * "Has it" is decided from the driver's own numbers, not from the feature bit
 * alone (WRAPPER_CONFIG_NATIVE_MIN_* just below). A driver counts as having
 *   multiDrawIndirect   only when it reports the feature AND its
 *                       maxDrawIndirectCount is at least
 *                       WRAPPER_CONFIG_NATIVE_MIN_DRAW_INDIRECT_COUNT;
 *   VK_EXT_multi_draw   only when it has the extension, reports multiDraw AND
 *                       its maxMultiDrawCount is at least
 *                       WRAPPER_CONFIG_NATIVE_MIN_MULTI_DRAW_COUNT.
 * A feature bit that comes with "one or two draws per call" buys nothing, so
 * such a driver is treated as lacking it and the engine backs it (the log says
 * so).
 *
 * Plain compile-time switches: edit the number, rebuild. Nothing in this
 * section is read from the environment.
 * ---------------------------------------------------------------------- */

/* Master switch.
 * 1: when the driver has no multiDrawIndirect, the engine backs it and the
 *    wrapper reports it (feature and maxDrawIndirectCount) to the application;
 *    when the driver has no VK_EXT_multi_draw, the engine provides the
 *    extension (extension, multiDraw feature, maxMultiDrawCount).
 * 0: both are reported only when the driver has them, and the commands are
 *    forwarded untouched. */
#define WRAPPER_CONFIG_MULTI_DRAW_INDIRECT_EMULATION 1

/* Who is offered the emulated feature and extension.
 * 0: every application (vulkaninfo, vkcube, native Vulkan games, DXVK, vkd3d)
 *    sees multiDrawIndirect = true with maxDrawIndirectCount =
 *    WRAPPER_CONFIG_MULTIDRAW_ADVERTISED_MAX_COUNT, and VK_EXT_multi_draw.
 *    The engine cannot reproduce DrawIndex (gl_DrawID): a shader that reads it
 *    gets 0 for every draw of an emulated multi-draw (the log names such a
 *    shader once). Renderers that index per-draw data with gl_DrawID need 1.
 * 1: only Direct3D translation layers (DXVK, vkd3d) are offered them; other
 *    applications keep seeing "no multiDrawIndirect" and use their own
 *    single-draw path. */
#define WRAPPER_CONFIG_MULTIDRAW_D3D_ONLY 0

/* Check every multi-draw command before it reaches the driver and drop the
 * draws that could not be read safely:
 *   indirect commands   past the end of the indirect buffer, on a misaligned
 *                       address;
 *   VK_EXT_multi_draw   no entry array, an entry array whose address arithmetic
 *                       would wrap; entries that draw nothing are not sent when
 *                       the engine itself sends the entries.
 * 0: send the draws exactly as the application gave them. */
#define WRAPPER_CONFIG_MULTIDRAW_FIX_DRAWS 1

/* The driver has multiDrawIndirect (or VK_EXT_multi_draw) natively: split the
 * draws of a command that exceeds maxDrawIndirectCount (maxMultiDrawCount) into
 * the fewest legal native calls instead of one illegal call.
 * 0: native drivers get every command untouched. */
#define WRAPPER_CONFIG_MULTIDRAW_MERGE_NATIVE 1

/* Log lines (level "info"): first use of each command, each kind of fix once, a
 * shader that reads DrawIndex, and a summary when the device is destroyed. */
#define WRAPPER_CONFIG_MULTIDRAW_DIAG_LOG 1

/* maxDrawIndirectCount reported while emulating, and maxMultiDrawCount while
 * the engine stands in for VK_EXT_multi_draw. 65535 is the Vulkan minimum of
 * maxDrawIndirectCount for a driver that has the feature; it cannot be set
 * lower. */
#define WRAPPER_CONFIG_MULTIDRAW_ADVERTISED_MAX_COUNT 65535u

/* Safety cap, always on: the most draws one command, of either kind, may send
 * (the rest is dropped and logged). Must not be lower than the advertised
 * maximum. */
#define WRAPPER_CONFIG_MULTIDRAW_MAX_SUBDRAWS (1u << 20)

/* ------------------------------------------------------------------------
 * Multiple viewports (wrapper_emu.c)
 *
 * Native first, judged by the driver's numbers: a driver counts as having
 * multiViewport only when it reports the feature AND maxViewports is at least
 * WRAPPER_CONFIG_NATIVE_MIN_VIEWPORTS. Vulkan 1.1 multiview (VK_KHR_multiview,
 * view masks) is a different thing and is always the driver's own: nothing
 * here touches it.
 *
 * Plain compile-time switches: edit the number, rebuild.
 * ---------------------------------------------------------------------- */

/* The driver has no usable multiViewport (feature off, or maxViewports below
 * WRAPPER_CONFIG_NATIVE_MIN_VIEWPORTS).
 * 1: the wrapper reports multiViewport = true with
 *    maxViewports = WRAPPER_CONFIG_MULTIVIEWPORT_ADVERTISED_MAX and backs it
 *    by passing viewport 0 / scissor 0 to the driver: an application that
 *    sets up several viewports starts and renders with the first one, the
 *    others are dropped. What is NOT reproduced: a shader that writes
 *    ViewportIndex > 0 still lands in viewport 0.
 * 0: the driver's answer is reported unchanged. */
#define WRAPPER_CONFIG_MULTIVIEWPORT_EMULATION 1

/* 0: every application is offered the emulated multiViewport.
 * 1: only Direct3D translation layers (DXVK, vkd3d). */
#define WRAPPER_CONFIG_MULTIVIEWPORT_D3D_ONLY 0

/* maxViewports reported while emulating. 16 is the Vulkan minimum of a driver
 * that has the feature; it cannot be set lower. */
#define WRAPPER_CONFIG_MULTIVIEWPORT_ADVERTISED_MAX 16u

/* ------------------------------------------------------------------------
 * Pipeline rewrite (wrapper_emu.c, called from vkCreateGraphicsPipelines)
 *
 * Every emulation that lives in a pipeline (clip / cull distance, polygonMode
 * LINE / POINT, depthClamp, the viewport count) is carried out here.
 *
 * Plain compile-time switches: edit the number, rebuild.
 * ---------------------------------------------------------------------- */

/* 1: each pipeline is looked at before it goes to the driver and rewritten
 *    where an emulated feature is used.
 * 0: pipelines go to the driver exactly as the application described them
 *    (every pipeline emulation is then off, whatever the features report). */
#define WRAPPER_CONFIG_PIPELINE_REWRITE 1

/* 1: a rewritten pipeline the driver refuses is created again, exactly as the
 *    application described it (the application still gets a pipeline).
 * 0: the driver's refusal is returned as it is. */
#define WRAPPER_CONFIG_PIPELINE_REWRITE_RETRY 1

/* ------------------------------------------------------------------------
 * NIR path (wrapper_nir.c, written against Mesa 25.0)
 *
 * SPIR-V -> NIR -> patches -> SPIR-V 1.3 (wntv/) for vertex and fragment
 * shaders. A shader it can not express stays with the SPIR-V patcher. Patches
 * are applied during the pipeline rewrite, so WRAPPER_CONFIG_PIPELINE_REWRITE
 * has to be 1.
 *
 * Unlike most switches here these two are only the defaults: the environment
 * overrides them at run time (names in the registry below).
 * ---------------------------------------------------------------------- */

/* 0: off.
 * 1: shaders that need a clip / cull distance patch go through NIR.
 * 2: every vertex and fragment shader goes through NIR (test mode, to find
 *    what the translation itself breaks).
 * WRAPPER_NIR=0 | 1 | 2 | all overrides it. */
#define WRAPPER_CONFIG_NIR_MODE 2

/* Where to write SPIR-V in, NIR and SPIR-V out, "" = no dumps. The directory
 * must be writable by the application. A non-empty WRAPPER_NIR_DUMP overrides
 * it. */
#define WRAPPER_CONFIG_NIR_DUMP_DIR ""

/* ------------------------------------------------------------------------
 * textureCompressionBC
 *
 * Plain compile-time switch: edit the number, rebuild.
 * ---------------------------------------------------------------------- */

/* Who decides what textureCompressionBC reads.
 * 1: the wrapper, not the driver: every application sees
 *    textureCompressionBC = true, may enable it, and finds the value it
 *    enabled still set in its own structure after vkCreateDevice (the wrapper
 *    removes it from the call to the driver only, and puts the application's
 *    value back afterwards).
 *    THIS BUILD HAS NO BC DECODER. The BC image formats stay as the driver
 *    reports them (unsupported on Mali): vkGetPhysicalDeviceFormatProperties
 *    still says so, and a BC texture the application creates anyway is refused
 *    by the driver. The log says so once per device.
 * 0: the driver's own answer. */
#define WRAPPER_CONFIG_TEXTURE_COMPRESSION_BC_REPORT 1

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

/* Offer the application a device-local-only memory type next to the driver's
 * host-visible one.
 *
 * On Mali the driver's first memory type is DEVICE_LOCAL | HOST_VISIBLE |
 * HOST_COHERENT (one unified memory).  An application that asks for plain
 * DEVICE_LOCAL memory (DXVK and vkd3d do for every texture, render target and
 * static buffer) gets exactly that type, so each of those allocations used to
 * go the dma-buf way (heap allocation + import into the driver, from a few to
 * hundreds of milliseconds each, and the driver loses its dedicated-allocation
 * hint) although nothing would ever map them.
 * 1: that type is shown twice: first DEVICE_LOCAL only (the driver allocates it
 *    itself, at full speed), then with its real properties (the dma-buf one,
 *    for memory the application maps).  Later types move up by one index.
 *    Only where the wrapper backs host-visible memory at all (it provides
 *    VK_EXT_map_memory_placed).
 * 0: the application sees the driver's memory types unchanged. */
#define WRAPPER_CONFIG_MEMORY_SPLIT_DEVICE_LOCAL 1

/* Log lines (level "info"): slow allocations, and a summary of allocation /
 * mapping / cache-maintenance counters and the time spent when the device is
 * destroyed. */
#define WRAPPER_CONFIG_MEMORY_DIAG_LOG 1

/* ------------------------------------------------------------------------
 * Frame timing in the log
 * ---------------------------------------------------------------------- */

/* 1: with WRAPPER_LOG_LEVEL containing "info", one line per second says how
 *    many frames were presented and how long the calls an application waits in
 *    took, on average and at most: vkQueuePresentKHR, vkAcquireNextImageKHR,
 *    vkQueueSubmit / vkQueueSubmit2 and vkWaitForFences. It names the call that
 *    eats the frame time: a slow present is a copy through the CPU, a slow
 *    acquire is the display or the compositor, a slow submit is the driver, a
 *    slow fence wait is the GPU. Cost with logging off: one test of the log
 *    mask (an atomic load) per call, on calls that happen once per frame or
 *    per submit, never per draw.
 * 0: not built; present and acquire are then Mesa's own entry points, untouched. */
#define WRAPPER_CONFIG_FRAME_STATS_LOG 1

/* An allocation or import that takes longer than this many microseconds is
 * logged (when the diagnostics above are on). */
#define WRAPPER_CONFIG_MEMORY_SLOW_ALLOC_US 4000u

/* ------------------------------------------------------------------------
 * Which extensions an application is told about
 *
 * vkEnumerateInstanceExtensionProperties / vkEnumerateDeviceExtensionProperties
 * used to be Mesa's common code. When Mesa is built for Android (ANDROID_STRICT)
 * that code lists an extension only if it is on a built-in allow-list: every
 * VK_KHR_*, VK_KHX_*, VK_GOOGLE_* and VK_ANDROID_* name must have been approved
 * for the Android release the library was compiled for. In current Mesa sources
 * VK_KHR_maintenance5, VK_KHR_maintenance6, VK_KHR_load_store_op_none and
 * VK_KHR_calibrated_timestamps need API level 35, VK_KHR_zero_initialize_workgroup_memory
 * and VK_KHR_pipeline_library 31, and VK_KHR_pipeline_binary and VK_KHR_maintenance7
 * are not on the list at all (the tree this library is built in may differ; the
 * wrapper cannot see it). So an extension the driver really has, and that the
 * wrapper would have accepted at vkCreateDevice, never showed up in the list an
 * application reads (vulkaninfo, the probe, the requirement checks of DXVK and
 * vkd3d).
 *
 *   WRAPPER_CONFIG_EXT_LIST_FROM_SUPPORTED_TABLE
 *       1: both lists are built from the wrapper's own table: what the driver
 *          has, minus what the wrapper hides on purpose, plus what the wrapper
 *          provides itself. Nothing is listed that vkCreateDevice /
 *          vkCreateInstance would refuse, and nothing that works is left out.
 *       0: Mesa's enumeration with its Android allow-list (the old behaviour).
 *
 *   WRAPPER_CONFIG_EXT_REPORT_LOG
 *       1: with WRAPPER_LOG_LEVEL containing "info", one block of lines per
 *          physical device says how many extensions the driver has, how many
 *          are reported, and names every extension the driver has but the
 *          application is not told about (with the reason), and every one the
 *          wrapper provides on its own.
 *
 * Two old Mali workarounds hid extensions the driver has. They date from the
 * r44 / r51 drivers; the driver on this phone (r54) reports both natively. They
 * are off now, so the application sees what the driver reports; set a switch to
 * 1 to hide it again.
 *
 *   WRAPPER_CONFIG_MALI_HIDE_CALIBRATED_TIMESTAMPS
 *       1: VK_EXT_calibrated_timestamps is hidden when the driver has it.
 *          (VK_KHR_calibrated_timestamps, the same functionality, is reported
 *          as the driver reports it.)
 *   WRAPPER_CONFIG_MALI_HIDE_EDS_FOR_NON_D3D
 *       1: VK_EXT_extended_dynamic_state and VK_EXT_extended_dynamic_state2 are
 *          hidden from everything that is not DXVK or vkd3d (Zink, vkcube,
 *          vulkaninfo).
 *
 * An extension that misbehaves with one game can also be hidden at run time,
 * without a rebuild: WRAPPER_EXTENSION_BLACKLIST=VK_EXT_foo,VK_KHR_bar
 *
 * Plain compile-time switches: edit the number, rebuild.
 * ---------------------------------------------------------------------- */
#define WRAPPER_CONFIG_EXT_LIST_FROM_SUPPORTED_TABLE 1
#define WRAPPER_CONFIG_EXT_REPORT_LOG 1
#define WRAPPER_CONFIG_MALI_HIDE_CALIBRATED_TIMESTAMPS 0
#define WRAPPER_CONFIG_MALI_HIDE_EDS_FOR_NON_D3D 0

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
#define WRAPPER_ENV_NIR "WRAPPER_NIR"
#define WRAPPER_ENV_NIR_DUMP "WRAPPER_NIR_DUMP"
#define WRAPPER_ENV_NO_PATCH_OPCONSTCOMP "WRAPPER_NO_PATCH_OPCONSTCOMP"
#define WRAPPER_ENV_NO_REMOVE_CLIP_DISTANCE "WRAPPER_NO_REMOVE_CLIP_DISTANCE"
#define WRAPPER_ENV_SAFE_CREATE_DEVICE "WRAPPER_SAFE_CREATE_DEVICE"
#define WRAPPER_ENV_VENDOR_ID "WRAPPER_VENDOR_ID"
#define WRAPPER_ENV_VK_VERSION "WRAPPER_VK_VERSION"
#define WRAPPER_ENV_VMEM_MAX_SIZE "WRAPPER_VMEM_MAX_SIZE"

#endif /* WRAPPER_CONFIG_H */
