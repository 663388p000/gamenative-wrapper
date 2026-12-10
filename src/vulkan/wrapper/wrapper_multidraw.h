/*
 * Multi-draw engine: multiDrawIndirect on GPUs that do not have it.
 * Design notes and the implementation are in wrapper_multidraw.c; the switches
 * are in wrapper_config.h.
 *
 * The two commands the engine owns, wrapper_CmdDrawIndirect() and
 * wrapper_CmdDrawIndexedIndirect(), are declared in wrapper_private.h because
 * the generated trampolines call them; so are the two VK_EXT_multi_draw
 * commands that live in the same file.
 */
#ifndef WRAPPER_MULTIDRAW_H
#define WRAPPER_MULTIDRAW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct wrapper_device;
struct wrapper_physical_device;

/* Should the engine back multiDrawIndirect on this physical device? Policy only
 * (wrapper_config.h switches and the kind of application); the caller has
 * already established that the driver does not have the feature. */
bool
wrapper_multidraw_wanted(const struct wrapper_physical_device *pdevice);

/* Should the wrapper stand in for VK_EXT_multi_draw on this physical device?
 * Policy only (wrapper_config.h switches and the kind of application); the
 * caller has already established that the driver does not have the extension.
 * The commands themselves, wrapper_CmdDrawMultiEXT() and
 * wrapper_CmdDrawMultiIndexedEXT(), are declared in wrapper_private.h; they
 * forward to the driver whenever it has the extension. */
bool
wrapper_multidraw_ext_wanted(const struct wrapper_physical_device *pdevice);

/* Every shader module the application creates passes through here (the
 * original SPIR-V, before any workaround) so the engine can tell when a shader
 * reads DrawIndex, the one thing the emulation cannot reproduce. */
void
wrapper_multidraw_note_shader(const struct wrapper_device *device,
                              const uint32_t *code, size_t size_bytes);

/* vkDestroyDevice: prints the engine's counters. */
void
wrapper_multidraw_finish_device(const struct wrapper_device *device);

#endif /* WRAPPER_MULTIDRAW_H */
