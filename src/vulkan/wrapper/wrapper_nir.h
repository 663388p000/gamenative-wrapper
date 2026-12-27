/*
 * NIR path of the wrapper: SPIR-V -> NIR (Mesa spirv_to_nir) -> patches ->
 * SPIR-V (wntv, a fork of zink's translator). Written against Mesa 25.0.
 *
 *   WRAPPER_NIR=1         patch the shaders that need an emulation through NIR
 *                         (anything it can not handle falls back to the SPIR-V
 *                         patcher of wrapper_spirv_emu.cpp)
 *   WRAPPER_NIR=all       send every shader module through NIR (test mode: it
 *                         exercises the translator on all of a game's shaders)
 *   WRAPPER_NIR_DUMP=dir  write SPIR-V in, NIR and SPIR-V out to dir
 */
#ifndef WRAPPER_NIR_H
#define WRAPPER_NIR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <vulkan/vulkan_core.h>

enum wnir_mode { WNIR_OFF, WNIR_PATCHES, WNIR_ALL };

struct wnir_device {
   enum wnir_mode mode;
   const char *dump_dir;          /* NULL: no dumps */
   bool demote_to_helper;         /* the device has demote-to-helper */
};

/* reads the environment; holds the glsl type singleton when on */
void wnir_init(struct wnir_device *d, bool demote_to_helper);
void wnir_finish(struct wnir_device *d);

/* what to change; all false: only translate (the round trip itself) */
struct wnir_patch {
   bool clip_vs;                  /* gl_ClipDistance -> float[n] at `location` */
   bool cull_vs;                  /* gl_CullDistance -> vec4(s) at `location`  */
   bool clip_fs;                  /* discard where one of float[n] is < 0      */
   uint32_t location;
   uint32_t clip_count;           /* clip_fs */
};

/* *out is malloc'ed SPIR-V 1.3 with the entry point "main" and the spec
 * constants of `spec` folded in. false: this shader can't go through NIR. */
bool wnir_transform(const struct wnir_device *d, const uint32_t *code,
                    size_t size_bytes, VkShaderStageFlagBits stage,
                    const char *entry, const VkSpecializationInfo *spec,
                    const struct wnir_patch *patch, uint32_t **out,
                    size_t *out_size_bytes);

/* inspection: every entry point of a module, to d->dump_dir */
void wnir_dump_module(const struct wnir_device *d, const uint32_t *code,
                      size_t size_bytes);

#endif
