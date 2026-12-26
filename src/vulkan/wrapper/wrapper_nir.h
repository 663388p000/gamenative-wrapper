/*
 * NIR front end of the wrapper, phase 0: SPIR-V -> NIR for inspection.
 *
 * Off unless WRAPPER_NIR_DUMP=<directory>. Every shader module the application
 * creates is translated with Mesa's spirv_to_nir, cleaned up and written to
 * the directory next to its SPIR-V. Nothing that reaches the driver changes:
 * the pipeline is still built from the application's SPIR-V (and from the
 * SPIR-V patcher of wrapper_spirv_emu.cpp where a feature is emulated).
 */
#ifndef WRAPPER_NIR_H
#define WRAPPER_NIR_H

#include <stddef.h>
#include <stdint.h>

/* The dump directory, or NULL when the NIR front end is off. A non-NULL
 * return holds a reference on the glsl type singleton. */
const char *wrapper_nir_init(void);
void wrapper_nir_finish(const char *dump_dir);

/* All entry points of one shader module. Failures are only logged. */
void wrapper_nir_dump_module(const char *dump_dir, const uint32_t *code,
                             size_t size_bytes);

#endif
