/*
 * SPIR-V analysis / lowering used by the feature emulation layer
 * (wrapper_emu.c). Pure functions on SPIR-V words, no Vulkan dependency, so
 * they can be unit tested on a desktop.
 *
 * Every lowering is "all or nothing": on any construct it does not fully
 * understand it returns false and the caller keeps the original shader.
 */
#ifndef WRAPPER_SPIRV_EMU_H
#define WRAPPER_SPIRV_EMU_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* SPIR-V execution models */
#define WSPV_VERTEX    0
#define WSPV_GEOMETRY  3
#define WSPV_FRAGMENT  4

#define WSPV_SLOTS_UNKNOWN 0xffffffffu

struct wrapper_spv_stage_info {
   bool found;               /* entry point (model + name) exists                */
   /* A distance counts only when a function body touches it: the default
    * gl_PerVertex block of glslang declares ClipDistance / CullDistance in
    * every vertex shader, whether it is written or not. */
   bool has_clip;            /* VS: writes ClipDistance, FS: reads it            */
   uint32_t clip_count;      /* size of the ClipDistance array                   */
   bool clip_unknown;        /* ClipDistance exists but has an unsupported type  */
   bool has_cull;            /* writes CullDistance                              */
   uint32_t cull_count;      /* size of the CullDistance array                   */
   bool cull_unknown;        /* CullDistance exists but has an unsupported type  */
   bool has_viewport_index;  /* writes ViewportIndex                             */
   bool has_layer;           /* writes Layer                                     */
   bool xfb;                 /* VS: the entry point has the Xfb execution mode   */
   /* first user location after every non-builtin Output (VS) / Input (FS)
    * variable of the entry point, WSPV_SLOTS_UNKNOWN if it can't be computed. */
   uint32_t slots_end;
};

/* Returns false only for malformed modules. info->found tells whether the
 * requested entry point exists. */
bool wrapper_spv_analyze(const uint32_t *code, size_t size_bytes,
                         uint32_t exec_model, const char *entry,
                         struct wrapper_spv_stage_info *info);

/*
 * Vertex shader: moves gl_ClipDistance[] out of the builtin block into a plain
 * float[N] output at `location` (smooth interpolation) and drops the
 * ClipDistance capability. On success *out is a malloc'ed copy of the new
 * module (free with wrapper_spv_free).
 *
 * location == WSPV_LOCATION_NONE: the distances are not exported at all, the
 * stores go to a private variable (the planes are ignored). For a pipeline
 * where the clipping can't be reproduced exactly: the driver never sees the
 * capability it can not compile.
 */
#define WSPV_LOCATION_NONE 0xffffffffu

bool wrapper_spv_lower_clip_vs(const uint32_t *code, size_t size_bytes,
                               const char *entry, uint32_t location,
                               uint32_t **out, size_t *out_size_bytes);

/* Same for gl_CullDistance[] (used by the geometry-shader cull emulation). */
bool wrapper_spv_lower_cull_vs(const uint32_t *code, size_t size_bytes,
                               const char *entry, uint32_t location,
                               uint32_t **out, size_t *out_size_bytes);

/*
 * Fragment shader: adds a float[count] input at `location` and discards the
 * invocation when any element is negative (that is exactly what clipping
 * against the planes does to a fragment). A ClipDistance input the shader
 * reads itself is redirected to the same varying.
 */
bool wrapper_spv_lower_clip_fs(const uint32_t *code, size_t size_bytes,
                               const char *entry, uint32_t count,
                               uint32_t location,
                               uint32_t **out, size_t *out_size_bytes);

/*
 * Pass-through geometry shader built from the vertex shader's output
 * interface. It copies Position (PointSize), every Location varying and,
 * when the fragment shader reads it, the primitive id of each input vertex
 * and, depending on out_mode:
 *   WSPV_GS_PASS    emits the primitive unchanged (cull-distance emulation)
 *   WSPV_GS_WIRE    triangle -> closed line strip     (polygonMode LINE)
 *   WSPV_GS_POINTS  triangle -> its three corners     (polygonMode POINT)
 * With cull_location set it first drops the primitive when, for one plane of
 * the cull vec4 varying(s) at that location (written by
 * wrapper_spv_export_cull_vs), every vertex is negative -- gl_CullDistance.
 * Refuses (false) anything it can not forward exactly: struct varyings,
 * Layer / ViewportIndex builtins, a ClipDistance / CullDistance the vertex
 * shader still writes. (Distances it merely declares -- glslang's default
 * gl_PerVertex does -- are not in the way.)
 */
#define WSPV_GS_PASS    0
#define WSPV_GS_WIRE    1
#define WSPV_GS_POINTS  2
#define WSPV_GS_NO_CULL 0xffffffffu

/* face_cull: the same bits as VkCullModeFlags */
#define WSPV_FACE_CULL_NONE  0
#define WSPV_FACE_CULL_FRONT 1
#define WSPV_FACE_CULL_BACK  2
#define WSPV_FACE_CULL_BOTH  3

struct wrapper_spv_gs_params {
   uint32_t in_prim;            /* 1 points, 2 lines, 3 triangles               */
   /* Transform feedback forwarding (out_mode must be PASS, no culling): the
    * vertex shader's XFB decorations move to the geometry shader's outputs, so
    * the capture order is the geometry shader's emission order (the Vulkan
    * order for strips and fans). The vertex shader must be run through
    * wrapper_spv_strip_xfb_vs() afterwards. */
   bool xfb;
   bool adjacency;              /* in_prim 3 only: triangles_adjacency input    */
   uint32_t out_mode;           /* WSPV_GS_*; WIRE/POINTS need in_prim == 3     */
   uint32_t cull_location;      /* WSPV_GS_NO_CULL if there is nothing to cull  */
   uint32_t cull_count;

   /*
    * WIRE / POINTS only: the triangle's face culling (a driver culls triangles
    * it rasterizes, not the lines / points made from them). Ignored for PASS.
    *   face_cull  WSPV_FACE_CULL_*
    *   front_cw   frontFace is VK_FRONT_FACE_CLOCKWISE
    *   flip_y     the viewport has a negative height (turns the facing over)
    */
   uint32_t face_cull;
   bool front_cw;
   bool flip_y;

   bool forward_primitive_id;   /* the fragment shader reads gl_PrimitiveID     */

   /* Features enabled on the logical device, not merely supported. */
   bool shader_int16;
   bool shader_int64;
   bool shader_float16;
   bool shader_float64;
   bool storage_input_output16;

   bool forward_point_size;     /* the device can write PointSize from a GS     */
};

/* The vertex shader of a transform feedback pipeline whose capture moved to a
 * generated geometry shader: no Xfb execution mode, no XFB decorations on its
 * outputs, no TransformFeedback capability. */
bool wrapper_spv_strip_xfb_vs(const uint32_t *code, size_t size_bytes,
                              const char *entry, uint32_t **out,
                              size_t *out_size_bytes);

/* gl_CullDistance for the culling geometry shader: the vertex shader writes it
 * to a private array and exports it as vec4 varyings at `location`,
 * location + 1 (count <= 4: one vec4), filled right before every return of the
 * entry point. wrapper_spv_lower_cull_vs() instead exports the float[N] array
 * itself (kept for transform feedback captures). */
bool wrapper_spv_export_cull_vs(const uint32_t *code, size_t size_bytes,
                                const char *entry, uint32_t location,
                                uint32_t **out, size_t *out_size_bytes);

/* The multiViewport emulation's module for draw pass `pass` (model: a
 * WSPV_* execution model). false: the stage does not write (fragment: read)
 * gl_ViewportIndex, or it can't be transformed. */
bool wrapper_spv_viewport_pass(const uint32_t *code, size_t size_bytes, uint32_t model,
                               const char *entry, uint32_t pass, uint32_t **out,
                               size_t *out_size_bytes);

bool wrapper_spv_make_gs(const uint32_t *code, size_t size_bytes,
                         const char *vs_entry,
                         const struct wrapper_spv_gs_params *params,
                         uint32_t **out, size_t *out_size_bytes);

/* One cheap pass over capabilities and entry points. */
#define WSPV_SCAN_VERTEX            (1u << 0)
#define WSPV_SCAN_FRAGMENT          (1u << 1)
#define WSPV_SCAN_GEOMETRY          (1u << 2)
#define WSPV_SCAN_TESS              (1u << 3)
#define WSPV_SCAN_COMPUTE           (1u << 4)
#define WSPV_SCAN_VIEWPORT_LAYER_EXT (1u << 5)  /* ShaderViewportIndexLayerEXT */
#define WSPV_SCAN_MULTI_VIEWPORT    (1u << 6)   /* MultiViewport               */
#define WSPV_SCAN_CLIP_DISTANCE     (1u << 7)   /* ClipDistance capability     */
#define WSPV_SCAN_CULL_DISTANCE     (1u << 8)   /* CullDistance capability     */
#define WSPV_SCAN_CLIP_BUILTIN      (1u << 9)   /* ClipDistance decoration     */
#define WSPV_SCAN_CULL_BUILTIN      (1u << 10)  /* CullDistance decoration     */
#define WSPV_SCAN_STORAGE_BUFFER    (1u << 11)  /* declares a storage buffer   */
#define WSPV_SCAN_PRIMITIVE_ID      (1u << 12)  /* PrimitiveId decoration      */
uint32_t wrapper_spv_scan(const uint32_t *code, size_t size_bytes);

/* ShaderViewportIndexLayerEXT (+ its extension) -> ShaderViewportIndex /
 * ShaderLayer, the Vulkan 1.2 core form of the same thing. */
bool wrapper_spv_translate_viewport_layer(const uint32_t *code, size_t size_bytes,
                                          uint32_t **out, size_t *out_size_bytes);

/* Geometry shader writing gl_ViewportIndex on a device without multiViewport:
 * the output becomes a private variable (viewport 0 is used). `entry` NULL =
 * every geometry entry point of the module. */
bool wrapper_spv_strip_viewport_index_gs(const uint32_t *code, size_t size_bytes,
                                         const char *entry,
                                         uint32_t **out, size_t *out_size_bytes);

/*
 * robustBufferAccess2 for storage buffers, on top of the driver's
 * robustBufferAccess (which already returns zero for a read past the end of a
 * buffer). A store or an atomic whose index into the buffer's trailing runtime
 * array lies at or beyond the array length (OpArrayLength) is skipped; an
 * atomic then yields zero. Writes this can not express exactly (fixed-size
 * members, arrays of descriptors, loop headers, ...) are left as they are and
 * counted in `skipped`.
 *
 * Returns true only when a new module was produced (at least one write was
 * guarded); false = keep the original (nothing to guard, or malformed).
 * `stats` (optional) is filled either way.
 */
struct wrapper_spv_guard_stats {
   uint32_t stores;    /* OpStore guarded                                   */
   uint32_t atomics;   /* atomics guarded (OpAtomicLoad/Store included)     */
   uint32_t skipped;   /* writes to a storage buffer left unguarded         */
};

bool wrapper_spv_guard_buffer_writes(const uint32_t *code, size_t size_bytes,
                                     uint32_t **out, size_t *out_size_bytes,
                                     struct wrapper_spv_guard_stats *stats);

void wrapper_spv_free(uint32_t *p);

#ifdef __cplusplus
}
#endif

#endif
