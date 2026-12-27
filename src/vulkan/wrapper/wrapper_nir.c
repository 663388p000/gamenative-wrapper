/*
 * NIR path of the wrapper (see wrapper_nir.h).
 *
 *   spirv_to_nir  ->  clean-up  ->  Vulkan descriptors to plain derefs,
 *   system values, locations  ->  patches  ->  lowering for wntv  ->
 *   allow-list check  ->  nir_to_spirv (wntv)
 *
 * Every step that meets something it can not express returns false, and the
 * caller keeps using the SPIR-V patcher: wntv stops the process on input it
 * does not know, so the check must be complete before it runs.
 */
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "compiler/glsl_types.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"
#include "nir.h"
#include "nir_builder.h"
#include "util/ralloc.h"

#include "nir_to_spirv.h"          /* wntv/ */
#include "wrapper_config.h"
#include "wrapper_log.h"
#include "wrapper_nir.h"

#define SPV_MAGIC         0x07230203u
#define SPV_OP_ENTRYPOINT 15
#define SPV_OP_FUNCTION   54

#define WNIR_REJECT(...) do {                                     \
   WRAPPER_LOG(info, "NIR path: " __VA_ARGS__);                   \
   return false;                                                  \
} while (0)

/* lowering flags of zink: what wntv can translate */
static const nir_shader_compiler_options wnir_options = {
   .lower_ffma16 = true,
   .lower_ffma32 = true,
   .lower_ffma64 = true,
   .lower_scmp = true,
   .lower_fdph = true,
   .lower_flrp32 = true,
   .lower_fsat = true,
   .lower_hadd = true,
   .lower_iadd_sat = true,
   .lower_fisnormal = true,
   .lower_extract_byte = true,
   .lower_extract_word = true,
   .lower_insert_byte = true,
   .lower_insert_word = true,
   .lower_ldexp = true,
   .lower_mul_high = true,
   .lower_uadd_carry = true,
   .lower_usub_borrow = true,
   .lower_uadd_sat = true,
   .lower_usub_sat = true,
   .lower_vector_cmp = true,
   .lower_mul_2x32_64 = true,
   .compact_arrays = true,
   .has_fsub = true,
   .has_isub = true,
   .support_16bit_alu = true,
   .max_unroll_iterations = 0,
};

void
wnir_init(struct wnir_device *d, bool demote_to_helper)
{
   const char *mode = getenv(WRAPPER_ENV_NIR);
   const char *dir = getenv(WRAPPER_ENV_NIR_DUMP);

   memset(d, 0, sizeof(*d));
   d->demote_to_helper = demote_to_helper;

   /* the build's defaults (wrapper_config.h), then the environment */
   int level = WRAPPER_CONFIG_NIR_MODE;
   if (mode && mode[0])
      level = !strcmp(mode, "all") ? 2 : atoi(mode);
   d->mode = level >= 2 ? WNIR_ALL : level == 1 ? WNIR_PATCHES : WNIR_OFF;

   if (!dir || !dir[0])
      dir = WRAPPER_CONFIG_NIR_DUMP_DIR;
   if (dir[0]) {
      if (mkdir(dir, 0755) != 0 && errno != EEXIST)
         WRAPPER_LOG(error, "NIR dump: cannot create %s: %s", dir, strerror(errno));
      else
         d->dump_dir = dir;
   }
   if (d->mode != WNIR_OFF || d->dump_dir) {
      glsl_type_singleton_init_or_ref();
      WRAPPER_LOG(info, "NIR path: %s%s%s",
                  d->mode == WNIR_ALL ? "all shaders" :
                  d->mode == WNIR_PATCHES ? "patched shaders" : "dump only",
                  d->dump_dir ? ", dumping to " : "", d->dump_dir ? d->dump_dir : "");
   }
}

void
wnir_finish(struct wnir_device *d)
{
   if (d->mode != WNIR_OFF || d->dump_dir)
      glsl_type_singleton_decref();
   d->mode = WNIR_OFF;
   d->dump_dir = NULL;
}

static uint64_t
hash_words(const uint32_t *code, size_t words)
{
   uint64_t h = 0xcbf29ce484222325ull;           /* FNV-1a */
   for (size_t i = 0; i < words; i++)
      h = (h ^ code[i]) * 0x100000001b3ull;
   return h;
}

static void
dump_file(const char *dir, uint64_t hash, const char *ext, const void *data, size_t size)
{
   char path[1024];
   snprintf(path, sizeof(path), "%s/%016" PRIx64 ".%s", dir, hash, ext);
   FILE *f = fopen(path, "wb");
   if (f) {
      fwrite(data, 1, size, f);
      fclose(f);
   }
}

static void
dump_nir(const char *dir, uint64_t hash, const char *ext, nir_shader *nir)
{
   char path[1024];
   snprintf(path, sizeof(path), "%s/%016" PRIx64 ".%s", dir, hash, ext);
   FILE *f = fopen(path, "w");
   if (f) {
      nir_print_shader(nir, f);
      fclose(f);
   }
}

/* ------------------------------------------------------------- front end */

static bool
stage_to_gl(VkShaderStageFlagBits stage, gl_shader_stage *out)
{
   switch (stage) {
   case VK_SHADER_STAGE_VERTEX_BIT:   *out = MESA_SHADER_VERTEX;    return true;
   case VK_SHADER_STAGE_FRAGMENT_BIT: *out = MESA_SHADER_FRAGMENT;  return true;
   default:
      /* tessellation / geometry / compute: nothing patches them yet */
      return false;
   }
}

static nir_shader *
translate(const uint32_t *code, size_t words, gl_shader_stage stage,
          const char *entry, const VkSpecializationInfo *spec)
{
   struct spirv_capabilities caps;
   memset(&caps, 1, sizeof(caps));    /* the app's module was made for this device */

   /* derefs are kept (no nir_lower_explicit_io): wntv needs them */
   const struct spirv_to_nir_options spirv_options = {
      .environment = NIR_SPIRV_VULKAN,
      .capabilities = &caps,
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
   };

   struct nir_spirv_specialization *entries = NULL;
   uint32_t count = spec ? spec->mapEntryCount : 0;
   if (count) {
      entries = calloc(count, sizeof(*entries));
      if (!entries)
         return NULL;
      for (uint32_t i = 0; i < count; i++) {
         const VkSpecializationMapEntry *e = &spec->pMapEntries[i];
         uint64_t v = 0;

         if (e->offset + e->size > spec->dataSize || e->size > 8)
            continue;
         memcpy(&v, (const uint8_t *)spec->pData + e->offset, e->size);
         entries[i].id = e->constantID;
         if (e->size == 8)
            entries[i].value.u64 = v;
         else
            entries[i].value.u32 = (uint32_t)v;
      }
   }

   nir_shader *nir = spirv_to_nir(code, words, entries, count, stage, entry,
                                  &spirv_options, &wnir_options);
   free(entries);
   return nir;
}

static void
cleanup(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);
   NIR_PASS(_, nir, nir_lower_var_copies);
}

/* ------------------------------------------------- Vulkan -> wntv shapes */

static nir_variable *
find_block(nir_shader *nir, nir_variable_mode mode, unsigned set, unsigned binding,
           const struct glsl_type *block)
{
   nir_foreach_variable_with_modes(var, nir, mode) {
      if (var->data.descriptor_set == set && var->data.binding == binding &&
          glsl_without_array(var->type) == block)
         return var;
   }
   return NULL;
}

/* deref_cast(load_vulkan_descriptor(resource_index)) -> deref_var chain */
static bool
lower_vulkan_descriptors(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *cast = nir_instr_as_deref(instr);
         if (cast->deref_type != nir_deref_type_cast ||
             !(cast->modes & (nir_var_mem_ubo | nir_var_mem_ssbo)))
            continue;

         nir_instr *src = cast->parent.ssa->parent_instr;
         if (src->type != nir_instr_type_intrinsic ||
             nir_instr_as_intrinsic(src)->intrinsic != nir_intrinsic_load_vulkan_descriptor)
            WNIR_REJECT("block pointer not from a descriptor (variable pointers?)");

         nir_intrinsic_instr *res =
            nir_src_as_intrinsic(nir_instr_as_intrinsic(src)->src[0]);
         nir_def *delta = NULL;
         b.cursor = nir_before_instr(&cast->instr);
         while (res && res->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
            delta = delta ? nir_iadd(&b, delta, res->src[1].ssa) : res->src[1].ssa;
            res = nir_src_as_intrinsic(res->src[0]);
         }
         if (!res || res->intrinsic != nir_intrinsic_vulkan_resource_index)
            WNIR_REJECT("unknown descriptor source");

         nir_variable *var = find_block(nir, cast->modes,
                                        nir_intrinsic_desc_set(res),
                                        nir_intrinsic_binding(res), cast->type);
         if (!var)
            WNIR_REJECT("no block variable for set %u binding %u",
                        nir_intrinsic_desc_set(res), nir_intrinsic_binding(res));

         nir_deref_instr *d = nir_build_deref_var(&b, var);
         if (glsl_type_is_array(var->type)) {
            nir_def *index = res->src[0].ssa;
            if (delta)
               index = nir_iadd(&b, index, delta);
            d = nir_build_deref_array(&b, d, index);
         }
         nir_def_rewrite_uses(&cast->def, &d->def);
         nir_instr_remove(&cast->instr);
      }
   }
   nir_metadata_preserve(impl, nir_metadata_control_flow);
   return true;
}

/* system value variables -> the intrinsics wntv emits as the same built-ins */
static bool
lower_sysvals(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_create(impl);

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic != nir_intrinsic_load_deref)
            continue;
         nir_deref_instr *deref = nir_src_as_deref(load->src[0]);
         if (!deref || !(deref->modes & nir_var_system_value))
            continue;
         if (deref->deref_type != nir_deref_type_var)
            WNIR_REJECT("indexed system value");

         nir_intrinsic_op op;
         switch (deref->var->data.location) {
         /* wntv writes load_instance_id as InstanceIndex: exactly this one */
         case SYSTEM_VALUE_INSTANCE_INDEX: op = nir_intrinsic_load_instance_id; break;
         default:
            op = nir_intrinsic_from_system_value(deref->var->data.location);
            break;
         }
         b.cursor = nir_before_instr(instr);
         nir_def *v = nir_load_system_value(&b, op, 0, load->def.num_components,
                                            load->def.bit_size);
         nir_def_rewrite_uses(&load->def, v);
         nir_instr_remove(instr);
      }
   }
   nir_metadata_preserve(impl, nir_metadata_control_flow);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_system_value, NULL);
   return true;
}

/* wntv takes Location from driver_location, and indexes its resource arrays
 * with it */
static bool
assign_locations(nir_shader *nir)
{
   const gl_shader_stage stage = nir->info.stage;
   unsigned samplers = 0, images = 0, textures = 0;

   nir_foreach_variable_with_modes(var, nir, nir_var_shader_in | nir_var_shader_out) {
      const bool in = var->data.mode == nir_var_shader_in;
      const int loc = var->data.location;

      if (stage == MESA_SHADER_VERTEX && in) {
         if (loc < VERT_ATTRIB_GENERIC0)
            WNIR_REJECT("vertex input %d", loc);
         var->data.driver_location = loc - VERT_ATTRIB_GENERIC0;
      } else if (stage == MESA_SHADER_FRAGMENT && !in) {
         var->data.driver_location = loc;
      } else if (var->data.patch) {
         WNIR_REJECT("patch varyings");
      } else if (loc >= VARYING_SLOT_VAR0) {
         var->data.driver_location = loc - VARYING_SLOT_VAR0;
      } else {
         switch (loc) {
         case VARYING_SLOT_POS: case VARYING_SLOT_PSIZ: case VARYING_SLOT_LAYER:
         case VARYING_SLOT_VIEWPORT: case VARYING_SLOT_PRIMITIVE_ID:
         case VARYING_SLOT_CLIP_DIST0: case VARYING_SLOT_CULL_DIST0:
            break;
         case VARYING_SLOT_FACE: case VARYING_SLOT_PNTC:
            if (stage == MESA_SHADER_FRAGMENT)
               break;
            FALLTHROUGH;
         default:
            WNIR_REJECT("built-in varying %d", loc);
         }
         var->data.driver_location = 0;
      }
   }

   nir_foreach_variable_with_modes(var, nir, nir_var_uniform | nir_var_image) {
      const struct glsl_type *t = glsl_without_array(var->type);
      const unsigned n = glsl_type_is_array(var->type) ? glsl_get_aoa_size(var->type) : 1;

      if (glsl_type_is_array(var->type) &&
          (n == 0 || glsl_type_is_array(glsl_get_array_element(var->type))))
         WNIR_REJECT("runtime or nested descriptor array");
      if (glsl_type_is_bare_sampler(t) || glsl_type_is_texture(t))
         var->data.driver_location = textures++;
      else if (glsl_type_is_sampler(t))
         var->data.driver_location = samplers++;
      else if (glsl_type_is_image(t))
         var->data.driver_location = images++;
      else
         WNIR_REJECT("uniform of another type");
      if (var->data.fb_fetch_output || glsl_get_sampler_dim(t) == GLSL_SAMPLER_DIM_SUBPASS ||
          glsl_get_sampler_dim(t) == GLSL_SAMPLER_DIM_SUBPASS_MS)
         WNIR_REJECT("input attachment");
   }
   if (samplers > 32 || images > 32 || textures > 128)
      WNIR_REJECT("too many descriptors");
   return true;
}

/* ---------------------------------------------------------------- patches */

static nir_variable *
find_io(nir_shader *nir, nir_variable_mode mode, int location)
{
   nir_foreach_variable_with_modes(var, nir, mode) {
      if (var->data.location == location)
         return var;
   }
   return NULL;
}

static void
make_varying(nir_variable *var, uint32_t location)
{
   var->data.location = VARYING_SLOT_VAR0 + location;
   var->data.driver_location = location;
   var->data.compact = false;
}

/* gl_ClipDistance leaves the built-in: a plain float[n] varying */
static bool
patch_clip_vs(nir_shader *nir, uint32_t location)
{
   nir_variable *var = find_io(nir, nir_var_shader_out, VARYING_SLOT_CLIP_DIST0);
   if (!var || !glsl_type_is_array(var->type))
      WNIR_REJECT("clip distance output not found");
   make_varying(var, location);
   nir->info.clip_distance_array_size = 0;
   return true;
}

/* gl_CullDistance -> private array, copied into vec4 outputs at the end (the
 * culling geometry shader reads exactly these types) */
static bool
patch_cull_vs(nir_shader *nir, uint32_t location)
{
   nir_variable *var = find_io(nir, nir_var_shader_out, VARYING_SLOT_CULL_DIST0);
   if (!var || !glsl_type_is_array(var->type))
      WNIR_REJECT("cull distance output not found");
   const unsigned count = glsl_get_length(var->type);
   if (count == 0 || count > 8)
      WNIR_REJECT("cull distance count %u", count);

   var->data.mode = nir_var_shader_temp;
   var->data.compact = false;
   nir_fixup_deref_modes(nir);

   nir_variable *out[2] = {0};
   const unsigned nvec = (count + 3) / 4;
   for (unsigned j = 0; j < nvec; j++) {
      out[j] = nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "wnir_cull");
      make_varying(out[j], location + j);
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_after_impl(impl));
   for (unsigned j = 0; j < nvec; j++) {
      nir_def *c[4];
      for (unsigned x = 0; x < 4; x++) {
         const unsigned i = j * 4 + x;
         c[x] = i < count
            ? nir_load_deref(&b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, var), i))
            : nir_imm_float(&b, 0.0f);
      }
      nir_store_deref(&b, nir_build_deref_var(&b, out[j]), nir_vec(&b, c, 4), 0xf);
   }
   nir_metadata_preserve(impl, nir_metadata_control_flow);
   nir->info.cull_distance_array_size = 0;
   return true;
}

/* the fragment shader drops what the clip distances would have clipped */
static bool
patch_clip_fs(nir_shader *nir, uint32_t location, uint32_t count)
{
   if (count == 0 || count > 8)
      WNIR_REJECT("clip distance count %u", count);

   nir_variable *var = find_io(nir, nir_var_shader_in, VARYING_SLOT_CLIP_DIST0);
   if (var) {
      if (!glsl_type_is_array(var->type) || glsl_get_length(var->type) != count)
         WNIR_REJECT("fragment reads another clip distance array");
   } else {
      var = nir_variable_create(nir, nir_var_shader_in,
                                glsl_array_type(glsl_float_type(), count, 0),
                                "wnir_clip");
      var->data.interpolation = INTERP_MODE_SMOOTH;
   }
   make_varying(var, location);

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_builder b = nir_builder_at(nir_before_impl(impl));
   nir_def *clipped = NULL;
   for (unsigned i = 0; i < count; i++) {
      nir_def *v = nir_load_deref(&b,
         nir_build_deref_array_imm(&b, nir_build_deref_var(&b, var), i));
      nir_def *neg = nir_flt(&b, v, nir_imm_float(&b, 0.0f));
      clipped = clipped ? nir_ior(&b, clipped, neg) : neg;
   }
   nir_push_if(&b, clipped);
   nir_terminate(&b);
   nir_pop_if(&b, NULL);
   nir_metadata_preserve(impl, nir_metadata_none);
   nir->info.clip_distance_array_size = 0;
   nir->info.fs.uses_discard = true;
   return true;
}

/* ------------------------------------------------------- lowering for wntv */

static void
lower_for_wntv(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_flrp, 16 | 32 | 64, false);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      /* lowers what wntv has no opcode for (wnir_options); `exact` is kept */
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
   } while (progress);

   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
}

/* ------------------------------------------------------------- allow-list */

static bool
alu_supported(nir_op op)
{
   switch (op) {
   case nir_op_mov: case nir_op_ineg: case nir_op_fneg:
   case nir_op_f2i8: case nir_op_f2u8: case nir_op_f2i16: case nir_op_f2u16:
   case nir_op_f2i32: case nir_op_f2u32: case nir_op_i2f16: case nir_op_i2f32:
   case nir_op_u2f16: case nir_op_u2f32: case nir_op_i2i8: case nir_op_i2i16:
   case nir_op_i2i32: case nir_op_u2u8: case nir_op_u2u16: case nir_op_u2u32:
   case nir_op_f2f16: case nir_op_f2f32: case nir_op_f2i64: case nir_op_f2u64:
   case nir_op_u2f64: case nir_op_i2f64: case nir_op_i2i64: case nir_op_u2u64:
   case nir_op_f2f64: case nir_op_bitfield_reverse: case nir_op_bit_count:
   case nir_op_f2f16_rtz: case nir_op_inot: case nir_op_b2i8: case nir_op_b2i16:
   case nir_op_b2i32: case nir_op_b2i64: case nir_op_b2f16: case nir_op_b2f32:
   case nir_op_b2f64: case nir_op_iabs: case nir_op_fabs: case nir_op_fsqrt:
   case nir_op_frsq: case nir_op_flog2: case nir_op_fexp2: case nir_op_ffract:
   case nir_op_ffloor: case nir_op_fceil: case nir_op_ftrunc:
   case nir_op_fround_even: case nir_op_fsign: case nir_op_isign:
   case nir_op_fsin: case nir_op_fcos: case nir_op_ufind_msb:
   case nir_op_find_lsb: case nir_op_ifind_msb: case nir_op_pack_half_2x16:
   case nir_op_unpack_half_2x16: case nir_op_frcp: case nir_op_iadd:
   case nir_op_isub: case nir_op_imul: case nir_op_idiv: case nir_op_udiv:
   case nir_op_umod: case nir_op_imod: case nir_op_irem: case nir_op_fadd:
   case nir_op_fsub: case nir_op_fmul: case nir_op_fdiv: case nir_op_fmod:
   case nir_op_ilt: case nir_op_ige: case nir_op_ult: case nir_op_uge:
   case nir_op_flt: case nir_op_fge: case nir_op_frem: case nir_op_iand:
   case nir_op_ior: case nir_op_ieq: case nir_op_ine: case nir_op_ixor:
   case nir_op_ishl: case nir_op_ishr: case nir_op_ushr: case nir_op_fmin:
   case nir_op_fmax: case nir_op_imin: case nir_op_imax: case nir_op_umin:
   case nir_op_umax: case nir_op_fpow: case nir_op_fdot2: case nir_op_fdot3:
   case nir_op_fdot4: case nir_op_fneu: case nir_op_feq: case nir_op_bcsel:
   case nir_op_pack_half_2x16_split: case nir_op_vec2: case nir_op_vec3:
   case nir_op_vec4: case nir_op_ubitfield_extract:
   case nir_op_ibitfield_extract: case nir_op_bitfield_insert:
   case nir_op_pack_32_4x8: case nir_op_pack_32_2x16: case nir_op_pack_64_2x32:
   case nir_op_pack_64_4x16: case nir_op_unpack_32_4x8:
   case nir_op_unpack_32_2x16: case nir_op_unpack_64_2x32:
   case nir_op_unpack_64_4x16: case nir_op_pack_32_2x16_split:
   case nir_op_pack_64_2x32_split: case nir_op_unpack_32_2x16_split_x:
   case nir_op_unpack_64_2x32_split_x: case nir_op_unpack_32_2x16_split_y:
   case nir_op_unpack_64_2x32_split_y:
      return true;
   default:
      return false;
   }
}

static bool
intrinsic_supported(const nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_deref:
   case nir_intrinsic_store_deref:
   case nir_intrinsic_load_front_face:
   case nir_intrinsic_load_view_index:
   case nir_intrinsic_load_base_instance:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_base_vertex:
   case nir_intrinsic_load_draw_id:
   case nir_intrinsic_load_vertex_id:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_sample_id:
   case nir_intrinsic_load_point_coord:
   case nir_intrinsic_load_sample_pos:
   case nir_intrinsic_load_sample_mask_in:
   case nir_intrinsic_load_helper_invocation:
   case nir_intrinsic_interp_deref_at_centroid:
   case nir_intrinsic_interp_deref_at_sample:
   case nir_intrinsic_interp_deref_at_offset:
   case nir_intrinsic_deref_atomic:
   case nir_intrinsic_deref_atomic_swap:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_terminate:
   case nir_intrinsic_demote:
   case nir_intrinsic_is_helper_invocation:
   case nir_intrinsic_ddx: case nir_intrinsic_ddy:
   case nir_intrinsic_ddx_fine: case nir_intrinsic_ddy_fine:
   case nir_intrinsic_ddx_coarse: case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_decl_reg:
   case nir_intrinsic_load_reg:
   case nir_intrinsic_store_reg:
      return true;
   default:
      return false;
   }
}

static bool
supported(const struct wnir_device *d, nir_shader *nir)
{
   if (nir->info.has_transform_feedback_varyings)
      WNIR_REJECT("transform feedback stays on the SPIR-V patcher");

   nir_foreach_variable_in_shader(var, nir) {
      if (!(var->data.mode & (nir_var_shader_in | nir_var_shader_out |
                              nir_var_mem_ubo | nir_var_mem_ssbo |
                              nir_var_mem_push_const | nir_var_uniform |
                              nir_var_image | nir_var_shader_temp)))
         WNIR_REJECT("variable mode 0x%x", var->data.mode);
   }

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         switch (instr->type) {
         case nir_instr_type_alu: {
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (!alu_supported(alu->op))
               WNIR_REJECT("ALU op %s", nir_op_infos[alu->op].name);
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (!intrinsic_supported(intr))
               WNIR_REJECT("intrinsic %s", nir_intrinsic_infos[intr->intrinsic].name);
            if (intr->intrinsic == nir_intrinsic_demote && !d->demote_to_helper)
               WNIR_REJECT("demote without the feature");
            break;
         }
         case nir_instr_type_deref: {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_var &&
                deref->deref_type != nir_deref_type_array &&
                deref->deref_type != nir_deref_type_struct)
               WNIR_REJECT("deref type %d", (int)deref->deref_type);
            if (deref->modes & (nir_var_mem_global | nir_var_mem_shared))
               WNIR_REJECT("global or shared memory");
            break;
         }
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            switch (tex->op) {
            case nir_texop_tex: case nir_texop_txb: case nir_texop_txl:
            case nir_texop_txd: case nir_texop_txf: case nir_texop_txf_ms:
            case nir_texop_txs: case nir_texop_lod: case nir_texop_tg4:
            case nir_texop_texture_samples: case nir_texop_query_levels:
               break;
            default:
               WNIR_REJECT("texture op %d", (int)tex->op);
            }
            if (tex->is_sparse)
               WNIR_REJECT("sparse texture");
            for (unsigned i = 0; i < tex->num_srcs; i++) {
               switch (tex->src[i].src_type) {
               case nir_tex_src_texture_deref: case nir_tex_src_sampler_deref:
               case nir_tex_src_coord: case nir_tex_src_projector:
               case nir_tex_src_offset: case nir_tex_src_bias:
               case nir_tex_src_min_lod: case nir_tex_src_lod:
               case nir_tex_src_ms_index: case nir_tex_src_comparator:
               case nir_tex_src_ddx: case nir_tex_src_ddy:
                  break;
               default:
                  WNIR_REJECT("texture source %d", (int)tex->src[i].src_type);
               }
            }
            break;
         }
         case nir_instr_type_jump: {
            const nir_jump_type t = nir_instr_as_jump(instr)->type;
            if (t != nir_jump_break && t != nir_jump_continue)
               WNIR_REJECT("jump");
            break;
         }
         case nir_instr_type_load_const:
         case nir_instr_type_undef:
         case nir_instr_type_phi:
            break;
         default:
            WNIR_REJECT("instruction type %d", (int)instr->type);
         }
      }
   }
   return true;
}

/* ------------------------------------------------------- float controls */

/*
 * wntv declares only the denorm modes, and only when zink asks: copy the
 * application's float-controls execution modes (DXVK sets
 * SignedZeroInfNanPreserve) with their capabilities and extension from the
 * input module to the output, as words.
 */
#define SPV_OP_CAPABILITY     17
#define SPV_OP_EXTENSION      10
#define SPV_OP_EXECUTION_MODE 16

static bool
copy_float_controls(const uint32_t *in, size_t in_words, const char *entry,
                    uint32_t **out, size_t *out_words)
{
   uint32_t entry_id = 0, modes[8][3], nmodes = 0, caps = 0;
   const uint32_t *o = *out;

   for (size_t i = 5; i < in_words;) {
      const uint32_t op = in[i] & 0xffff, len = in[i] >> 16;

      if (!len || i + len > in_words || op == SPV_OP_FUNCTION)
         break;
      if (op == SPV_OP_ENTRYPOINT && len >= 4 &&
          !strncmp((const char *)&in[i + 3], entry, (len - 3) * 4))
         entry_id = in[i + 2];
      if (op == SPV_OP_EXECUTION_MODE && len == 4 && in[i + 1] == entry_id &&
          in[i + 2] >= 4459 && in[i + 2] <= 4463 && nmodes < 8) {
         modes[nmodes][0] = in[i + 2];
         modes[nmodes][1] = in[i + 3];
         caps |= 1u << (in[i + 2] - 4459);
         nmodes++;
      }
      i += len;
   }
   if (!nmodes)
      return true;

   static const char ext[] = "SPV_KHR_float_controls";
   const size_t ext_words = 1 + (sizeof(ext) + 3) / 4;
   uint32_t *w = calloc(*out_words + 2 * 5 + ext_words + 4 * 8, 4);
   uint32_t out_entry = 0;
   size_t n = 0, i = 5;
   if (!w)
      return false;

   memcpy(w, o, 5 * 4);
   n = 5;
   for (unsigned c = 0; c < 5; c++) {        /* capabilities 4464 .. 4468 */
      if (caps & (1u << c)) {
         w[n++] = SPV_OP_CAPABILITY | (2 << 16);
         w[n++] = 4464 + c;
      }
   }
   while (i < *out_words && (o[i] & 0xffff) == SPV_OP_CAPABILITY) {
      memcpy(&w[n], &o[i], (o[i] >> 16) * 4);
      n += o[i] >> 16;
      i += o[i] >> 16;
   }
   w[n++] = SPV_OP_EXTENSION | ((uint32_t)ext_words << 16);
   memcpy(&w[n], ext, sizeof(ext));
   n += ext_words - 1;

   /* up to the end of the entry points, then the modes */
   bool done = false;
   while (i < *out_words) {
      const uint32_t op = o[i] & 0xffff, len = o[i] >> 16;

      if (!len || i + len > *out_words)
         break;
      if (op == SPV_OP_ENTRYPOINT && len >= 4)
         out_entry = o[i + 2];
      else if (!done && out_entry) {
         for (uint32_t m = 0; m < nmodes; m++) {
            w[n++] = SPV_OP_EXECUTION_MODE | (4 << 16);
            w[n++] = out_entry;
            w[n++] = modes[m][0];
            w[n++] = modes[m][1];
         }
         done = true;
      }
      memcpy(&w[n], &o[i], len * 4);
      n += len;
      i += len;
   }
   free(*out);
   *out = w;
   *out_words = n;
   return done;
}

/* --------------------------------------------------------------- entry */

bool
wnir_transform(const struct wnir_device *d, const uint32_t *code, size_t size_bytes,
               VkShaderStageFlagBits stage, const char *entry,
               const VkSpecializationInfo *spec, const struct wnir_patch *patch,
               uint32_t **out, size_t *out_size_bytes)
{
   const size_t words = size_bytes / 4;
   gl_shader_stage gl_stage;

   if (d->mode == WNIR_OFF || !code || !entry || words < 5 || code[0] != SPV_MAGIC ||
       !stage_to_gl(stage, &gl_stage))
      return false;

   const uint64_t hash = d->dump_dir ? hash_words(code, words) : 0;
   nir_shader *nir = translate(code, words, gl_stage, entry, spec);
   if (!nir)
      WNIR_REJECT("spirv_to_nir failed");

   bool ok = false;
   uint32_t *result = NULL;

   cleanup(nir);
   if (lower_vulkan_descriptors(nir) && lower_sysvals(nir) && assign_locations(nir) &&
       (!patch->clip_vs || patch_clip_vs(nir, patch->location)) &&
       (!patch->cull_vs || patch_cull_vs(nir, patch->location)) &&
       (!patch->clip_fs || patch_clip_fs(nir, patch->location, patch->clip_count))) {
      lower_for_wntv(nir);
      if (d->dump_dir)
         dump_nir(d->dump_dir, hash, gl_stage == MESA_SHADER_VERTEX ? "vs.patched.nir"
                                                                    : "fs.patched.nir",
                  nir);
      if (supported(d, nir)) {
         /* as zink does before wntv */
         NIR_PASS(_, nir, nir_convert_from_ssa, true);
         nir_index_ssa_defs(nir_shader_get_entrypoint(nir));

         struct zink_shader_info sinfo = {0};
         sinfo.bindless_set_idx = ~0u;
         struct zink_screen screen = {0};
         screen.spirv_version = 0x10300;        /* 1.6 modules crash some Mali */
         screen.info.have_EXT_shader_demote_to_helper_invocation = d->demote_to_helper;

         struct spirv_shader *spv = nir_to_spirv(nir, &sinfo, &screen);
         if (spv) {
            result = malloc(spv->num_words * 4);
            if (result) {
               memcpy(result, spv->words, spv->num_words * 4);
               size_t n = spv->num_words;
               if (copy_float_controls(code, words, entry, &result, &n)) {
                  *out = result;
                  *out_size_bytes = n * 4;
                  ok = true;
                  if (d->dump_dir)
                     dump_file(d->dump_dir, hash, gl_stage == MESA_SHADER_VERTEX
                               ? "vs.out.spv" : "fs.out.spv", result, n * 4);
               } else {
                  free(result);
               }
            }
            spirv_shader_delete(spv);
         }
      }
   }
   ralloc_free(nir);
   return ok;
}

void
wnir_dump_module(const struct wnir_device *d, const uint32_t *code, size_t size_bytes)
{
   const size_t words = size_bytes / 4;

   if (!d->dump_dir || !code || words < 5 || code[0] != SPV_MAGIC)
      return;

   const uint64_t hash = hash_words(code, words);
   dump_file(d->dump_dir, hash, "spv", code, words * 4);

   for (size_t i = 5; i < words;) {
      const uint32_t op = code[i] & 0xffff, len = code[i] >> 16;

      if (len == 0 || i + len > words || op == SPV_OP_FUNCTION)
         break;
      if (op == SPV_OP_ENTRYPOINT && len >= 4) {
         const char *name = (const char *)&code[i + 3];
         static const struct { gl_shader_stage s; const char *ext; } models[] = {
            { MESA_SHADER_VERTEX, "vs.nir" }, { MESA_SHADER_TESS_CTRL, "tcs.nir" },
            { MESA_SHADER_TESS_EVAL, "tes.nir" }, { MESA_SHADER_GEOMETRY, "gs.nir" },
            { MESA_SHADER_FRAGMENT, "fs.nir" }, { MESA_SHADER_COMPUTE, "cs.nir" },
         };
         if (code[i + 1] < 6 && memchr(name, 0, (size_t)(len - 3) * 4)) {
            nir_shader *nir = translate(code, words, models[code[i + 1]].s, name, NULL);
            if (nir) {
               cleanup(nir);
               dump_nir(d->dump_dir, hash, models[code[i + 1]].ext, nir);
               ralloc_free(nir);
            } else {
               WRAPPER_LOG(error, "spirv_to_nir failed: %016" PRIx64 " \"%s\"", hash, name);
            }
         }
      }
      i += len;
   }
}
