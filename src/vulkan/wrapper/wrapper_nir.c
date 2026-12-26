/*
 * NIR front end of the wrapper, phase 0: SPIR-V -> NIR for inspection.
 * See wrapper_nir.h. Written against Mesa 25.0.
 */
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "compiler/glsl_types.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/spirv/spirv_info.h"
#include "nir.h"
#include "util/ralloc.h"

#include "wrapper_log.h"
#include "wrapper_nir.h"

#define SPV_MAGIC         0x07230203u
#define SPV_OP_ENTRYPOINT 15
#define SPV_OP_FUNCTION   54

const char *
wrapper_nir_init(void)
{
   const char *dir = getenv("WRAPPER_NIR_DUMP");

   if (!dir || !dir[0])
      return NULL;
   if (mkdir(dir, 0755) != 0 && errno != EEXIST) {
      WRAPPER_LOG(error, "WRAPPER_NIR_DUMP: cannot create %s: %s", dir, strerror(errno));
      return NULL;
   }
   glsl_type_singleton_init_or_ref();
   WRAPPER_LOG(info, "Writing shaders as NIR to %s", dir);
   return dir;
}

void
wrapper_nir_finish(const char *dump_dir)
{
   if (dump_dir)
      glsl_type_singleton_decref();
}

static bool
stage_of_model(uint32_t model, gl_shader_stage *stage, const char **abbrev)
{
   static const struct {
      gl_shader_stage stage;
      const char *abbrev;
   } models[] = {
      { MESA_SHADER_VERTEX, "vs" },
      { MESA_SHADER_TESS_CTRL, "tcs" },
      { MESA_SHADER_TESS_EVAL, "tes" },
      { MESA_SHADER_GEOMETRY, "gs" },
      { MESA_SHADER_FRAGMENT, "fs" },
      { MESA_SHADER_COMPUTE, "cs" },
   };

   if (model >= sizeof(models) / sizeof(models[0]))
      return false;
   *stage = models[model].stage;
   *abbrev = models[model].abbrev;
   return true;
}

/* The passes every later emulation pass expects, and a conservative clean-up
 * (no algebraic rewrites: they can change float results). */
static void
wnir_cleanup(nir_shader *nir)
{
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~0);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);

   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
   } while (progress);
}

static void
dump_entry(const char *dir, uint64_t hash, const uint32_t *code, size_t words,
           gl_shader_stage stage, const char *abbrev, const char *entry)
{
   /* inspection only: accept every capability the parser knows */
   struct spirv_capabilities caps;
   memset(&caps, 1, sizeof(caps));

   /* derefs are kept (no nir_lower_explicit_io): a later NIR -> SPIR-V step
    * needs them; these formats only describe the descriptor indices */
   const struct spirv_to_nir_options spirv_options = {
      .environment = NIR_SPIRV_VULKAN,
      .capabilities = &caps,
      .ubo_addr_format = nir_address_format_32bit_index_offset,
      .ssbo_addr_format = nir_address_format_32bit_index_offset,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .push_const_addr_format = nir_address_format_32bit_offset,
      .shared_addr_format = nir_address_format_32bit_offset,
   };
   static const nir_shader_compiler_options nir_options = {0};

   nir_shader *nir = spirv_to_nir(code, words, NULL, 0, stage, entry,
                                  &spirv_options, &nir_options);
   if (!nir) {
      WRAPPER_LOG(error, "spirv_to_nir failed: %016" PRIx64 " %s \"%s\"",
                  hash, abbrev, entry);
      return;
   }
   nir_validate_shader(nir, "after spirv_to_nir");
   wnir_cleanup(nir);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   char path[1024];
   snprintf(path, sizeof(path), "%s/%016" PRIx64 ".%s.nir", dir, hash, abbrev);
   FILE *f = fopen(path, "w");
   if (f) {
      fprintf(f, "# entry %s\n", entry);
      fprintf(f, "# clip %u cull %u xfb %d\n",
              (unsigned)nir->info.clip_distance_array_size,
              (unsigned)nir->info.cull_distance_array_size,
              (int)nir->info.has_transform_feedback_varyings);
      if (stage != MESA_SHADER_FRAGMENT && stage != MESA_SHADER_COMPUTE) {
         const uint64_t out = nir->info.outputs_written;
         fprintf(f, "# writes viewport %d layer %d pointsize %d\n",
                 !!(out & BITFIELD64_BIT(VARYING_SLOT_VIEWPORT)),
                 !!(out & BITFIELD64_BIT(VARYING_SLOT_LAYER)),
                 !!(out & BITFIELD64_BIT(VARYING_SLOT_PSIZ)));
      }
      nir_print_shader(nir, f);
      fclose(f);
   }
   ralloc_free(nir);
}

void
wrapper_nir_dump_module(const char *dump_dir, const uint32_t *code,
                        size_t size_bytes)
{
   const size_t words = size_bytes / 4;

   if (!dump_dir || !code || words < 5 || code[0] != SPV_MAGIC)
      return;

   uint64_t hash = 0xcbf29ce484222325ull;           /* FNV-1a */
   for (size_t i = 0; i < words; i++)
      hash = (hash ^ code[i]) * 0x100000001b3ull;

   char path[1024];
   snprintf(path, sizeof(path), "%s/%016" PRIx64 ".spv", dump_dir, hash);
   FILE *f = fopen(path, "wb");
   if (f) {
      fwrite(code, 4, words, f);
      fclose(f);
   }

   for (size_t i = 5; i < words;) {
      const uint32_t op = code[i] & 0xffff, len = code[i] >> 16;

      if (len == 0 || i + len > words || op == SPV_OP_FUNCTION)
         break;
      if (op == SPV_OP_ENTRYPOINT && len >= 4) {
         const char *name = (const char *)&code[i + 3];
         gl_shader_stage stage;
         const char *abbrev;

         if (memchr(name, 0, (size_t)(len - 3) * 4) &&
             stage_of_model(code[i + 1], &stage, &abbrev))
            dump_entry(dump_dir, hash, code, words, stage, abbrev, name);
      }
      i += len;
   }
}
