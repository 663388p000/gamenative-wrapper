/*
 * Shim for the wrapper's copy of zink's NIR -> SPIR-V translator (wntv): only
 * the zink types and constants nir_to_spirv.c uses. The include directory of
 * this folder comes before zink's, so zink itself is not needed.
 */
#ifndef ZINK_COMPILER_H
#define ZINK_COMPILER_H

#include <stdbool.h>
#include <stdint.h>

#define ZINK_WORKGROUP_SIZE_X 1
#define ZINK_WORKGROUP_SIZE_Y 2
#define ZINK_WORKGROUP_SIZE_Z 3
#define ZINK_VARIABLE_SHARED_MEM 4

struct zink_shader_info {
   bool have_sparse;
   bool have_vulkan_memory_model;
   bool have_workgroup_memory_explicit_layout;
   struct {
      uint8_t flush_denorms:3; /* 16, 32, 64 */
      uint8_t preserve_denorms:3;
      bool denorms_32_bit_independence:1;
      bool denorms_all_independence:1;
   } float_controls;
   unsigned bindless_set_idx;
};

struct zink_screen {
   uint32_t spirv_version;
   struct {
      bool have_EXT_shader_demote_to_helper_invocation;
   } info;
};

#endif
