#include <vector>
#include <map>
#include <unordered_set>
#include <cstring>
#include <cstdlib>

#include "wrapper_private.h"

#include "spirv_patcher.hpp"
#include "wrapper_log.h"

namespace Decoration {
   static const uint32_t Builtin = 11;

   namespace Literals {
      static const uint32_t ClipDistance = 3;
   }
}

namespace Capability {
   static const uint32_t ClipDistance = 32;
}

namespace OpCode {
   static const uint32_t OpCapability = 17;
   static const uint32_t OpConstantComposite = 44;
   static const uint32_t OpSpecConstantTrue = 48;
   static const uint32_t OpSpecConstantFalse = 49;
   static const uint32_t OpSpecConstant = 50;
   static const uint32_t OpSpecConstantComposite = 51;
   static const uint32_t OpDecorate = 71;
}

namespace OpType {
	static const uint32_t OpTypeBool = 20;
	static const uint32_t OpTypeVector = 23;
}

/* Does the module hold an instruction remove_ClipDistance() would delete?  A
 * read-only walk with the same stop conditions, the same bounds and the same
 * tests as the deleting walk below.  Almost no shader names ClipDistance, and
 * for those the copy of the whole module and the write-back that follow are
 * pure overhead on the thread that compiles the shader. */
static bool
has_ClipDistance(const uint32_t *pCode, size_t words)
{
   size_t offset = 5;

   while (offset < words) {
      const uint32_t instruction = pCode[offset];
      const uint32_t length = instruction >> 16;
      const uint32_t opcode = instruction & 0xffffu;

      if (length == 0 || offset + length > words)
         break;

      if (opcode == OpCode::OpCapability && offset + 1 < words &&
          pCode[offset + 1] == Capability::ClipDistance)
         return true;

      if (opcode == OpCode::OpDecorate && offset + 3 < words &&
          pCode[offset + 2] == Decoration::Builtin &&
          pCode[offset + 3] == Decoration::Literals::ClipDistance)
         return true;

      offset += length;
   }

   return false;
}

void
remove_ClipDistance(uint32_t *pCode, size_t *codeSize)
{
   /* Nothing to delete: the module is left as it is (only a size that is not a
    * whole number of words is rounded down, as the write-back below does). */
   if (!has_ClipDistance(pCode, *codeSize / sizeof(uint32_t))) {
      *codeSize -= *codeSize % sizeof(uint32_t);
      return;
   }

   uint32_t offset = 5;
   std::vector<uint32_t> code(pCode, pCode + (*codeSize / sizeof(uint32_t)));
   std::map<uint32_t, uint32_t> instructions;

   while (offset < code.size()) {
      uint32_t instruction = code[offset];
      uint32_t length = instruction >> 16;
      uint32_t opcode = instruction & 0xffffu;

      if (length == 0 || offset + length > code.size())
         break;

      /* The operand reads are bounded by the end of the module, exactly as in
       * has_ClipDistance() (a truncated instruction at the very end used to be
       * read past the end of the copy). */
      if (opcode == OpCode::OpCapability && offset + 1 < code.size()) {
         uint32_t capability = code[offset + 1];
         if (capability == Capability::ClipDistance) {
            instructions.insert({offset, length});
         }
      }

      if (opcode == OpCode::OpDecorate && offset + 3 < code.size()) {
         uint32_t decoration = code[offset + 2];
         if (decoration == Decoration::Builtin) {
            uint32_t literal = code[offset + 3];
            if (literal == Decoration::Literals::ClipDistance) {
               instructions.insert({offset, length});
            }
         }
      }

      offset += length;
   }

   for (auto it = instructions.rbegin(); it != instructions.rend(); it++) {
      code.erase(code.begin() + it->first, code.begin() + it->first + it->second);
   }

   *codeSize = sizeof(uint32_t) * code.size();
   memcpy(pCode, code.data(), *codeSize);
}

void 
patch_OpConstantComposite_to_OpSpecConstantComposite(uint32_t *pCode, uint32_t codeSize)
{
   std::unordered_set<uint32_t> bool_constants;
   std::unordered_map<uint32_t, uint32_t> vector_bool_constants;
   std::unordered_set<uint32_t> spec_constants;
   uint32_t offset = 5;

   while (offset < codeSize) {
      uint32_t instruction = pCode[offset];
      uint32_t length = instruction >> 16;
      uint32_t opcode = instruction & 0xffffu;

      if (length == 0 || offset + length > codeSize)
         break;

      if (opcode == OpType::OpTypeBool)
         bool_constants.insert(pCode[offset + 1]);

      if (opcode == OpType::OpTypeVector) {
         uint32_t variable_id = pCode[offset + 1];
      	 uint32_t component_type = pCode[offset + 2];
      	 uint32_t component_number = pCode[offset + 3];
      	 if (bool_constants.count(component_type))
      	    vector_bool_constants[variable_id] = component_number;
      }

      if (opcode == OpCode::OpSpecConstantTrue || opcode == OpCode::OpSpecConstantFalse || opcode == OpCode::OpSpecConstant) 
         spec_constants.insert(pCode[offset + 2]);

      if (opcode == OpCode::OpConstantComposite) {
         uint32_t component_type = pCode[offset + 1];
         auto it = vector_bool_constants.find(component_type);
         if (it != vector_bool_constants.end()) {
         	uint32_t component_number = it->second;
            uint32_t matches = 0;
         	for (uint32_t index = 0; index < component_number; index ++) {
               uint32_t component = pCode[offset + 3 + index];
         	   if (spec_constants.count(component))
         	      matches++;   	 
         	}
         	if (matches == component_number)
         	   pCode[offset] = (pCode[offset] & ~0xffffu) | (OpCode::OpSpecConstantComposite & 0xffffu);
         }
      }
         
      offset += length;
   }
}


/* Remove the CullDistance capability and BuiltIn decoration.  The SPIR-V
 * module is compacted in place; codeSize is expressed in bytes. */
extern "C" void
remove_CullDistance(uint32_t *pCode, size_t *codeSize)
{
   if (!pCode || !codeSize || *codeSize < 5 * sizeof(uint32_t) ||
       (*codeSize % sizeof(uint32_t)) != 0)
      return;

   constexpr uint32_t OpCapability = 17;
   constexpr uint32_t OpDecorate = 71;
   constexpr uint32_t CapabilityCullDistance = 33;
   constexpr uint32_t DecorationBuiltIn = 11;
   constexpr uint32_t BuiltInCullDistance = 4;

   const size_t word_count = *codeSize / sizeof(uint32_t);
   std::vector<uint32_t> code(pCode, pCode + word_count);
   std::vector<uint32_t> result;
   result.reserve(word_count);
   result.insert(result.end(), code.begin(), code.begin() + 5);

   for (size_t offset = 5; offset < word_count;) {
      const uint32_t instruction = code[offset];
      const uint32_t length = instruction >> 16;
      const uint32_t opcode = instruction & 0xffffu;
      if (length == 0 || offset + length > word_count)
         return; /* malformed input: leave it unchanged */

      bool remove = false;
      if (opcode == OpCapability && length >= 2)
         remove = code[offset + 1] == CapabilityCullDistance;
      else if (opcode == OpDecorate && length >= 4)
         remove = code[offset + 2] == DecorationBuiltIn &&
                  code[offset + 3] == BuiltInCullDistance;

      if (!remove)
         result.insert(result.end(), code.begin() + offset,
                       code.begin() + offset + length);
      offset += length;
   }

   *codeSize = result.size() * sizeof(uint32_t);
   std::memcpy(pCode, result.data(), *codeSize);
}

extern "C" void
remove_ClipDistance_CullDistance(uint32_t *pCode, size_t *codeSize)
{
   remove_ClipDistance(pCode, codeSize);
   remove_CullDistance(pCode, codeSize);
}

/* ARM's proprietary Mali compiler needs the same two SPIR-V workarounds that
 * were historically applied in wrapper_CreateShaderModule.  Keeping them in
 * this shared function also covers temporary modules created by emulation. */
extern "C" void
wrapper_shader_driver_patch(const struct wrapper_device *device,
                            uint32_t *code, size_t *size_bytes)
{
   static int no_remove_clip_distance = -1;
   static int no_patch_const_composite = -1;

   if (!device || !device->physical || !code || !size_bytes ||
       *size_bytes < 5 * sizeof(uint32_t) ||
       (*size_bytes % sizeof(uint32_t)) != 0)
      return;

   if (no_remove_clip_distance == -1) {
      const char *value = std::getenv("WRAPPER_NO_REMOVE_CLIP_DISTANCE");
      no_remove_clip_distance = value && std::atoi(value);
   }
   if (no_patch_const_composite == -1) {
      const char *value = std::getenv("WRAPPER_NO_PATCH_OPCONSTCOMP");
      no_patch_const_composite = value && std::atoi(value);
   }

   if (device->physical->driver_properties.driverID !=
       VK_DRIVER_ID_ARM_PROPRIETARY)
      return;

   if (!no_patch_const_composite)
      patch_OpConstantComposite_to_OpSpecConstantComposite(
         code, (uint32_t)(*size_bytes / sizeof(uint32_t)));
   if (!no_remove_clip_distance)
      remove_ClipDistance(code, size_bytes);
}
