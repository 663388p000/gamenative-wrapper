/*
 * Multi-draw engine.
 *
 * vkCmdDrawIndirect and vkCmdDrawIndexedIndirect with drawCount > 1 need the
 * multiDrawIndirect feature. The Mali driver does not have it (it reports
 * multiDrawIndirect = false, which limits drawCount to 1), so such a command is
 * invalid usage there and what the driver does with it is undefined. Direct3D 12
 * (vkd3d) asks for the feature outright. This engine sits between the
 * application and the driver for exactly those two commands.
 *
 *   plan  The command is checked against what the CPU knows while it is
 *         recorded: the size of the buffer (wrapper_CreateBuffer keeps it), the
 *         4-byte alignment the GPU front end needs for every entry, and a
 *         sanity cap. Draws that cannot be sent as they are -- entries past the
 *         end of the buffer, entries on a misaligned address -- are removed
 *         before anything reaches the driver; the others are sent unchanged.
 *
 *   emit  Entry i of a command is entry 0 of the command issued at
 *         offset + i * stride, so every surviving entry becomes one native
 *         single-draw command on the application's own buffer, in the original
 *         order. The GPU reads the entry when the command executes, exactly as
 *         it would for a native multi-draw: nothing is copied or read back and
 *         the CPU never waits for the GPU.
 *
 *         A driver that does have multiDrawIndirect gets the opposite
 *         treatment: neighbouring entries are merged into native multi-draw
 *         calls of up to maxDrawIndirectCount entries, so a command that
 *         exceeds the limit is sent as the fewest legal calls instead of one
 *         illegal one.
 *
 * What is deliberately not done is merging draws by what they contain. The
 * indirect buffer is written by the GPU in the same command buffer (culling,
 * ExecuteIndirect argument generation), so its contents do not exist yet while
 * the command is recorded; guessing them would draw the wrong picture.
 *
 * One difference to a native multi-draw remains: DrawIndex (gl_DrawID) restarts
 * at 0 for every native command, so a shader that reads it sees 0 instead of
 * the entry index. Direct3D has no draw index, so the shaders DXVK and vkd3d
 * translate do not read it; the feature is therefore advertised to them only
 * (WRAPPER_CONFIG_MULTIDRAW_D3D_ONLY), and every shader module is scanned: the
 * first one that does read DrawIndex is reported in the log.
 *
 * VK_EXT_multi_draw (vkCmdDrawMultiEXT, vkCmdDrawMultiIndexedEXT) is handled at
 * the end of this file, native first: a driver that has the extension gets its
 * own commands (the wrapper only forwards them); a driver without it gets the
 * extension from the wrapper, which records one native draw per entry, in
 * order. The entries are read from CPU memory when the command is recorded, so
 * unlike the indirect commands nothing can be wrong about their contents.
 * DrawIndex reads 0 there, for the reason given above.
 */

#include "wrapper_private.h"
#include "wrapper_config.h"
#include "wrapper_log.h"
#include "wrapper_multidraw.h"
#include "util/macros.h"
#include "util/simple_mtx.h"

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#if WRAPPER_CONFIG_MULTIDRAW_ADVERTISED_MAX_COUNT < 65535
#error "WRAPPER_CONFIG_MULTIDRAW_ADVERTISED_MAX_COUNT must be at least 65535 (the Vulkan minimum when multiDrawIndirect is supported)"
#endif
#if WRAPPER_CONFIG_MULTIDRAW_MAX_SUBDRAWS < WRAPPER_CONFIG_MULTIDRAW_ADVERTISED_MAX_COUNT
#error "WRAPPER_CONFIG_MULTIDRAW_MAX_SUBDRAWS must not be below WRAPPER_CONFIG_MULTIDRAW_ADVERTISED_MAX_COUNT"
#endif

/* ------------------------------------------------------------- statistics */

static struct {
   uint32_t commands;       /* multi-draw commands the engine handled        */
   uint32_t ext_commands;   /* of which VK_EXT_multi_draw commands (emulated) */
   uint32_t sub_draws;      /* entries sent to the driver                    */
   uint32_t native_calls;   /* native draw commands recorded for them        */
   uint32_t fixed;          /* commands that needed a fix                    */
   uint32_t dropped;        /* entries that were not sent                    */
   uint32_t largest;        /* biggest drawCount seen                        */
} md_stats;

static inline void
md_add(uint32_t *counter, uint32_t value)
{
   if (value)
      __atomic_fetch_add(counter, value, __ATOMIC_RELAXED);
}

static inline void
md_max(uint32_t *counter, uint32_t value)
{
   uint32_t cur = __atomic_load_n(counter, __ATOMIC_RELAXED);

   while (value > cur &&
          !__atomic_compare_exchange_n(counter, &cur, value, true,
                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      /* a failed exchange refreshed cur: test again */
   }
}

/* A message that is worth one line, not one per command. */
#if WRAPPER_CONFIG_MULTIDRAW_DIAG_LOG
#define MD_LOG_ONCE(...) do { \
   static bool once_; \
   if (!__atomic_load_n(&once_, __ATOMIC_RELAXED) && \
       !__atomic_exchange_n(&once_, true, __ATOMIC_RELAXED)) \
      WRAPPER_LOG(info, __VA_ARGS__); \
} while (0)
#else
#define MD_LOG_ONCE(...) do { } while (0)
#endif

/* ------------------------------------------------------------------ plan */

enum md_kind {
   MD_DRAW,
   MD_DRAW_INDEXED,
};

/* What had to be fixed (statistics and the one-time log lines). */
enum {
   MD_FIX_MISALIGNED    = 1u << 0,   /* entries dropped: address not 4-byte aligned */
   MD_FIX_OUT_OF_BOUNDS = 1u << 1,   /* entries dropped: past the end of the buffer  */
   MD_FIX_OVER_CAP      = 1u << 2,   /* entries dropped: above the safety cap        */
};

struct md_plan {
   uint64_t first;       /* byte offset of entry 0                               */
   uint32_t stride;      /* distance between entries, as the application gave it */
   uint32_t count;       /* entries that survive the checks (<= drawCount)       */
   uint32_t batch;       /* most entries one native call may carry               */
   uint32_t fixes;       /* MD_FIX_*, bounds and cap (alignment: see md_run)     */
   bool check_align;     /* some entries may be misaligned: test each one        */
};

static inline uint32_t
md_cmd_size(enum md_kind kind)
{
   return kind == MD_DRAW ? (uint32_t)sizeof(VkDrawIndirectCommand)
                          : (uint32_t)sizeof(VkDrawIndexedIndirectCommand);
}

static inline void
md_native_draw(const struct wrapper_device *device, VkCommandBuffer cb,
               enum md_kind kind, VkBuffer buffer, uint64_t offset,
               uint32_t count, uint32_t stride)
{
   if (kind == MD_DRAW)
      device->dispatch_table.CmdDrawIndirect(cb, buffer, offset, count, stride);
   else
      device->dispatch_table.CmdDrawIndexedIndirect(cb, buffer, offset, count, stride);
}

/* Which entries of the command can be sent, and in how many native calls.
 * Pure arithmetic: no Vulkan call, no state. `size` is the size of the indirect
 * buffer when `size_known`. */
static void
md_plan_make(struct md_plan *p, uint32_t cmd_size, uint64_t offset,
             uint32_t draw_count, uint32_t stride, bool size_known,
             uint64_t size, uint32_t native_batch)
{
   p->first = offset;
   p->stride = stride;
   p->count = draw_count;
   p->batch = 1;
   p->fixes = 0;
   p->check_align = false;

#if WRAPPER_CONFIG_MULTIDRAW_FIX_DRAWS
   /* The GPU front end reads every entry as 32-bit words. */
   if ((offset | stride) & 3u) {
      if ((stride & 3u) == 0) {
         /* All entries share the misaligned offset: none can be sent. */
         p->fixes |= MD_FIX_MISALIGNED;
         p->count = 0;
         return;
      }
      p->check_align = true;
   }

   if (size_known) {
      /* Entry i must end inside the buffer: offset + i * stride + cmd_size. */
      uint64_t fit = 0;

      if (offset <= size && size - offset >= cmd_size)
         fit = stride ? MIN2((uint64_t)draw_count,
                             (size - offset - cmd_size) / stride + 1)
                      : draw_count;
      if (fit < p->count) {
         p->count = (uint32_t)fit;
         p->fixes |= MD_FIX_OUT_OF_BOUNDS;
      }
   } else if (stride && p->count > 1) {
      /* Size unknown: only keep the address arithmetic from wrapping. */
      const uint64_t room = UINT64_MAX - offset;

      if ((uint64_t)(p->count - 1) > room / stride) {
         p->count = (uint32_t)(room / stride + 1);
         p->fixes |= MD_FIX_OUT_OF_BOUNDS;
      }
   }
#else
   (void)size_known;
   (void)size;
#endif

   /* Safety valve (always on): a runaway drawCount must not turn into millions
    * of native commands. */
   if (p->count > WRAPPER_CONFIG_MULTIDRAW_MAX_SUBDRAWS) {
      p->count = WRAPPER_CONFIG_MULTIDRAW_MAX_SUBDRAWS;
      p->fixes |= MD_FIX_OVER_CAP;
   }

   /* A native multi-draw needs the stride the specification asks for. */
   if (native_batch > 1 && !p->check_align &&
       stride >= cmd_size && (stride & 3u) == 0)
      p->batch = native_batch;
}

/* ----------------------------------------------------------------- engine */

#if WRAPPER_CONFIG_MULTIDRAW_FIX_DRAWS
/* Size of the indirect buffer as recorded by vkCreateBuffer; false when the
 * handle is not one the wrapper tracks. Read under the lock: the record is
 * freed by vkDestroyBuffer. */
static bool
md_buffer_size(struct wrapper_device *device, VkBuffer buffer, uint64_t *size)
{
   bool known = false;

   simple_mtx_lock(&device->resource_mutex);
   const struct wrapper_buffer *wb =
      get_wrapper_buffer_from_handle_locked(device, buffer);
   if (wb) {
      *size = wb->size;
      known = true;
   }
   simple_mtx_unlock(&device->resource_mutex);

   return known;
}
#endif

/* Is the engine responsible for this device, and how many entries may one
 * native call carry? */
static bool
md_active(const struct wrapper_device *device, uint32_t *native_batch)
{
   const struct wrapper_physical_device *pd = device->physical;

   *native_batch = 1;

   /* The driver has no multiDrawIndirect and the engine backs it: one entry per
    * native call. */
   if (pd->emu.multi_draw_indirect)
      return true;

#if WRAPPER_CONFIG_MULTIDRAW_MERGE_NATIVE
   /* The driver has it: merge up to its limit. */
   if (pd->base_supported_features.multiDrawIndirect &&
       device->vk.enabled_features.multiDrawIndirect) {
      *native_batch = MAX2(pd->properties2.properties.limits.maxDrawIndirectCount, 1u);
      return true;
   }
#endif

   return false;
}

static void
md_run(struct wrapper_command_buffer *wcb, enum md_kind kind, VkBuffer buffer,
       VkDeviceSize offset, uint32_t draw_count, uint32_t stride,
       uint32_t native_batch)
{
   struct wrapper_device *device = wcb->device;
   const uint32_t cmd_size = md_cmd_size(kind);
   uint64_t size = 0;
   bool size_known = false;
   struct md_plan plan;
   uint32_t calls = 0, skipped = 0;

#if WRAPPER_CONFIG_MULTIDRAW_FIX_DRAWS
   size_known = md_buffer_size(device, buffer, &size);
#endif
   md_plan_make(&plan, cmd_size, offset, draw_count, stride, size_known, size,
                native_batch);

   for (uint32_t i = 0; i < plan.count;) {
      const uint32_t n = MIN2(plan.batch, plan.count - i);
      const uint64_t addr = plan.first + (uint64_t)i * plan.stride;

      if (plan.check_align && (addr & 3u)) {
         skipped++;
         i++;
         continue;
      }
      /* The stride of a single-entry call is ignored by the driver. */
      md_native_draw(device, wcb->dispatch_handle, kind, buffer, addr, n,
                     n > 1 ? plan.stride : cmd_size);
      calls++;
      i += n;
   }

   if (skipped)
      plan.fixes |= MD_FIX_MISALIGNED;

   md_add(&md_stats.commands, 1);
   md_add(&md_stats.sub_draws, plan.count - skipped);
   md_add(&md_stats.native_calls, calls);
   md_add(&md_stats.dropped, (draw_count - plan.count) + skipped);
   if (plan.fixes)
      md_add(&md_stats.fixed, 1);
   md_max(&md_stats.largest, draw_count);

   MD_LOG_ONCE("Multi-draw engine: vkCmdDraw%sIndirect drawCount=%u stride=%u "
               "sent as %u native call(s) of up to %u draw(s)",
               kind == MD_DRAW ? "" : "Indexed", draw_count, stride, calls,
               plan.batch);
   if (plan.fixes & MD_FIX_OUT_OF_BOUNDS)
      MD_LOG_ONCE("Multi-draw engine: vkCmdDraw%sIndirect drawCount=%u offset=%llu "
                  "stride=%u does not fit the %llu-byte indirect buffer: %u draw(s) sent",
                  kind == MD_DRAW ? "" : "Indexed", draw_count,
                  (unsigned long long)offset, stride,
                  (unsigned long long)size, plan.count);
   if (plan.fixes & MD_FIX_MISALIGNED)
      MD_LOG_ONCE("Multi-draw engine: vkCmdDraw%sIndirect offset=%llu stride=%u is not "
                  "4-byte aligned: misaligned draw(s) dropped",
                  kind == MD_DRAW ? "" : "Indexed",
                  (unsigned long long)offset, stride);
   if (plan.fixes & MD_FIX_OVER_CAP)
      MD_LOG_ONCE("Multi-draw engine: drawCount=%u is above the safety cap of %u draws",
                  draw_count, (uint32_t)WRAPPER_CONFIG_MULTIDRAW_MAX_SUBDRAWS);
}

static void
md_cmd(VkCommandBuffer commandBuffer, enum md_kind kind, VkBuffer buffer,
       VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   uint32_t native_batch = 1;

   /* One draw is what every driver takes as it is; so is a command the driver
    * can carry whole. */
   if (drawCount != 1 && md_active(wcb->device, &native_batch) &&
       !(native_batch > 1 && drawCount <= native_batch)) {
      if (drawCount)
         md_run(wcb, kind, buffer, offset, drawCount, stride, native_batch);
      return;
   }

   md_native_draw(wcb->device, wcb->dispatch_handle, kind, buffer, offset,
                  drawCount, stride);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                        VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   md_cmd(commandBuffer, MD_DRAW, buffer, offset, drawCount, stride);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer, VkBuffer buffer,
                               VkDeviceSize offset, uint32_t drawCount, uint32_t stride)
{
   md_cmd(commandBuffer, MD_DRAW_INDEXED, buffer, offset, drawCount, stride);
}

/* ------------------------------------------------------- VK_EXT_multi_draw */

/* Bookkeeping of one emulated command: counters and the one-time log lines. */
static void
md_ext_account(bool indexed, uint32_t draw_count, uint32_t calls)
{
   const uint32_t cap = WRAPPER_CONFIG_MULTI_DRAW_EXT_MAX_SUBDRAWS;
   const uint32_t over = draw_count > cap ? draw_count - cap : 0;

   md_add(&md_stats.commands, 1);
   md_add(&md_stats.ext_commands, 1);
   md_add(&md_stats.sub_draws, calls);
   md_add(&md_stats.native_calls, calls);
   md_add(&md_stats.dropped, over);
   if (over)
      md_add(&md_stats.fixed, 1);
   md_max(&md_stats.largest, draw_count);

   if (indexed)
      MD_LOG_ONCE("VK_EXT_multi_draw: vkCmdDrawMultiIndexedEXT is provided by the wrapper "
                  "(drawCount=%u -> %u native draw call(s), one per entry; DrawIndex reads 0)",
                  draw_count, calls);
   else
      MD_LOG_ONCE("VK_EXT_multi_draw: vkCmdDrawMultiEXT is provided by the wrapper "
                  "(drawCount=%u -> %u native draw call(s), one per entry; DrawIndex reads 0)",
                  draw_count, calls);
   if (over)
      MD_LOG_ONCE("VK_EXT_multi_draw: drawCount=%u is above the safety cap of %u draws, "
                  "the last %u draw(s) are dropped", draw_count, cap, over);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawMultiEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                        const VkMultiDrawInfoEXT *pVertexInfo, uint32_t instanceCount,
                        uint32_t firstInstance, uint32_t stride)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;
   uint32_t calls = 0;

   /* The driver has the extension: its own command, untouched. */
   if (!device->physical->emu.multi_draw_ext && device->dispatch_table.CmdDrawMultiEXT) {
      device->dispatch_table.CmdDrawMultiEXT(wcb->dispatch_handle, drawCount, pVertexInfo,
                                             instanceCount, firstInstance, stride);
      return;
   }

   if (!pVertexInfo || !drawCount || !instanceCount)
      return;

   const uint32_t n = MIN2(drawCount, (uint32_t)WRAPPER_CONFIG_MULTI_DRAW_EXT_MAX_SUBDRAWS);

   for (uint32_t i = 0; i < n; i++) {
      /* `stride` is a byte distance; it is not looked at for a single draw. */
      const VkMultiDrawInfoEXT *d =
         (const VkMultiDrawInfoEXT *)((const uint8_t *)pVertexInfo + (size_t)i * stride);

      if (!d->vertexCount)
         continue;

      device->dispatch_table.CmdDraw(wcb->dispatch_handle, d->vertexCount, instanceCount,
                                     d->firstVertex, firstInstance);
      calls++;
   }

   md_ext_account(false, drawCount, calls);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer, uint32_t drawCount,
                               const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                               uint32_t instanceCount, uint32_t firstInstance,
                               uint32_t stride, const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(wrapper_command_buffer, wcb, commandBuffer);
   struct wrapper_device *device = wcb->device;
   uint32_t calls = 0;

   /* The driver has the extension: its own command, untouched. */
   if (!device->physical->emu.multi_draw_ext && device->dispatch_table.CmdDrawMultiIndexedEXT) {
      device->dispatch_table.CmdDrawMultiIndexedEXT(wcb->dispatch_handle, drawCount, pIndexInfo,
                                                    instanceCount, firstInstance, stride,
                                                    pVertexOffset);
      return;
   }

   if (!pIndexInfo || !drawCount || !instanceCount)
      return;

   const uint32_t n = MIN2(drawCount, (uint32_t)WRAPPER_CONFIG_MULTI_DRAW_EXT_MAX_SUBDRAWS);

   for (uint32_t i = 0; i < n; i++) {
      const VkMultiDrawIndexedInfoEXT *d =
         (const VkMultiDrawIndexedInfoEXT *)((const uint8_t *)pIndexInfo + (size_t)i * stride);

      if (!d->indexCount)
         continue;

      /* A non-NULL pVertexOffset replaces the vertexOffset of every entry (and
       * the entries' own field is not read: the application may have laid the
       * array out without it). */
      device->dispatch_table.CmdDrawIndexed(wcb->dispatch_handle, d->indexCount, instanceCount,
                                            d->firstIndex,
                                            pVertexOffset ? *pVertexOffset : d->vertexOffset,
                                            firstInstance);
      calls++;
   }

   md_ext_account(true, drawCount, calls);
}

/* ----------------------------------------------------------------- policy */

bool
wrapper_multidraw_wanted(const struct wrapper_physical_device *pdevice)
{
#if !WRAPPER_CONFIG_MULTI_DRAW_INDIRECT_EMULATION
   (void)pdevice;
   return false;
#elif WRAPPER_CONFIG_MULTIDRAW_D3D_ONLY
   const char *eng = pdevice->instance->vk.app_info.engine_name;

   return eng && (strstr(eng, "DXVK") || strstr(eng, "vkd3d"));
#else
   (void)pdevice;
   return true;
#endif
}

bool
wrapper_multidraw_ext_wanted(const struct wrapper_physical_device *pdevice)
{
#if !WRAPPER_CONFIG_MULTI_DRAW_EXT_EMULATION
   (void)pdevice;
   return false;
#elif WRAPPER_CONFIG_MULTI_DRAW_EXT_D3D_ONLY
   const char *eng = pdevice->instance->vk.app_info.engine_name;

   return eng && (strstr(eng, "DXVK") || strstr(eng, "vkd3d"));
#else
   (void)pdevice;
   return true;
#endif
}

/* ------------------------------------------------------------ diagnostics */

#if WRAPPER_CONFIG_MULTIDRAW_DIAG_LOG

#define SPV_MAGIC               0x07230203u
#define SPV_HEADER_WORDS        5u
#define SPV_OP_TYPE_FIRST       19u   /* OpTypeVoid: the annotations are behind us  */
#define SPV_OP_TYPE_LAST        39u   /* OpTypeForwardPointer                       */
#define SPV_OP_DECORATE         71u
#define SPV_OP_MEMBER_DECORATE  72u
#define SPV_DECORATION_BUILTIN  11u
#define SPV_BUILTIN_DRAW_INDEX  4426u

/* Does the module decorate something with BuiltIn DrawIndex? Walks the
 * instructions up to the first type declaration (the SPIR-V layout puts every
 * annotation before the types). Anything malformed counts as "no". */
static bool
md_spirv_uses_draw_index(const uint32_t *code, size_t size_bytes)
{
   const size_t words = size_bytes / sizeof(uint32_t);

   if (!code || words < SPV_HEADER_WORDS || code[0] != SPV_MAGIC)
      return false;

   for (size_t i = SPV_HEADER_WORDS; i < words;) {
      const uint32_t op = code[i] & 0xffffu;
      const size_t len = code[i] >> 16;

      if (len == 0 || len > words - i)
         return false;
      if (op >= SPV_OP_TYPE_FIRST && op <= SPV_OP_TYPE_LAST)
         return false;
      if (op == SPV_OP_DECORATE && len >= 4 &&
          code[i + 2] == SPV_DECORATION_BUILTIN &&
          code[i + 3] == SPV_BUILTIN_DRAW_INDEX)
         return true;
      if (op == SPV_OP_MEMBER_DECORATE && len >= 5 &&
          code[i + 3] == SPV_DECORATION_BUILTIN &&
          code[i + 4] == SPV_BUILTIN_DRAW_INDEX)
         return true;
      i += len;
   }

   return false;
}

#endif /* WRAPPER_CONFIG_MULTIDRAW_DIAG_LOG */

void
wrapper_multidraw_note_shader(const struct wrapper_device *device,
                              const uint32_t *code, size_t size_bytes)
{
#if WRAPPER_CONFIG_MULTIDRAW_DIAG_LOG
   static bool seen;

   /* Only an emulated multi-draw can get DrawIndex wrong. */
   if ((!device->physical->emu.multi_draw_indirect &&
        !device->physical->emu.multi_draw_ext) ||
       __atomic_load_n(&seen, __ATOMIC_RELAXED))
      return;

   if (md_spirv_uses_draw_index(code, size_bytes) &&
       !__atomic_exchange_n(&seen, true, __ATOMIC_RELAXED))
      WRAPPER_LOG(info, "Multi-draw engine: a shader reads DrawIndex (gl_DrawID); "
                  "an emulated multi-draw runs one native draw per entry, so it "
                  "reads 0 there");
#else
   (void)device;
   (void)code;
   (void)size_bytes;
#endif
}

void
wrapper_multidraw_finish_device(const struct wrapper_device *device)
{
   (void)device;
#if WRAPPER_CONFIG_MULTIDRAW_DIAG_LOG
   const uint32_t commands = __atomic_load_n(&md_stats.commands, __ATOMIC_RELAXED);

   if (commands)
      WRAPPER_LOG(info, "Multi-draw engine: %u command(s) (%u VK_EXT_multi_draw) -> "
                  "%u native draw call(s) carrying %u draw(s); %u command(s) fixed, "
                  "%u draw(s) dropped; largest drawCount %u",
                  commands,
                  __atomic_load_n(&md_stats.ext_commands, __ATOMIC_RELAXED),
                  __atomic_load_n(&md_stats.native_calls, __ATOMIC_RELAXED),
                  __atomic_load_n(&md_stats.sub_draws, __ATOMIC_RELAXED),
                  __atomic_load_n(&md_stats.fixed, __ATOMIC_RELAXED),
                  __atomic_load_n(&md_stats.dropped, __ATOMIC_RELAXED),
                  __atomic_load_n(&md_stats.largest, __ATOMIC_RELAXED));
#endif
}
