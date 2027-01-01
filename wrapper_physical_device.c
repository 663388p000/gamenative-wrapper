#include <ctype.h>
#include <math.h>
#include <fcntl.h>

#include "wrapper_private.h"
#include "wrapper_config.h"
#include "wrapper_log.h"
#include "wrapper_entrypoints.h"
#include "wrapper_trampolines.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_dispatch_table.h"
#include "vk_extensions.h"
#include "vk_physical_device.h"
#include "vk_util.h"
#include "wsi_common.h"
#include "util/os_misc.h"
#include "util/u_debug.h"

static uint32_t
parse_vk_version_from_env_named(const char *name)
{
   uint32_t apiVersion = 0, major = 0, minor = 0, patch = 0;

   const char *value = getenv(name);

   if (value) {
      sscanf(value, "%d.%d.%d", &major, &minor, &patch);
      apiVersion = VK_MAKE_VERSION(major, minor, patch);
   }

   return apiVersion;
}

static uint32_t
parse_vk_version_from_env()
{
   return parse_vk_version_from_env_named("WRAPPER_VK_VERSION");
}

static uint32_t
wrapper_effective_api_version(struct wrapper_physical_device *pdevice,
                              uint32_t base_api_version)
{
   uint32_t requested = parse_vk_version_from_env();
   const char *engine = pdevice->instance->vk.app_info.engine_name;

   /* A wrapper may need to expose a raised API version to one compatibility
    * layer while leaving another on the base driver's ABI. Select such an
    * override by the exact VkApplicationInfo engine name rather than a vendor,
    * device, or substring allowlist. Both variables are required, so the
    * default remains the global WRAPPER_VK_VERSION behavior. */
   const char *override_engine = getenv("WRAPPER_ENGINE_NAME");
   if (engine && override_engine && !strcmp(engine, override_engine)) {
      uint32_t engine_override =
         parse_vk_version_from_env_named("WRAPPER_ENGINE_VK_VERSION");
      if (engine_override) {
         WRAPPER_LOG(info,
            "Reporting Vulkan %u.%u to engine '%s' "
            "(WRAPPER_ENGINE_VK_VERSION)",
            VK_API_VERSION_MAJOR(engine_override),
            VK_API_VERSION_MINOR(engine_override), engine);
         return engine_override;
      }
   }

   return requested ? requested : base_api_version;
}

static char *
get_driver_version(const uint32_t driverVersion)
{
	char *driver_version;
	uint32_t major = 0, minor = 0, patch = 0;

	major = VK_API_VERSION_MAJOR(driverVersion);
	minor = VK_API_VERSION_MINOR(driverVersion);
	patch = VK_API_VERSION_PATCH(driverVersion);

	if (asprintf(&driver_version, "%d.%d.%d", major, minor, patch) < 0)
		return NULL;

	return driver_version;
}

/* Rewrites a physical-device name in place as "Wrapper(<name>)"; `override`
 * (WRAPPER_DEVICE_NAME), when set, replaces the driver's own name.
 *
 * The result is always truncated to fit.  The previous code strcpy()'d an
 * asprintf() string back into the fixed 256-byte
 * VkPhysicalDeviceProperties::deviceName -- a buffer overflow for a long name --
 * and never freed that string, on every vkGetPhysicalDeviceProperties(2) call. */
static void
wrapper_prefix_device_name(char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
                           const char *override)
{
   char wrapped[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];

   snprintf(wrapped, sizeof(wrapped), "Wrapper(%s)", override ? override : name);
   memcpy(name, wrapped, sizeof(wrapped));
}

/* ------------------------------------------------------------- GPU policy */

/* Arm's vendor id as the Mali drivers report it. */
#define WRAPPER_ARM_VENDOR_ID 0x13B5

/* Case-insensitive search for a lower-case word. */
static bool
name_has_word(const char *name, const char *word)
{
   const size_t n = strlen(word);

   for (; name && *name; name++) {
      size_t i = 0;

      while (i < n && name[i] && tolower((unsigned char)name[i]) == word[i])
         i++;
      if (i == n)
         return true;
   }

   return false;
}

bool
wrapper_gpu_is_mali(uint32_t vendor_id, VkDriverId driver_id, const char *device_name)
{
   if (driver_id == VK_DRIVER_ID_ARM_PROPRIETARY || driver_id == VK_DRIVER_ID_MESA_PANVK)
      return true;

   if (vendor_id == WRAPPER_ARM_VENDOR_ID)
      return true;

   return name_has_word(device_name, "mali") || name_has_word(device_name, "immortalis");
}

bool
wrapper_native_gpu_is_mali(PFN_vkGetInstanceProcAddr get_instance_proc_addr,
                           VkInstance native_instance, VkPhysicalDevice native_device,
                           char *name, size_t name_size)
{
   PFN_vkGetPhysicalDeviceProperties2 get_properties2 =
      (PFN_vkGetPhysicalDeviceProperties2)
         get_instance_proc_addr(native_instance, "vkGetPhysicalDeviceProperties2");
   VkPhysicalDeviceProperties properties;
   VkDriverId driver_id = 0;

   memset(&properties, 0, sizeof(properties));

   if (get_properties2) {
      VkPhysicalDeviceDriverProperties driver = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 properties2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &driver,
      };

      get_properties2(native_device, &properties2);
      properties = properties2.properties;
      driver_id = driver.driverID;
   } else {
      PFN_vkGetPhysicalDeviceProperties get_properties =
         (PFN_vkGetPhysicalDeviceProperties)
            get_instance_proc_addr(native_instance, "vkGetPhysicalDeviceProperties");

      if (!get_properties)
         return false;
      get_properties(native_device, &properties);
   }

   if (name && name_size)
      snprintf(name, name_size, "%s", properties.deviceName);

   return wrapper_gpu_is_mali(properties.vendorID, driver_id, properties.deviceName);
}

/* Vulkan 1.3 lowering (dynamic rendering, synchronization2, ... on top of a
 * 1.1/1.2 driver). It exists for a driver that does not have 1.3 and is only
 * ever switched on for such a driver: one that has 1.3 itself always has its
 * own entry points called, whatever WRAPPER_EMULATE_VULKAN_1_3 says. */
static bool
wrapper_plan_vulkan13(const struct wrapper_physical_device *pdevice)
{
   const uint32_t native = pdevice->properties2.properties.apiVersion;
   const char *env = getenv(WRAPPER_ENV_EMULATE_VULKAN_1_3);

   if (native >= VK_API_VERSION_1_3) {
      WRAPPER_LOG(info, "Vulkan 1.3: native (driver reports %u.%u), nothing is emulated",
                  VK_API_VERSION_MAJOR(native), VK_API_VERSION_MINOR(native));
      return false;
   }

   if (!WRAPPER_CONFIG_VULKAN13_EMULATION || !env || !atoi(env))
      return false;

   WRAPPER_LOG(info, "Vulkan 1.3: lowering core 1.3 calls for a %u.%u driver "
                     "(WRAPPER_EMULATE_VULKAN_1_3)",
               VK_API_VERSION_MAJOR(native), VK_API_VERSION_MINOR(native));
   return true;
}

/* VK_KHR_map_memory2 and VK_EXT_map_memory_placed. The driver's own are used
 * when it has them. Otherwise the wrapper provides them: map_memory2 is a thin
 * layer over vkMapMemory, placed maps need the dma-buf backing (the wrapper maps
 * the buffer itself, at the address the application chose). */
static void
wrapper_plan_map_memory(struct wrapper_physical_device *pdevice, bool dmabuf_memory,
                        bool disabled)
{
   const struct vk_device_extension_table *base_ext = &pdevice->base_supported_extensions;
   const struct vk_features *base = &pdevice->base_supported_features;
   struct vk_device_extension_table *ext = &pdevice->vk.supported_extensions;
   struct vk_features *sup = &pdevice->vk.supported_features;

   pdevice->emulate_map_placed = false;

   if (disabled) {
      WRAPPER_LOG(info, "Disabling VK_EXT_map_memory_placed and VK_KHR_map_memory2");
      ext->EXT_map_memory_placed = false;
      ext->KHR_map_memory2 = false;
      sup->memoryMapPlaced = false;
      sup->memoryUnmapReserve = false;
      return;
   }

   if (base_ext->EXT_map_memory_placed && base_ext->KHR_map_memory2 && base->memoryMapPlaced) {
      WRAPPER_LOG(info, "VK_EXT_map_memory_placed: native");
      return;
   }

   if (!base_ext->KHR_map_memory2) {
      WRAPPER_LOG(info, "VK_KHR_map_memory2: provided by the wrapper");
      ext->KHR_map_memory2 = true;
   }

   if (dmabuf_memory) {
      WRAPPER_LOG(info, "VK_EXT_map_memory_placed: provided by the wrapper (dma-buf memory)");
      ext->EXT_map_memory_placed = true;
      sup->memoryMapPlaced = true;
      sup->memoryUnmapReserve = true;
      pdevice->emulate_map_placed = true;
   } else {
      WRAPPER_LOG(info, "VK_EXT_map_memory_placed: not offered (nothing to back it)");
      ext->EXT_map_memory_placed = false;
      sup->memoryMapPlaced = false;
      sup->memoryUnmapReserve = false;
   }
}

/* vkEnumerateInstanceExtensionProperties / vkEnumerateDeviceExtensionProperties
 * from the wrapper's own table of what an application may use. Mesa's common
 * enumeration also asks an Android allow-list (ANDROID_STRICT builds) that knows
 * nothing newer than the Android release it was written for, and leaves out the
 * extensions the driver really has (VK_KHR_maintenance5, ...); see
 * WRAPPER_CONFIG_EXT_LIST_FROM_SUPPORTED_TABLE. The two-call contract is the
 * specification's: no array asks for the count; an array that is too short gets
 * what fits and VK_INCOMPLETE. */
VkResult
wrapper_enumerate_extension_flags(const bool *supported,
                                  const VkExtensionProperties *props,
                                  uint32_t count,
                                  uint32_t *pPropertyCount,
                                  VkExtensionProperties *pProperties)
{
   const uint32_t room = pProperties ? *pPropertyCount : 0;
   uint32_t total = 0;

   for (uint32_t i = 0; i < count; i++) {
      if (!supported[i])
         continue;

      if (total < room)
         pProperties[total] = props[i];
      total++;
   }

   if (!pProperties) {
      *pPropertyCount = total;
      return VK_SUCCESS;
   }

   if (total > room) {
      *pPropertyCount = room;
      return VK_INCOMPLETE;
   }

   *pPropertyCount = total;
   return VK_SUCCESS;
}

static VkResult
wrapper_setup_device_extensions(struct wrapper_physical_device *pdevice) {
   struct vk_device_extension_table *exts = &pdevice->vk.supported_extensions;
   VkExtensionProperties *pdevice_extensions;
   uint32_t pdevice_extension_count = 0;
   VkResult result;

   result = pdevice->dispatch_table.EnumerateDeviceExtensionProperties(
      pdevice->dispatch_handle, NULL, &pdevice_extension_count, NULL);
   if (result != VK_SUCCESS)
      return result;

   /* The list lives on the heap: it is as long as the driver says, however many
    * extensions that is, and a table of a few hundred entries is not something to
    * put on the stack of whichever thread enumerates the devices first. */
   pdevice_extensions = malloc((pdevice_extension_count + 1) * sizeof(*pdevice_extensions));
   if (!pdevice_extensions)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   result = pdevice->dispatch_table.EnumerateDeviceExtensionProperties(
      pdevice->dispatch_handle, NULL, &pdevice_extension_count, pdevice_extensions);

   /* VK_INCOMPLETE only means the list grew between the two calls; the entries
    * it did return are valid. */
   if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
      free(pdevice_extensions);
      return result;
   }

   *exts = wrapper_device_extensions;

   for (uint32_t i = 0; i < pdevice_extension_count; i++) {
      int idx;
      for (idx = 0; idx < VK_DEVICE_EXTENSION_COUNT; idx++) {
         if (strcmp(vk_device_extensions[idx].extensionName,
                     pdevice_extensions[i].extensionName) == 0)
            break;
      }

      /* An extension this build has no table slot for can be neither listed nor
       * enabled (the Mesa runtime refuses a name it does not know). It is named
       * here so a vk.xml that is older than the driver shows in the log. */
      if (idx >= VK_DEVICE_EXTENSION_COUNT) {
         WRAPPER_LOG(info, "Driver extension %s (revision %u) is not in this build's "
                           "extension table: not reported",
                     pdevice_extensions[i].extensionName,
                     pdevice_extensions[i].specVersion);
         continue;
      }

      if (wrapper_filter_extensions.extensions[idx]) {
         WRAPPER_LOG(info, "Driver extension %s is hidden on purpose: the swapchain "
                           "is the wrapper's own and does not implement it",
                     pdevice_extensions[i].extensionName);
         continue;
      }

      pdevice->base_supported_extensions.extensions[idx] =
         exts->extensions[idx] = true;
   }

   free(pdevice_extensions);

   exts->KHR_present_wait = exts->KHR_timeline_semaphore;

   return VK_SUCCESS;
}

/* What the application is told, set against what the driver has (log level
 * "info", once per physical device, after every policy has run). The extensions
 * the driver lists but this build cannot represent, and the ones hidden because
 * the wrapper's own swapchain replaces them, were named while the driver's list
 * was read (wrapper_setup_device_extensions); every other difference is named
 * here. */
static void
wrapper_log_extension_report(const struct wrapper_physical_device *pdevice)
{
   uint32_t reported = 0, hidden = 0, provided = 0;

   if (!WRAPPER_CONFIG_EXT_REPORT_LOG || !WRAPPER_LOG_LEVEL(info))
      return;

   for (int i = 0; i < VK_DEVICE_EXTENSION_COUNT; i++) {
      const bool from_driver = pdevice->base_supported_extensions.extensions[i];
      const bool listed = pdevice->vk.supported_extensions.extensions[i];

      if (listed)
         reported++;

      if (from_driver && !listed) {
         hidden++;
         WRAPPER_LOG(info, "  driver has %s, not reported (WRAPPER_EXTENSION_BLACKLIST "
                           "or a policy line above)",
                     vk_device_extensions[i].extensionName);
      } else if (!from_driver && listed) {
         provided++;
         WRAPPER_LOG(info, "  %s is provided by the wrapper (the driver lacks it)",
                     vk_device_extensions[i].extensionName);
      }
   }

   WRAPPER_LOG(info, "Device extensions: %u reported to the application, %u of them "
                     "the driver's own, %u provided by the wrapper, %u of the driver's "
                     "withheld by policy",
               reported, reported - provided, provided, hidden);
}

/* Strips leading and trailing white space in place; returns the first kept
 * character. */
static char *
wrapper_trim(char *s)
{
   char *end;

   while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')
      s++;

   end = s + strlen(s);
   while (end > s && (end[-1] == ' ' || end[-1] == '\t' ||
                      end[-1] == '\r' || end[-1] == '\n'))
      *--end = '\0';

   return s;
}

static void
wrapper_apply_device_extension_blacklist(struct wrapper_physical_device *physical_device) {
   const char *env = getenv("WRAPPER_EXTENSION_BLACKLIST");
   char *blacklist;
   char *saveptr = NULL;
   char *extension;

   if (!env)
      return;

   /* strtok() writes into the string it parses.  It used to be handed the
    * getenv() string itself, so after the first physical device the variable
    * had been cut down to its first entry and every later one (each retry of the
    * game creates a new instance) got a shorter blacklist.  Work on a copy. */
   blacklist = strdup(env);
   if (!blacklist)
      return;

   for (extension = strtok_r(blacklist, ",", &saveptr); extension != NULL;
        extension = strtok_r(NULL, ",", &saveptr)) {
      /* tolerate "VK_A, VK_B" */
      extension = wrapper_trim(extension);

      for (int i = 0; i < VK_DEVICE_EXTENSION_COUNT; i++) {
         /* Exact name.  A substring test blacklisted VK_KHR_swapchain whenever
          * VK_KHR_swapchain_mutable_format was listed, and so on. */
         if (strcmp(extension, vk_device_extensions[i].extensionName) == 0) {
            WRAPPER_LOG(info, "Blacklisting extension %s", extension);
            physical_device->vk.supported_extensions.extensions[i] = false;
         }
      }
   }

   free(blacklist);
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
wrapper_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(vk_physical_device, pdevice, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(pdevice->instance, pName);
}

VkResult enumerate_physical_device(struct vk_instance *_instance)
{
   struct wrapper_instance *instance = (struct wrapper_instance *)_instance;
   VkPhysicalDevice *physical_devices;
   uint32_t physical_device_count;
   static int wrapper_disable_placed = -1;
   static int wrapper_disable_present_wait = -1;
   VkResult result;

   result = instance->dispatch_table.EnumeratePhysicalDevices(
      instance->dispatch_handle, &physical_device_count, NULL);

   if (result != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to retrieve physical devices count, res %d", result);
      return result;
   }

   /* malloc(0) may legitimately return NULL, so always ask for one entry; and
    * a failed malloc used to be written through unchecked. */
   physical_devices = malloc((physical_device_count ? physical_device_count : 1) *
                             sizeof(VkPhysicalDevice));
   if (!physical_devices)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   result = instance->dispatch_table.EnumeratePhysicalDevices(
      instance->dispatch_handle, &physical_device_count, physical_devices);
      
   /* VK_INCOMPLETE: another device appeared since the count query; the
    * physical_device_count entries that were written are valid. */
   if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
      WRAPPER_LOG(error, "Failed to enumerate physical devices, res %d", result);
      free(physical_devices);
      return result;
   }
   
   for (int i = 0; i < physical_device_count; i++) {
      PFN_vkGetInstanceProcAddr get_instance_proc_addr =
         instance->dispatch_table.GetInstanceProcAddr;
      struct wrapper_physical_device *pdevice;

      /* Only Arm Mali GPUs are accepted. What the native driver reports decides,
       * before anything is allocated for the device. */
      if (WRAPPER_CONFIG_MALI_ONLY) {
         char gpu_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];

         if (!wrapper_native_gpu_is_mali(get_instance_proc_addr, instance->dispatch_handle,
                                         physical_devices[i], gpu_name, sizeof(gpu_name))) {
            WRAPPER_LOG(info, "Ignoring GPU '%s': this wrapper works with Arm Mali GPUs only",
                        gpu_name);
            continue;
         }
      }

      pdevice = vk_zalloc(&_instance->alloc, sizeof(*pdevice), 8,
                          VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
      if (!pdevice) {
         free(physical_devices);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

      struct vk_physical_device_dispatch_table dispatch_table;
      vk_physical_device_dispatch_table_from_entrypoints(
         &dispatch_table, &wrapper_physical_device_entrypoints, true);
      vk_physical_device_dispatch_table_from_entrypoints(
         &dispatch_table, &wsi_physical_device_entrypoints, false);
      vk_physical_device_dispatch_table_from_entrypoints(
         &dispatch_table, &wrapper_physical_device_trampolines, false);

      result = vk_physical_device_init(&pdevice->vk,
                                       &instance->vk,
                                       NULL, NULL, NULL,
                                       &dispatch_table);
      if (result != VK_SUCCESS) {
         vk_free(&_instance->alloc, pdevice);
         free(physical_devices);
         return result;
      }

      pdevice->instance = instance;
      pdevice->dispatch_handle = physical_devices[i];
      for (int heap = 0; heap < WRAPPER_DMA_HEAP_COUNT; heap++)
         pdevice->dma_heap_fd[heap] = -1;

      vk_physical_device_dispatch_table_load(&pdevice->dispatch_table,
                                             get_instance_proc_addr,
                                             instance->dispatch_handle);

	  if (wrapper_disable_placed == -1)
          wrapper_disable_placed = getenv("WRAPPER_DISABLE_PLACED") ? atoi(getenv("WRAPPER_DISABLE_PLACED")) : 0;

      if (wrapper_disable_present_wait == -1)
         wrapper_disable_present_wait = getenv("WRAPPER_DISABLE_PRESENT_WAIT") && atoi(getenv("WRAPPER_DISABLE_PRESENT_WAIT"));

      /* Without the driver's extension list the device would be advertised with
       * no extensions at all (not even VK_KHR_swapchain); fail the enumeration
       * instead of silently carrying on. */
      result = wrapper_setup_device_extensions(pdevice);
      if (result != VK_SUCCESS) {
         WRAPPER_LOG(error, "Failed to query device extensions, res %d", result);
         vk_physical_device_finish(&pdevice->vk);
         vk_free(&_instance->alloc, pdevice);
         free(physical_devices);
         return result;
      }
      wrapper_apply_device_extension_blacklist(pdevice);
      wrapper_setup_device_features(pdevice);

      struct vk_features *supported_features = &pdevice->vk.supported_features;
      pdevice->base_supported_features = *supported_features;
      supported_features->presentId = true;
      /* Do not fabricate core rasterization features here. The emulation
       * planner below advertises only features with an implementation. */

      /* Host-visible memory is backed by dma-bufs (wrapper_device_memory.c); the
       * placed-map extension is only as good as that backing. */
      const bool dmabuf_memory = wrapper_memory_init_physical(pdevice);

      wrapper_plan_map_memory(pdevice, dmabuf_memory, wrapper_disable_placed != 0);
      /* decided before anything (WSI included) asks for the memory types */
      wrapper_memory_plan_split(pdevice);
      /* Hidden capabilities cannot be inferred from a vendor ID, and exposing
       * a new extension can change client feature selection. Keep this generic
       * emulation opt-in and activate it only when the base driver lacks the
       * native extension. */
      pdevice->emulate_imageless_framebuffer =
         getenv("WRAPPER_EMULATE_IMAGELESS_FRAMEBUFFER") &&
         atoi(getenv("WRAPPER_EMULATE_IMAGELESS_FRAMEBUFFER")) &&
         !pdevice->base_supported_extensions.KHR_imageless_framebuffer;
      if (pdevice->emulate_imageless_framebuffer) {
         WRAPPER_LOG(info, "Emulating VK_KHR_imageless_framebuffer");
         pdevice->vk.supported_extensions.KHR_imageless_framebuffer = true;
         supported_features->imagelessFramebuffer = true;
      }
      if (wrapper_disable_present_wait) {
         WRAPPER_LOG(info, "Disabling present wait");
         supported_features->presentWait = false;
         pdevice->vk.supported_extensions.KHR_present_wait = false;
      } else {
         supported_features->presentWait = supported_features->timelineSemaphore;
      }
      supported_features->swapchainMaintenance1 = true;
      supported_features->imageCompressionControlSwapchain = false;
      
      result = wsi_device_init(&pdevice->wsi_device,
                               wrapper_physical_device_to_handle(pdevice),
                               wrapper_wsi_proc_addr, &_instance->alloc, -1,
                               NULL, &(struct wsi_device_options){});
      if (result != VK_SUCCESS) {
         wrapper_memory_finish_physical(pdevice);
         vk_physical_device_finish(&pdevice->vk);
         vk_free(&_instance->alloc, pdevice);
         free(physical_devices);
         return result;
      }
      pdevice->vk.wsi_device = &pdevice->wsi_device;
      pdevice->wsi_device.force_bgra8_unorm_first = true;

      pdevice->driver_properties = (VkPhysicalDeviceDriverProperties) {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
      };
      pdevice->properties2 = (VkPhysicalDeviceProperties2) {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &pdevice->driver_properties,
      };
      pdevice->dispatch_table.GetPhysicalDeviceProperties2(
         pdevice->dispatch_handle, &pdevice->properties2);

      /* The driver's own VK_EXT_multi_draw limit, for the multi-draw engine. */
      pdevice->native_max_multi_draw_count = 0;
      if (pdevice->base_supported_extensions.EXT_multi_draw) {
         VkPhysicalDeviceMultiDrawPropertiesEXT multi_draw = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT,
         };
         VkPhysicalDeviceProperties2 multi_draw_p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &multi_draw,
         };

         pdevice->dispatch_table.GetPhysicalDeviceProperties2(
            pdevice->dispatch_handle, &multi_draw_p2);
         pdevice->native_max_multi_draw_count = multi_draw.maxMultiDrawCount;
      }

      pdevice->is_mali = wrapper_gpu_is_mali(pdevice->properties2.properties.vendorID,
                                             pdevice->driver_properties.driverID,
                                             pdevice->properties2.properties.deviceName);

      /* Raising the reported core version above the base ICD requires
       * substantial lowering. It is decided from the driver's own version and
       * is never done for a driver that has 1.3 itself. */
      pdevice->emulate_vulkan13 = wrapper_plan_vulkan13(pdevice);
         
      pdevice->dispatch_table.GetPhysicalDeviceMemoryProperties(
         pdevice->dispatch_handle, &pdevice->memory_properties);

     WRAPPER_LOG(info, "GPU Name: %s", pdevice->properties2.properties.deviceName);
      if (WRAPPER_LOG_LEVEL(info)) {
         /* get_driver_version() returns a malloc()ed string; it used to be
          * passed straight to the log and leaked (and could be NULL). */
         char *driver_version_str =
            get_driver_version(pdevice->properties2.properties.driverVersion);
         WRAPPER_LOG(info, "Driver Version: %s",
                     driver_version_str ? driver_version_str : "unknown");
         free(driver_version_str);
      }

      const char *app_name = instance->vk.app_info.app_name
         ? instance->vk.app_info.app_name : "wrapper";

      const char *engine_name = instance->vk.app_info.engine_name
         ? instance->vk.app_info.engine_name : "wrapper";
      pdevice->wsi_device.engine_name = engine_name;

      const uint32_t engine_version = instance->vk.app_info.engine_version;
      const uint32_t driver_version = pdevice->properties2.properties.driverVersion;

      /* DXVK forces hostQueryReset on from D3D_FEATURE_LEVEL_9_1 up, so a driver
       * without it gets no D3D11 device at any level.  Gated on the driver
       * rather than on the engine name: the base-lacks guard already limits
       * this to drivers that need it, and the default is on only for the driver
       * it was validated against.  WRAPPER_EMULATE_HOST_QUERY_RESET is the
       * tri-state override -- unset follows the driver default, true opts
       * another driver in, false is the kill switch. */
      const bool nvidia_proprietary =
         pdevice->driver_properties.driverID == VK_DRIVER_ID_NVIDIA_PROPRIETARY;

      if (!pdevice->base_supported_features.hostQueryReset &&
          debug_get_bool_option("WRAPPER_EMULATE_HOST_QUERY_RESET",
                                nvidia_proprietary)) {
         WRAPPER_LOG(info, "Emulating VK_EXT_host_query_reset "
                           "(base driver lacks it; resets go through a command buffer)");
         pdevice->vk.supported_extensions.EXT_host_query_reset = true;
         supported_features->hostQueryReset = true;
      }

      /* HACK: Specific prop drivers workarounds for Adreno and Mali GPUs */
      
      if (pdevice->driver_properties.driverID == VK_DRIVER_ID_QUALCOMM_PROPRIETARY) {
         if (strstr(engine_name, "DXVK")) {
            WRAPPER_LOG(info, "Disabling VK_EXT_line_rasterization");
            pdevice->vk.supported_extensions.EXT_line_rasterization = false;	
            if (engine_version >= VK_MAKE_VERSION(2, 7, 0)) {
               WRAPPER_LOG(info, "Faking VK_KHR_pipeline_library");
               pdevice->vk.supported_extensions.KHR_pipeline_library = true;
            }
         }
         
         if (driver_version > VK_MAKE_VERSION(512, 744, 0) &&
             strstr(app_name, "clvk")) {
            WRAPPER_LOG(info, "Disabling globalPriorityQueue feature");
            supported_features->globalPriorityQuery = false;    
         }

         WRAPPER_LOG(info, "Disabling VK_KHR_shader_float_controls");
         pdevice->vk.supported_extensions.KHR_shader_float_controls = false;
      }

      /* Arm Mali. The driver is asked first: what it has is used exactly as it
       * reports it, and only what it lacks is made up here, with a log line each
       * time, so a claim that nothing backs never goes unnoticed. */
      if (pdevice->is_mali) {
         const struct vk_features *base_f = &pdevice->base_supported_features;
         const struct vk_device_extension_table *base_e = &pdevice->base_supported_extensions;
         struct vk_device_extension_table *sup_e = &pdevice->vk.supported_extensions;
         bool is_dxvk = strstr(engine_name, "DXVK");
         bool is_vkd3d = strstr(engine_name, "vkd3d");
         bool is_d3d = is_dxvk || is_vkd3d;
         pdevice->is_vkd3d = is_vkd3d;
         if (is_d3d) {
            if (!base_e->EXT_robustness2 || !base_f->robustBufferAccess2 ||
                !base_f->nullDescriptor) {
               WRAPPER_LOG(info, "Faking VK_EXT_robustness2 for engine '%s' "
                                 "(driver: extension=%d robustBufferAccess2=%d nullDescriptor=%d)",
                           engine_name, base_e->EXT_robustness2,
                           base_f->robustBufferAccess2, base_f->nullDescriptor);
               sup_e->EXT_robustness2 = true;
               supported_features->robustBufferAccess2 = true;
               supported_features->nullDescriptor = true;
            }
            if (is_dxvk && engine_version >= VK_MAKE_VERSION(2, 7, 0) &&
                !base_e->KHR_pipeline_library) {
               WRAPPER_LOG(info, "Faking VK_KHR_pipeline_library");
               sup_e->KHR_pipeline_library = true;
            }
            if (!base_f->extendedDynamicState || !base_f->extendedDynamicState2) {
               WRAPPER_LOG(info, "Faking extendedDynamicState/extendedDynamicState2 feature bits "
                                 "(driver: eds=%d eds2=%d)",
                           base_f->extendedDynamicState, base_f->extendedDynamicState2);
               supported_features->extendedDynamicState = true;
               supported_features->extendedDynamicState2 = true;
            }
            if (!base_f->dualSrcBlend) {
               /* Not emulated: there is no way to blend with a second shader
                * output without hardware support. Reported only so that the
                * engine starts; SRC1 blend factors are undefined on this GPU. */
               WRAPPER_LOG(info, "dualSrcBlend: the driver lacks it; reported to '%s' so it "
                                 "starts, SRC1 blend factors are NOT emulated", engine_name);
               supported_features->dualSrcBlend = true;
            }
            /* multiDrawIndirect is decided by the emulation planner. */
         }
         /* The two names of the divisor extension are one extension: both are
          * offered, the device-side filter forwards whichever alias the driver
          * has and process_pnext_chain aliases the feature struct to match.
          * Only a driver with neither (Mali r44) is spoofed, purely to get vkd3d
          * past its requirement check. */
         if (!base_e->EXT_vertex_attribute_divisor && !base_e->KHR_vertex_attribute_divisor)
            WRAPPER_LOG(info, "Spoofing VK_EXT/KHR_vertex_attribute_divisor (driver has neither)");
         sup_e->EXT_vertex_attribute_divisor = true;
         sup_e->KHR_vertex_attribute_divisor = true;
         /* Two workarounds from the r44 / r51 days hid extensions the driver has.
          * What the driver reports is reported (WRAPPER_CONFIG_MALI_HIDE_*). */
#if WRAPPER_CONFIG_MALI_HIDE_CALIBRATED_TIMESTAMPS
         if (base_e->EXT_calibrated_timestamps) {
            WRAPPER_LOG(info, "Disabling VK_EXT_calibrated_timestamps");
            sup_e->EXT_calibrated_timestamps = false;
         }
#endif
#if WRAPPER_CONFIG_MALI_HIDE_EDS_FOR_NON_D3D
         if (!is_d3d) {
            WRAPPER_LOG(info, "Disabling VK_EXT_extended_dynamic_state and VK_EXT_extended_dynamic_state2");
            sup_e->EXT_extended_dynamic_state = false;
            sup_e->EXT_extended_dynamic_state2 = false;
         }
#endif
      }

      /* Samsung Xclipse: vkd3d 3.x needs VK_EXT_dynamic_rendering_unused_attachments
       * for correct rendering (draws with unused/mismatched render targets get
       * dropped -> objects vanish, e.g. the player character), but Xclipse doesn't
       * expose it. Advertise it -- it is a validation relaxation the RDNA driver
       * tolerates; the feature is faked in Features2 and the struct is unlinked from
       * the real CreateDevice pNext. */
      if (pdevice->driver_properties.driverID == VK_DRIVER_ID_SAMSUNG_PROPRIETARY) {
         bool samsung_d3d = strstr(engine_name, "DXVK") || strstr(engine_name, "vkd3d");
         pdevice->is_vkd3d = strstr(engine_name, "vkd3d") != NULL;
         if (samsung_d3d &&
             !pdevice->base_supported_extensions.EXT_dynamic_rendering_unused_attachments) {
            WRAPPER_LOG(info, "Faking VK_EXT_dynamic_rendering_unused_attachments for Xclipse");
            pdevice->vk.supported_extensions.EXT_dynamic_rendering_unused_attachments = true;
         }
      }

      /* DXVK > 2.4.1 requires VK_KHR_maintenance5. Some drivers (e.g. Xclipse)
       * don't expose it. Emulate it for any D3D client whose base driver lacks
       * it (NOT Samsung-gated -- the base-lacks guard limits it to drivers that
       * actually need it). Feature faked in Features2, struct unlinked from the
       * real CreateDevice, entrypoints implemented in wrapper_device.c. */
      {
         bool is_d3d = strstr(engine_name, "DXVK") || strstr(engine_name, "vkd3d");
         if (is_d3d && !pdevice->base_supported_extensions.KHR_maintenance5) {
            WRAPPER_LOG(info, "Faking VK_KHR_maintenance5 (base driver lacks it)");
            pdevice->vk.supported_extensions.KHR_maintenance5 = true;
         }
      }

      /* VK_KHR_push_descriptor: vkd3d/DXVK effectively require it, but some
       * drivers (e.g. Mali r44) don't expose it. Advertise + emulate it for D3D
       * clients whose base driver lacks it. maxPushDescriptors is reported in
       * wrapper_GetPhysicalDeviceProperties2; the entrypoints are emulated in
       * wrapper_device.c. */
      {
         bool is_d3d = strstr(engine_name, "DXVK") || strstr(engine_name, "vkd3d");
         if (is_d3d && !pdevice->base_supported_extensions.KHR_push_descriptor) {
            WRAPPER_LOG(info, "Faking VK_KHR_push_descriptor (base driver lacks it)");
            pdevice->vk.supported_extensions.KHR_push_descriptor = true;
         }
      }

      /* Compute the final feature plan only after native capabilities,
       * extension filtering and per-driver policy have settled. */
      wrapper_emu_init_physical(pdevice);

      wrapper_log_extension_report(pdevice);

      list_addtail(&pdevice->vk.link, &_instance->physical_devices.list);
   }

   free(physical_devices);

   return VK_SUCCESS;
}

void destroy_physical_device(struct vk_physical_device *pdevice) {
   VK_FROM_HANDLE(wrapper_physical_device, wpdevice,
                  vk_physical_device_to_handle(pdevice));
   wrapper_memory_finish_physical(wpdevice);
   wsi_device_finish(pdevice->wsi_device, &pdevice->instance->alloc);
   vk_physical_device_finish(pdevice);
   vk_free(&pdevice->instance->alloc, pdevice);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_EnumerateDeviceExtensionProperties(VkPhysicalDevice physicalDevice,
                                           const char* pLayerName,
                                           uint32_t* pPropertyCount,
                                           VkExtensionProperties* pProperties)
{
#if WRAPPER_CONFIG_EXT_LIST_FROM_SUPPORTED_TABLE
   /* pLayerName is for layers; an ICD is never asked for one (the common code
    * ignores it too). */
   VK_FROM_HANDLE(vk_physical_device, pdevice, physicalDevice);

   (void)pLayerName;
   return wrapper_enumerate_extension_flags(pdevice->supported_extensions.extensions,
                                            vk_device_extensions,
                                            VK_DEVICE_EXTENSION_COUNT,
                                            pPropertyCount, pProperties);
#else
   return vk_common_EnumerateDeviceExtensionProperties(physicalDevice,
                                                       pLayerName,
                                                       pPropertyCount,
                                                       pProperties);
#endif
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceFeatures(VkPhysicalDevice physicalDevice,
                                  VkPhysicalDeviceFeatures* pFeatures) 
{
   return vk_common_GetPhysicalDeviceFeatures(physicalDevice, pFeatures);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceFeatures2(VkPhysicalDevice physicalDevice,
                                   VkPhysicalDeviceFeatures2* pFeatures) {
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   vk_common_GetPhysicalDeviceFeatures2(physicalDevice, pFeatures);

   if (pdevice->is_mali &&
       pdevice->vk.supported_extensions.EXT_robustness2) {
      vk_foreach_struct(s, pFeatures->pNext) {
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT) {
            VkPhysicalDeviceRobustness2FeaturesEXT *r2 =
               (VkPhysicalDeviceRobustness2FeaturesEXT *)s;
            /* robustBufferAccess2 and robustImageAccess2 were filled in from the
             * feature plan above (wrapper_emu.c): the driver's own, or backed.
             * nullDescriptor is backed by the canonical null resources
             * (wrapper_create_null_resources). */
            r2->nullDescriptor = VK_TRUE;
         }
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT) {
            ((VkPhysicalDeviceExtendedDynamicStateFeaturesEXT *)s)->extendedDynamicState = VK_TRUE;
         }
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT) {
            ((VkPhysicalDeviceExtendedDynamicState2FeaturesEXT *)s)->extendedDynamicState2 = VK_TRUE;
         }
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT) {
            VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT *vad =
               (VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT *)s;
            vad->vertexAttributeInstanceRateDivisor = VK_TRUE;
            vad->vertexAttributeInstanceRateZeroDivisor = VK_TRUE;
         }
      }
   }

   if (pdevice->driver_properties.driverID == VK_DRIVER_ID_SAMSUNG_PROPRIETARY) {
      vk_foreach_struct(s, pFeatures->pNext) {
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT &&
             pdevice->vk.supported_extensions.EXT_dynamic_rendering_unused_attachments)
            ((VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT *)s)
               ->dynamicRenderingUnusedAttachments = VK_TRUE;
         if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES &&
             pdevice->vk.supported_extensions.KHR_maintenance5)
            ((VkPhysicalDeviceMaintenance5Features *)s)->maintenance5 = VK_TRUE;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceProperties(VkPhysicalDevice physicalDevice,
                                    VkPhysicalDeviceProperties *pProperties)
{
   uint32_t device_id;
   uint32_t vendor_id;
   
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   pdevice->dispatch_table.GetPhysicalDeviceProperties(
      pdevice->dispatch_handle, pProperties);
   wrapper_emu_patch_limits(pdevice, &pProperties->limits);

   uint32_t api_version =
      wrapper_effective_api_version(pdevice, pProperties->apiVersion);

   wrapper_prefix_device_name(pProperties->deviceName, getenv("WRAPPER_DEVICE_NAME"));

   device_id = getenv("WRAPPER_DEVICE_ID") ? atoi(getenv("WRAPPER_DEVICE_ID")) : 0;
   vendor_id = getenv("WRAPPER_VENDOR_ID") ? atoi(getenv("WRAPPER_VENDOR_ID")) : 0;

   if (device_id > 0)
      pProperties->deviceID = device_id;

   if (vendor_id > 0)
      pProperties->vendorID = vendor_id;

   if (api_version > 0)
      pProperties->apiVersion = api_version;

   /* See wrapper_GetPhysicalDeviceProperties2: bump push constant size to the
    * DXVK-required minimum on Xclipse. */
   if (pdevice->driver_properties.driverID == VK_DRIVER_ID_SAMSUNG_PROPRIETARY &&
       pProperties->limits.maxPushConstantsSize < 256)
      pProperties->limits.maxPushConstantsSize = 256;
}

/* vkd3d's bindless model needs large UpdateAfterBind descriptor limits (D3D12
 * shader-visible heaps hold up to ~1M descriptors). Some drivers (e.g. Mali
 * r44) report only ~500k, so vkd3d aborts at bindless_state_init with
 * "Insufficient descriptor indexing support". Spoof the limits up to the D3D12
 * heap size for D3D clients. NOTE: unlike a feature toggle this is a REAL
 * hardware limit -- if the game actually binds more descriptors than the driver
 * can back, it will fault later (VK_EXT_device_fault will report where) rather
 * than being cleanly rejected here. Only bumps values that are below target. */
#define WRAPPER_D3D_BINDLESS_LIMIT (1u << 20)   /* 1048576 */
#define BUMP_UAB(p, t) do { \
   uint32_t _t = (t); \
   if ((p)->maxUpdateAfterBindDescriptorsInAllPools < _t)           (p)->maxUpdateAfterBindDescriptorsInAllPools = _t; \
   if ((p)->maxPerStageDescriptorUpdateAfterBindSamplers < _t)      (p)->maxPerStageDescriptorUpdateAfterBindSamplers = _t; \
   if ((p)->maxPerStageDescriptorUpdateAfterBindUniformBuffers < _t)(p)->maxPerStageDescriptorUpdateAfterBindUniformBuffers = _t; \
   if ((p)->maxPerStageDescriptorUpdateAfterBindStorageBuffers < _t)(p)->maxPerStageDescriptorUpdateAfterBindStorageBuffers = _t; \
   if ((p)->maxPerStageDescriptorUpdateAfterBindSampledImages < _t) (p)->maxPerStageDescriptorUpdateAfterBindSampledImages = _t; \
   if ((p)->maxPerStageDescriptorUpdateAfterBindStorageImages < _t) (p)->maxPerStageDescriptorUpdateAfterBindStorageImages = _t; \
   if ((p)->maxPerStageUpdateAfterBindResources < _t)              (p)->maxPerStageUpdateAfterBindResources = _t; \
   if ((p)->maxDescriptorSetUpdateAfterBindSamplers < _t)          (p)->maxDescriptorSetUpdateAfterBindSamplers = _t; \
   if ((p)->maxDescriptorSetUpdateAfterBindUniformBuffers < _t)    (p)->maxDescriptorSetUpdateAfterBindUniformBuffers = _t; \
   if ((p)->maxDescriptorSetUpdateAfterBindStorageBuffers < _t)    (p)->maxDescriptorSetUpdateAfterBindStorageBuffers = _t; \
   if ((p)->maxDescriptorSetUpdateAfterBindSampledImages < _t)     (p)->maxDescriptorSetUpdateAfterBindSampledImages = _t; \
   if ((p)->maxDescriptorSetUpdateAfterBindStorageImages < _t)     (p)->maxDescriptorSetUpdateAfterBindStorageImages = _t; \
} while (0)

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceProperties2(VkPhysicalDevice physicalDevice,
                                     VkPhysicalDeviceProperties2* pProperties)
{
   uint32_t device_id;
   uint32_t vendor_id;
   uint32_t driver_id;

   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   pdevice->dispatch_table.GetPhysicalDeviceProperties2(
      pdevice->dispatch_handle, pProperties);
   wrapper_emu_patch_limits(pdevice, &pProperties->properties.limits);

   uint32_t api_version = wrapper_effective_api_version(
      pdevice, pProperties->properties.apiVersion);

   const char *eng = pdevice->instance->vk.app_info.engine_name;
   bool is_d3d = eng && (strstr(eng, "DXVK") || strstr(eng, "vkd3d"));

   wrapper_prefix_device_name(pProperties->properties.deviceName,
                              getenv("WRAPPER_DEVICE_NAME"));

   device_id = getenv("WRAPPER_DEVICE_ID") ? atoi(getenv("WRAPPER_DEVICE_ID")) : 0;
   vendor_id = getenv("WRAPPER_VENDOR_ID") ? atoi(getenv("WRAPPER_VENDOR_ID")) : 0;
   
   if (device_id > 0)
      pProperties->properties.deviceID = device_id;
   
   if (vendor_id > 0)
      pProperties->properties.vendorID = vendor_id;

   if (api_version > 0)
      pProperties->properties.apiVersion = api_version;

   /* DXVK 2.6+ requires maxPushConstantsSize >= 256 (its unified "push data"
    * model) and skips the adapter otherwise. Xclipse reports less; the RDNA
    * hardware underneath handles 256 (desktop AMD reports it), Samsung's driver
    * just reports conservatively -- bump it so DXVK proceeds. NOTE: unlike the
    * extension fakes, this is a real driver limit; if the driver enforces it in
    * vkCreatePipelineLayout this will surface as pipeline-creation failures. */
   if (pdevice->driver_properties.driverID == VK_DRIVER_ID_SAMSUNG_PROPRIETARY &&
       pProperties->properties.limits.maxPushConstantsSize < 256)
      pProperties->properties.limits.maxPushConstantsSize = 256;

   vk_foreach_struct(prop, pProperties->pNext) {
      switch (prop->sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT:
      {
         VkPhysicalDeviceVertexAttributeDivisorPropertiesKHR khr_vad = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR,
         };
         VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &khr_vad,
         };
         pdevice->dispatch_table.GetPhysicalDeviceProperties2(
            pdevice->dispatch_handle, &p2);
         ((VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT *)prop)->maxVertexAttribDivisor =
            khr_vad.maxVertexAttribDivisor;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT:
      {
         /* Only when the wrapper stands in for VK_EXT_multi_draw; a driver that
          * has the extension already filled in its own limit. */
         if (pdevice->emu.multi_draw_ext)
            ((VkPhysicalDeviceMultiDrawPropertiesEXT *)prop)->maxMultiDrawCount =
               WRAPPER_CONFIG_MULTIDRAW_ADVERTISED_MAX_COUNT;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT:
      {
         VkPhysicalDeviceMapMemoryPlacedPropertiesEXT *placed_prop =
               (VkPhysicalDeviceMapMemoryPlacedPropertiesEXT *)prop;
         uint64_t os_page_size;
         os_get_page_size(&os_page_size);
         placed_prop->minPlacedMemoryMapAlignment = os_page_size;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES_EXT:
      {
      	 VkPhysicalDeviceTexelBufferAlignmentPropertiesEXT *texel_prop =
      	      (VkPhysicalDeviceTexelBufferAlignmentPropertiesEXT *)prop;
      	 texel_prop->storageTexelBufferOffsetAlignmentBytes = 1;
      	 texel_prop->uniformTexelBufferOffsetAlignmentBytes = 1;
      	 break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES:
      {
         /* Only override when we're faking the extension; if the base driver has
          * it natively it already filled a real limit. */
         if (pdevice->vk.supported_extensions.KHR_push_descriptor &&
             !pdevice->base_supported_extensions.KHR_push_descriptor)
            ((VkPhysicalDevicePushDescriptorProperties *)prop)->maxPushDescriptors =
               WRAPPER_MAX_PUSH_DESCRIPTORS;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES_KHR:
      {
         if (pdevice->driver_properties.driverID != VK_DRIVER_ID_QUALCOMM_PROPRIETARY)
            break;
            
         VkPhysicalDeviceFloatControlsPropertiesKHR *float_prop =
              (VkPhysicalDeviceFloatControlsPropertiesKHR *)prop;
         
         float_prop->denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
         float_prop->roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;     
         float_prop->shaderDenormFlushToZeroFloat16 = false;
         float_prop->shaderDenormFlushToZeroFloat32 = false;
         float_prop->shaderRoundingModeRTEFloat16 = false;
         float_prop->shaderRoundingModeRTEFloat32 = false;
         float_prop->shaderSignedZeroInfNanPreserveFloat16 = false;
         float_prop->shaderSignedZeroInfNanPreserveFloat32 = false;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES:
      {
         VkPhysicalDeviceVulkan11Properties *vk11_prop =
              (VkPhysicalDeviceVulkan11Properties *)prop;
         vk11_prop->subgroupSupportedOperations = 0;
         vk11_prop->subgroupSupportedStages = 0;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES:
      {
         VkPhysicalDeviceVulkan12Properties *vk12_prop =
              (VkPhysicalDeviceVulkan12Properties *)prop;

         if (pdevice->driver_properties.driverID == VK_DRIVER_ID_QUALCOMM_PROPRIETARY) {
            vk12_prop->denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
            vk12_prop->roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
            vk12_prop->shaderDenormFlushToZeroFloat16 = false;
            vk12_prop->shaderDenormFlushToZeroFloat32 = false;
            vk12_prop->shaderRoundingModeRTEFloat16 = false;
            vk12_prop->shaderRoundingModeRTEFloat32 = false;
            vk12_prop->shaderSignedZeroInfNanPreserveFloat16 = false;
            vk12_prop->shaderSignedZeroInfNanPreserveFloat32 = false;
         }

         driver_id = getenv("WRAPPER_DRIVER_ID") ? atoi(getenv("WRAPPER_DRIVER_ID")) : 0;

         if (driver_id > 0)
         	vk12_prop->driverID = driver_id;
         
         snprintf(vk12_prop->driverInfo, sizeof(vk12_prop->driverInfo), "%u.%u.%u", 
            VK_VERSION_MAJOR(pProperties->properties.driverVersion),
            VK_VERSION_MINOR(pProperties->properties.driverVersion),
            VK_VERSION_PATCH(pProperties->properties.driverVersion));
         
         snprintf(vk12_prop->driverName, sizeof(vk12_prop->driverName), "Wrapper driver");

         /* Vulkan12Properties folds in the descriptor-indexing limits. */
         if (is_d3d)
            BUMP_UAB(vk12_prop, WRAPPER_D3D_BINDLESS_LIMIT);
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES:
      {
         if (is_d3d)
            BUMP_UAB((VkPhysicalDeviceDescriptorIndexingProperties *)prop,
                     WRAPPER_D3D_BINDLESS_LIMIT);
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES:
      {
         VkPhysicalDeviceVulkan13Properties *vk13_prop =
              (VkPhysicalDeviceVulkan13Properties *)prop;
         vk13_prop->storageTexelBufferOffsetAlignmentBytes = 1;
         vk13_prop->uniformTexelBufferOffsetAlignmentBytes = 1;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES:
      {
         VkPhysicalDeviceSubgroupProperties *subgroup_prop =
              (VkPhysicalDeviceSubgroupProperties *)prop;
         subgroup_prop->supportedOperations = 0;
         subgroup_prop->supportedStages = 0;
         break;
      }
      default:
         break;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_GetPhysicalDeviceImageFormatProperties(VkPhysicalDevice physicalDevice,
                                                VkFormat format,
                                                VkImageType type,
                                                VkImageTiling tiling,
                                                VkImageUsageFlags usage,
                                                VkImageCreateFlags flags,
                                                VkImageFormatProperties *pProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   return pdevice->dispatch_table.GetPhysicalDeviceImageFormatProperties(
      pdevice->dispatch_handle, format, type, tiling, usage, flags, pProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_GetPhysicalDeviceImageFormatProperties2(VkPhysicalDevice physicalDevice,
                                                  const VkPhysicalDeviceImageFormatInfo2 *pInfo,
                                                  VkImageFormatProperties2 *pProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   return pdevice->dispatch_table.GetPhysicalDeviceImageFormatProperties2(
      pdevice->dispatch_handle, pInfo, pProperties);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceFormatProperties(VkPhysicalDevice physicalDevice,
                                           VkFormat format,
                                           VkFormatProperties *pProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   pdevice->dispatch_table.GetPhysicalDeviceFormatProperties(
      pdevice->dispatch_handle, format, pProperties);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice physicalDevice,
                                             VkFormat format,
                                             VkFormatProperties2 *pProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);
   pdevice->dispatch_table.GetPhysicalDeviceFormatProperties2(
      pdevice->dispatch_handle, format, pProperties);
}

VKAPI_ATTR void VKAPI_CALL
wrapper_GetPhysicalDeviceMemoryProperties(VkPhysicalDevice physicalDevice,
										  VkPhysicalDeviceMemoryProperties *pMemoryProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);

   static int wrapper_vmem_max_size = -1;
   
   pdevice->dispatch_table.GetPhysicalDeviceMemoryProperties(
      pdevice->dispatch_handle, pMemoryProperties);
   wrapper_memory_app_properties(pdevice, pMemoryProperties);

   if (wrapper_vmem_max_size == -1)
      wrapper_vmem_max_size = getenv("WRAPPER_VMEM_MAX_SIZE") ? atoi(getenv("WRAPPER_VMEM_MAX_SIZE")) : 0;

   if (wrapper_vmem_max_size > 0)
      pMemoryProperties->memoryHeaps[0].size = (VkDeviceSize)wrapper_vmem_max_size * 1048576;   
}

VKAPI_ATTR void VKAPI_CALL                                                                                      
wrapper_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice physicalDevice,
                                           VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(wrapper_physical_device, pdevice, physicalDevice);

   static int wrapper_vmem_max_size = -1;

   pdevice->dispatch_table.GetPhysicalDeviceMemoryProperties2(
      pdevice->dispatch_handle, pMemoryProperties);
   wrapper_memory_app_properties(pdevice, &pMemoryProperties->memoryProperties);

   if (wrapper_vmem_max_size == -1)
      wrapper_vmem_max_size = getenv("WRAPPER_VMEM_MAX_SIZE") ? atoi(getenv("WRAPPER_VMEM_MAX_SIZE")) : 0;

   if (wrapper_vmem_max_size > 0)
      pMemoryProperties->memoryProperties.memoryHeaps[0].size = (VkDeviceSize)wrapper_vmem_max_size * 1048576;
}
