#include <sys/stat.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wrapper_private.h"
#include "wrapper_config.h"
#include "wrapper_log.h"
#include "graphicsenv_hook.hpp"
#include "wrapper_entrypoints.h"
#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_dispatch_table.h"
#include "vk_extensions.h"
#include "util/macros.h"

const struct vk_instance_extension_table wrapper_instance_extensions = {
   .KHR_get_surface_capabilities2 = true,
   .EXT_surface_maintenance1 = true,
   .KHR_surface_protected_capabilities = true,
   .KHR_surface = true,
   .EXT_swapchain_colorspace = true,
#ifdef VK_USE_PLATFORM_ANDROID_KHR
   .KHR_android_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XCB_KHR
   .KHR_xcb_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   .KHR_xlib_surface = true,
#endif
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   .KHR_wayland_surface = true,
#endif
#ifdef VK_USE_PLATFORM_DISPLAY_KHR
   .KHR_display = true,
   .KHR_get_display_properties2 = true,
   .EXT_display_surface_counter = true,
   .EXT_acquire_drm_display = true,
   .EXT_direct_mode_display = true,
#endif
   .EXT_headless_surface = true,
};

#define WRAPPER_VALIDATION_LAYER "VK_LAYER_KHRONOS_validation"
#define WRAPPER_API_DUMP_LAYER   "VK_LAYER_LUNARG_api_dump"


static void *vulkan_library_handle;
static PFN_vkCreateInstance create_instance;
static PFN_vkGetInstanceProcAddr get_instance_proc_addr;
static PFN_vkEnumerateInstanceVersion enumerate_instance_version;
static PFN_vkEnumerateInstanceExtensionProperties enumerate_instance_extension_properties;
static PFN_vkEnumerateInstanceLayerProperties enumerate_instance_layer_properties;
static PFN_vkCreateDebugUtilsMessengerEXT create_debug_utils_messenger;
static PFN_vkDestroyDebugUtilsMessengerEXT destroy_debug_utils_messenger;
static struct vk_instance_extension_table *supported_instance_extensions;

/* Whether the system loader lists VK_EXT_debug_utils.  The wrapper hides the
 * extension from applications, but needs it for its own validation-log
 * messenger (see wrapper_CreateInstance). */
static bool driver_has_debug_utils;

/* The library handle / entrypoints and the supported-extension table are
 * initialised lazily from whichever thread reaches the first Vulkan call. */
static pthread_mutex_t library_init_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t extension_init_mutex = PTHREAD_MUTEX_INITIALIZER;

bool has_intercepted_layer_paths = false;

#ifdef __LP64__
#define DEFAULT_VULKAN_PATH "/system/lib64/libvulkan.so"
#else
#define DEFAULT_VULKAN_PATH "/system/lib/libvulkan.so"
#endif

#include <dlfcn.h>

/* Creates the wrapper's internal validation-log messenger on a driver instance
 * and returns it (VK_NULL_HANDLE when it could not be created).
 *
 * The handle is owned by the wrapper_instance it was created for.  It used to
 * live in one process-wide global, so with two live instances (Wine and DXVK
 * each create one, and the game retries device creation several times) the
 * second creation overwrote the first handle: vkDestroyInstance of the first
 * instance then destroyed the second instance's messenger on the wrong
 * VkInstance ("Invalid VkDebugUtilsMessengerEXT Object") and the second
 * instance's messenger was never destroyed ("VkDebugUtilsMessengerEXT has not
 * been destroyed" at vkDestroyInstance). */
static VkDebugUtilsMessengerEXT create_debug_messenger(VkInstance instance)
{
  VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;

  create_debug_utils_messenger = (PFN_vkCreateDebugUtilsMessengerEXT)get_instance_proc_addr(instance, "vkCreateDebugUtilsMessengerEXT");
  destroy_debug_utils_messenger = (PFN_vkDestroyDebugUtilsMessengerEXT)get_instance_proc_addr(instance, "vkDestroyDebugUtilsMessengerEXT");

  if (create_debug_utils_messenger && destroy_debug_utils_messenger) {
     WRAPPER_LOG(info, "Creating debug messenger");
     VkDebugUtilsMessengerCreateInfoEXT messengerInfo;
     const VkDebugUtilsMessageSeverityFlagsEXT kSeveritiesToLog =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;

     const VkDebugUtilsMessageTypeFlagsEXT kMessagesToLog =
        VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
        VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;

     messengerInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
     messengerInfo.pNext = NULL;
     messengerInfo.flags = 0;
     messengerInfo.messageSeverity = kSeveritiesToLog;
     messengerInfo.messageType = kMessagesToLog;
     messengerInfo.pfnUserCallback = &wrapper_debug_utils_messenger;
     messengerInfo.pUserData = NULL;

     VkResult res = create_debug_utils_messenger(instance, &messengerInfo, NULL, &messenger);
     if (res != VK_SUCCESS) {
        WRAPPER_LOG(error, "Failed to create debug messenger, res %d", res);
        messenger = VK_NULL_HANDLE;
     }
  }

  return messenger;
}

/* The wrapper always sits on top of the device's own Vulkan loader
 * (/system/lib64/libvulkan.so), which in turn loads the vendor's Mali driver.
 * No custom driver injection / driver version selection exists any more.
 *
 * Deliberately NOT falling back to the soname "libvulkan.so": inside the
 * Wine/Termux environment that name may resolve to a Vulkan loader that picks
 * this very wrapper again and would recurse forever. */
static void *get_vulkan_handle(void)
{
   init_wrapper_logging();

   if (WRAPPER_LOG_LEVEL(validation) || WRAPPER_LOG_LEVEL(apidump)) {
      has_intercepted_layer_paths = set_layer_paths();
   }

   void *handle = dlopen(DEFAULT_VULKAN_PATH, RTLD_NOW | RTLD_LOCAL);
   if (!handle)
      WRAPPER_LOG(error, "Cannot load %s: %s", DEFAULT_VULKAN_PATH, dlerror());

   return handle;
}


static bool vulkan_library_init_locked(void)
{
   if (vulkan_library_handle)
      return true;

   vulkan_library_handle = get_vulkan_handle();   

   if (vulkan_library_handle) {
      create_instance = dlsym(vulkan_library_handle, "vkCreateInstance");
      get_instance_proc_addr = dlsym(vulkan_library_handle,
                                     "vkGetInstanceProcAddr");
      enumerate_instance_version = dlsym(vulkan_library_handle,
                                         "vkEnumerateInstanceVersion");
      enumerate_instance_extension_properties =
         dlsym(vulkan_library_handle, "vkEnumerateInstanceExtensionProperties");
      enumerate_instance_layer_properties =
         dlsym(vulkan_library_handle, "vkEnumerateInstanceLayerProperties");
   }
   else {
      const char *err = dlerror();
      fprintf(stderr, "[wrapper] %s\n", err ? err : "cannot load the system Vulkan loader");
   }

   if (vulkan_library_handle &&
       (!create_instance || !get_instance_proc_addr ||
        !enumerate_instance_extension_properties)) {
      fprintf(stderr, "[wrapper] %s does not export the Vulkan loader entrypoints\n", DEFAULT_VULKAN_PATH);
      dlclose(vulkan_library_handle);
      vulkan_library_handle = NULL;
   }

   return vulkan_library_handle ? true : false;
}

static bool vulkan_library_init(void)
{
   bool ok;

   pthread_mutex_lock(&library_init_mutex);
   ok = vulkan_library_init_locked();
   pthread_mutex_unlock(&library_init_mutex);

   return ok;
}

/* Instance extensions the system loader has but that must not be offered. With the
 * list built from the wrapper's own table (WRAPPER_CONFIG_EXT_LIST_FROM_SUPPORTED_TABLE)
 * this is the only thing that keeps a name out, so it is explicit:
 *   VK_GOOGLE_surfaceless_query lets vkGetPhysicalDeviceSurface*() be called with
 *   VK_NULL_HANDLE; the wrapper answers surface queries itself (wsi_common) and
 *   has no answer without a surface. */
static bool
wrapper_instance_extension_not_offered(const char *name)
{
   return strcmp(name, "VK_GOOGLE_surfaceless_query") == 0;
}

static VkResult wrapper_vulkan_init_locked(void)
{
   VkExtensionProperties *props;
   struct vk_instance_extension_table *table;
   uint32_t prop_count = 0;
   VkResult result;

   if (supported_instance_extensions)
      return VK_SUCCESS;

   if (!vulkan_library_init())
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   result = enumerate_instance_extension_properties(NULL, &prop_count, NULL);
   if (result != VK_SUCCESS)
      return result;

   props = malloc((prop_count + 1) * sizeof(*props));
   if (!props)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   result = enumerate_instance_extension_properties(NULL, &prop_count, props);
   if (result != VK_SUCCESS && result != VK_INCOMPLETE) {
      free(props);
      return result;
   }

   table = malloc(sizeof(*table));
   if (!table) {
      free(props);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   *table = wrapper_instance_extensions;

   for (uint32_t i = 0; i < prop_count; i++) {
      int idx;
      for (idx = 0; idx < VK_INSTANCE_EXTENSION_COUNT; idx++) {
         if (strcmp(vk_instance_extensions[idx].extensionName,
                    props[i].extensionName) == 0)
            break;
      }

      if (idx >= VK_INSTANCE_EXTENSION_COUNT) {
         WRAPPER_LOG(info, "Loader instance extension %s is not in this build's "
                           "extension table: not reported", props[i].extensionName);
         continue;
      }

      /* Surfaces are the wrapper's own (Mesa WSI): an extension that changes what
       * a surface query means has to be implemented there. */
      if (wrapper_instance_extension_not_offered(props[i].extensionName)) {
         WRAPPER_LOG(info, "Loader instance extension %s is hidden on purpose: the "
                           "wrapper's own surface code does not implement it",
                     props[i].extensionName);
         continue;
      }

      table->extensions[idx] = true;
   }

   driver_has_debug_utils = table->EXT_debug_utils;
   table->EXT_debug_utils = false;

   free(props);

   /* Publish the table last: no other thread may ever see it half filled. */
   supported_instance_extensions = table;
   return VK_SUCCESS;
}

static VkResult wrapper_vulkan_init(void)
{
   VkResult result;

   pthread_mutex_lock(&extension_init_mutex);
   result = wrapper_vulkan_init_locked();
   pthread_mutex_unlock(&extension_init_mutex);

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_EnumerateInstanceVersion(uint32_t* pApiVersion)
{

   if (!vulkan_library_init())
      return vk_error(NULL, VK_ERROR_INCOMPATIBLE_DRIVER);

   if (!enumerate_instance_version) {
      *pApiVersion = VK_API_VERSION_1_0;
      return VK_SUCCESS;
   }

   return enumerate_instance_version(pApiVersion);
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_EnumerateInstanceExtensionProperties(const char* pLayerName,
                                             uint32_t* pPropertyCount,
                                             VkExtensionProperties* pProperties)
{
   VkResult result;

   result = wrapper_vulkan_init();
   if (result != VK_SUCCESS)
      return vk_error(NULL, result);

#if WRAPPER_CONFIG_EXT_LIST_FROM_SUPPORTED_TABLE
   /* Mesa's vk_enumerate_instance_extension_properties() also asks an Android
    * allow-list (ANDROID_STRICT builds) and so leaves out instance extensions that
    * were approved for a later Android release than the one this library is built
    * for. The table below is what vkCreateInstance accepts (the names the wrapper
    * must not offer are kept out of it in wrapper_vulkan_init_locked).
    * pLayerName is ignored, as the common code does. */
   (void)pLayerName;
   return wrapper_enumerate_extension_flags(supported_instance_extensions->extensions,
                                            vk_instance_extensions,
                                            VK_INSTANCE_EXTENSION_COUNT,
                                            pPropertyCount, pProperties);
#else
   return vk_enumerate_instance_extension_properties(supported_instance_extensions,
                                                     pPropertyCount,
                                                     pProperties);
#endif
}

static bool
extension_in_list(const char **list, uint32_t count, const char *name)
{
   for (uint32_t i = 0; i < count; i++) {
      if (strcmp(list[i], name) == 0)
         return true;
   }
   return false;
}

static inline void
set_wrapper_required_extensions(const struct vk_instance *instance,
                                uint32_t *enable_extension_count,
                                const char **enable_extensions)
{
   uint32_t count = *enable_extension_count;
#define REQUIRED_EXTENSION(name) \
   if (supported_instance_extensions->name && \
       !extension_in_list(enable_extensions, count, "VK_" #name)) { \
      assert (count < VK_INSTANCE_EXTENSION_COUNT); \
      enable_extensions[count++] = "VK_" #name; \
   }
   REQUIRED_EXTENSION(KHR_get_physical_device_properties2);
   REQUIRED_EXTENSION(KHR_surface);
   REQUIRED_EXTENSION(KHR_external_fence_capabilities);
   REQUIRED_EXTENSION(KHR_external_memory_capabilities);
   REQUIRED_EXTENSION(KHR_external_semaphore_capabilities);
#undef REQUIRED_EXTENSION
   *enable_extension_count = count;
}

/* Does the native driver have at least one Arm Mali GPU? An instance with none
 * is refused (VK_ERROR_INCOMPATIBLE_DRIVER), so a wrapper that ends up in front
 * of another vendor's driver fails at once instead of half working. An instance
 * that sees no GPU at all is left alone: there is nothing to refuse. */
static bool
wrapper_instance_has_mali_gpu(const struct wrapper_instance *instance)
{
   VkPhysicalDevice devices[16];
   uint32_t count = 0;
   VkResult result;

   if (!instance->dispatch_table.EnumeratePhysicalDevices)
      return true;

   result = instance->dispatch_table.EnumeratePhysicalDevices(instance->dispatch_handle,
                                                              &count, NULL);
   if (result != VK_SUCCESS || count == 0)
      return true;

   if (count > ARRAY_SIZE(devices))
      count = ARRAY_SIZE(devices);
   result = instance->dispatch_table.EnumeratePhysicalDevices(instance->dispatch_handle,
                                                              &count, devices);
   if (result != VK_SUCCESS && result != VK_INCOMPLETE)
      return true;

   for (uint32_t i = 0; i < count; i++) {
      char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];

      if (wrapper_native_gpu_is_mali(get_instance_proc_addr, instance->dispatch_handle,
                                     devices[i], name, sizeof(name))) {
         WRAPPER_LOG(info, "GPU '%s': Arm Mali", name);
         return true;
      }
      WRAPPER_LOG(info, "GPU '%s' is not an Arm Mali GPU", name);
   }

   return false;
}

VKAPI_ATTR VkResult VKAPI_CALL
wrapper_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkInstance *pInstance)
{
   const char *wrapper_enable_extensions[VK_INSTANCE_EXTENSION_COUNT];
   uint32_t wrapper_enable_extension_count = 0;
   bool driver_debug_utils_enabled = false;
   VkApplicationInfo wrapper_application_info = {};
   VkInstanceCreateInfo wrapper_create_info = *pCreateInfo;
   struct vk_instance_dispatch_table dispatch_table;
   struct wrapper_instance *instance;
   VkResult result;

   result = wrapper_vulkan_init();
   if (result != VK_SUCCESS)
      return vk_error(NULL, result);

   instance = vk_zalloc2(vk_default_allocator(), pAllocator, sizeof(*instance),
                         8, VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &wrapper_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_instance_entrypoints, false);

   result = vk_instance_init(&instance->vk, supported_instance_extensions,
                             &dispatch_table, pCreateInfo,
                             pAllocator ? pAllocator : vk_default_allocator());

   if (result != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed to init instance, res %d", result);
      vk_free2(vk_default_allocator(), pAllocator, instance);
      return vk_error(NULL, result);
   }

   instance->vk.physical_devices.enumerate = enumerate_physical_device;
   instance->vk.physical_devices.destroy = destroy_physical_device;

   for (int idx = 0; idx < VK_INSTANCE_EXTENSION_COUNT; idx++) {
      if (wrapper_instance_extensions.extensions[idx])
         continue;

      if (!instance->vk.enabled_extensions.extensions[idx])
         continue;

      wrapper_enable_extensions[wrapper_enable_extension_count++] =
         vk_instance_extensions[idx].extensionName;
   }

   set_wrapper_required_extensions(&instance->vk,
                                   &wrapper_enable_extension_count,
                                   wrapper_enable_extensions);

   if (wrapper_create_info.pApplicationInfo) {
      wrapper_application_info = *wrapper_create_info.pApplicationInfo;
   } else {
      wrapper_application_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
      wrapper_application_info.pApplicationName = "wrapper";
      wrapper_application_info.pEngineName = "wrapper";
      if (enumerate_instance_version)
         enumerate_instance_version(&wrapper_application_info.apiVersion);
      else
         wrapper_application_info.apiVersion = VK_API_VERSION_1_0;
   }
      
   wrapper_create_info.pApplicationInfo = &wrapper_application_info;
   
   /* Load whichever debug layers were requested via WRAPPER_LOG_LEVEL:
    * "validation" -> VK_LAYER_KHRONOS_validation (API-usage errors),
    * "apidump"    -> VK_LAYER_LUNARG_api_dump (every Vulkan call, very spammy).
    * Both can be enabled together. */
   if (WRAPPER_LOG_LEVEL(validation) || WRAPPER_LOG_LEVEL(apidump)) {
      /* Enumerate available layers (only if the layer-path jailbreak worked). */
      bool have_validation = false, have_api_dump = false;
      if (has_intercepted_layer_paths && enumerate_instance_layer_properties) {
         uint32_t layer_count = 0;
         enumerate_instance_layer_properties(&layer_count, NULL);
         if (layer_count) {
            VkLayerProperties layer_props[layer_count];
            enumerate_instance_layer_properties(&layer_count, layer_props);
            for (uint32_t i = 0; i < layer_count; i++) {
               if (!strcmp(layer_props[i].layerName, WRAPPER_VALIDATION_LAYER))
                  have_validation = true;
               if (!strcmp(layer_props[i].layerName, WRAPPER_API_DUMP_LAYER))
                  have_api_dump = true;
            }
         }
      }

      bool enable_validation = WRAPPER_LOG_LEVEL(validation) && have_validation;
      bool enable_api_dump = WRAPPER_LOG_LEVEL(apidump) && have_api_dump;

      /* If a requested layer can't be set up, warn and continue WITHOUT it --
       * a game that runs without validation beats one that won't start. Print
       * to stderr directly since the error log level may not be enabled. */
      if (WRAPPER_LOG_LEVEL(validation) && !enable_validation)
         fprintf(stderr, "[wrapper] validation layer requested but unavailable "
                 "(layer paths %s, layer %s); continuing without it\n",
                 has_intercepted_layer_paths ? "ok" : "NOT intercepted",
                 have_validation ? "found" : "not found");
      if (WRAPPER_LOG_LEVEL(apidump) && !enable_api_dump)
         fprintf(stderr, "[wrapper] api_dump layer requested but unavailable; "
                 "continuing without it\n");

      /* The enabled list and settings are read by create_instance() below,
       * which is outside this block -- give them static lifetime. The layer
       * name string literals already have static storage. */
      static const char *enabled_layers[2];
      uint32_t enabled_layer_count = 0;
      if (enable_validation)
         enabled_layers[enabled_layer_count++] = WRAPPER_VALIDATION_LAYER;
      if (enable_api_dump)
         enabled_layers[enabled_layer_count++] = WRAPPER_API_DUMP_LAYER;

      if (enabled_layer_count > 0) {
         wrapper_create_info.enabledLayerCount = enabled_layer_count;
         wrapper_create_info.ppEnabledLayerNames = enabled_layers;

         /* A debug layer looks at (or records) every Vulkan call of the process.
          * That commonly makes an application 10x-100x slower, and the person
          * measuring FPS is usually the one who left "validation" in
          * WRAPPER_LOG_LEVEL after a bug hunt, so say it where it cannot be
          * missed: stderr (for a Wine process the per-game diag file) and the
          * log. Nothing is changed -- the layer was asked for. */
         fprintf(stderr,
                 "[wrapper] WARNING: %s%s%s active (WRAPPER_LOG_LEVEL asks for it). "
                 "It checks or records every Vulkan call and commonly makes an "
                 "application 10x-100x slower: do not measure FPS like this -- "
                 "take \"validation\" and \"apidump\" out of WRAPPER_LOG_LEVEL.\n",
                 enable_validation ? "the validation layer" : "",
                 enable_validation && enable_api_dump ? " and " : "",
                 enable_api_dump ? "the api_dump layer" : "");
         WRAPPER_LOG(info, "debug layer active (validation %d, apidump %d): "
                     "Vulkan calls are much slower, FPS numbers are not valid",
                     enable_validation, enable_api_dump);

         /* Best-practices settings only apply to the validation layer. */
         if (enable_validation) {
            static const VkBool32 settings_validate_best_practices = VK_TRUE;
            static const VkLayerSettingEXT layer_settings[] = {
               {WRAPPER_VALIDATION_LAYER, "validate_best_practices_arm", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &settings_validate_best_practices},
               {WRAPPER_VALIDATION_LAYER, "validate_best_practices", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &settings_validate_best_practices},
            };
            static VkLayerSettingsCreateInfoEXT layer_settings_info = {
               VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT, NULL, 2, layer_settings,
            };
            layer_settings_info.pNext = wrapper_create_info.pNext;
            wrapper_create_info.pNext = &layer_settings_info;

            /* The wrapper hides VK_EXT_debug_utils from applications, so
             * nothing above enabled it, and without it the internal messenger
             * that writes /sdcard/wrapper/validation/* can never be created.
             * Enable it on the driver instance only -- the application's view
             * of the extension list is unchanged. */
            if (driver_has_debug_utils &&
                wrapper_enable_extension_count < VK_INSTANCE_EXTENSION_COUNT &&
                !extension_in_list(wrapper_enable_extensions,
                                   wrapper_enable_extension_count,
                                   "VK_EXT_debug_utils")) {
               wrapper_enable_extensions[wrapper_enable_extension_count++] =
                  "VK_EXT_debug_utils";
               driver_debug_utils_enabled = true;
            }
         }
      }
   }

   wrapper_create_info.enabledExtensionCount = wrapper_enable_extension_count;
   wrapper_create_info.ppEnabledExtensionNames = wrapper_enable_extensions;

   result = create_instance(&wrapper_create_info, pAllocator,
                            &instance->dispatch_handle);
   if (result != VK_SUCCESS) {
      WRAPPER_LOG(error, "Failed driver createInstance, res %d", result);
      vk_instance_finish(&instance->vk);
      vk_free2(vk_default_allocator(), pAllocator, instance);
      return vk_error(NULL, result);
   }

   vk_instance_dispatch_table_load(&instance->dispatch_table,
                                   get_instance_proc_addr,
                                   instance->dispatch_handle);

   /* Only Arm Mali GPUs are served (WRAPPER_CONFIG_MALI_ONLY). */
   if (WRAPPER_CONFIG_MALI_ONLY && !wrapper_instance_has_mali_gpu(instance)) {
      PFN_vkDestroyInstance destroy_driver_instance = instance->dispatch_table.DestroyInstance;

      WRAPPER_LOG(error, "No Arm Mali GPU found: this wrapper works with Arm Mali GPUs only");
      if (destroy_driver_instance)
         destroy_driver_instance(instance->dispatch_handle, pAllocator);
      vk_instance_finish(&instance->vk);
      vk_free2(vk_default_allocator(), pAllocator, instance);
      return vk_error(NULL, VK_ERROR_INCOMPATIBLE_DRIVER);
   }

   /* vkCreateDebugUtilsMessengerEXT is an extension command.  This wrapper
    * deliberately hides VK_EXT_debug_utils from applications (see
    * wrapper_vulkan_init), so a non-NULL proc address returned by a layer is
    * not proof that the extension was enabled for this VkInstance.  Calling
    * it here anyway can enter a partially-built layer dispatch chain (notably
    * api_dump) and crash before the application reaches vkCreateDevice.
    * Only create the internal messenger when the driver instance actually
    * enabled the extension: either the application did, or the wrapper itself
    * enabled it above because the validation layer is active.
    */
   if (WRAPPER_LOG_LEVEL(validation) &&
       (driver_debug_utils_enabled ||
        instance->vk.enabled_extensions.EXT_debug_utils)) {
      instance->debug_messenger = create_debug_messenger(instance->dispatch_handle);
   } else if (WRAPPER_LOG_LEVEL(validation)) {
      WRAPPER_LOG(info, "Skipping debug messenger: VK_EXT_debug_utils is not enabled");
   }
   
   *pInstance = wrapper_instance_to_handle(instance);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
wrapper_DestroyInstance(VkInstance _instance,
                        const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(wrapper_instance, instance, _instance);
   PFN_vkDestroyInstance destroy_driver_instance;
   VkInstance driver_instance;

   if (!instance)
      return;

   driver_instance = instance->dispatch_handle;
   destroy_driver_instance = instance->dispatch_table.DestroyInstance;

   /* Destroy this instance's own messenger on this instance.  It was created
    * with no allocator, so it must be destroyed with none
    * (VUID-vkDestroyDebugUtilsMessengerEXT-messenger-01916); passing the
    * application's pAllocator here was invalid usage. */
   if (destroy_debug_utils_messenger && instance->debug_messenger != VK_NULL_HANDLE) {
      destroy_debug_utils_messenger(driver_instance, instance->debug_messenger, NULL);
      instance->debug_messenger = VK_NULL_HANDLE;
   }

   /* Tears down the physical devices (WSI) while the driver instance
    * they were enumerated from is still alive, then frees the wrapper side. */
   vk_instance_finish(&instance->vk);
   vk_free2(vk_default_allocator(), pAllocator, instance);

   destroy_driver_instance(driver_instance, pAllocator);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
wrapper_GetInstanceProcAddr(VkInstance _instance,
                            const char *pName)
{
   VK_FROM_HANDLE(wrapper_instance, instance, _instance);
   return vk_instance_get_proc_addr(&instance->vk,
                                    &wrapper_instance_entrypoints,
                                    pName);
}

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance,
                          const char *pName);


PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance,
                          const char *pName)
{
   return wrapper_GetInstanceProcAddr(instance, pName);
}
