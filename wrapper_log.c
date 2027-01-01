#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "wrapper_log.h"
#include "wrapper_util.h"

#define PATH_MAX_SIZE 1024
#define WRAPPER_DIR "/sdcard/wrapper"
#define WRAPPER_SHADER_LOG_PATH WRAPPER_DIR "/shaders"
#define WRAPPER_LOG_PATH WRAPPER_DIR "/logs"
#define WRAPPER_VALIDATION_LOG_PATH WRAPPER_DIR "/validation"

static struct wrapper_log wrapper_log_options[] = {
	{"info", WRAPPER_LOG_INFO},
	{"error", WRAPPER_LOG_ERROR},
	{"shader", WRAPPER_LOG_SHADER},
	{"validation", WRAPPER_LOG_VALIDATION},
	{"apidump", WRAPPER_LOG_APIDUMP},
	{NULL, 0}
};

uint64_t wrapper_log_mask;

/* Serialises the lazy opening of the log file and every line written to it, so
 * messages from different threads neither interleave nor race on the FILE
 * pointer (two threads used to be able to open the log twice). */
static pthread_mutex_t wrapper_log_mutex = PTHREAD_MUTEX_INITIALIZER;

static void get_formatted_date_time(char *buf, size_t length)
{
   time_t rawtime = time(NULL);
   struct tm tm_buf;
   struct tm *ptm = localtime_r(&rawtime, &tm_buf);

   if (!ptm || strftime(buf, length, "%F_%H-%M-%S", ptm) == 0)
      snprintf(buf, length, "unknown-time");
}

static char executable_name[256] = "unknown";
static pthread_once_t executable_name_once = PTHREAD_ONCE_INIT;

static void executable_name_init(void)
{
   char cmdline[PATH_MAX_SIZE];
   const char *base;
   const char *ptr;
   size_t n;
   ssize_t len;
   int fd = open("/proc/self/cmdline", O_RDONLY | O_CLOEXEC);

   if (fd == -1)
      return;

   len = read(fd, cmdline, sizeof(cmdline) - 1);
   close(fd);

   if (len <= 0)
      return;

   /* The buffer holds the NUL-separated argument vector; only argv[0] is
    * wanted.  It was never terminated before, so strrchr() could run past the
    * data into uninitialised memory. */
   cmdline[len] = '\0';

   base = cmdline;
   ptr = strrchr(base, '/');
   if (ptr)
      base = ptr + 1;
   ptr = strrchr(base, '\\');
   if (ptr)
      base = ptr + 1;

   /* The name ends up in file names: keep it to a single path component. */
   for (n = 0; base[n] && n < sizeof(executable_name) - 1; n++) {
      unsigned char c = (unsigned char)base[n];
      executable_name[n] = (c < 0x20 || c == '/') ? '_' : (char)c;
   }
   executable_name[n] = '\0';

   if (n == 0)
      snprintf(executable_name, sizeof(executable_name), "unknown");
}

/* Name of the running executable (argv[0] without any directory, for Wine
 * processes the Windows .exe name).  The returned string is static: it is
 * computed once and must not be freed or modified.  It used to be a fresh
 * malloc() on every call that no caller ever freed, whose contents were
 * uninitialised whenever /proc/self/cmdline could not be read. */
char *get_executable_name(void)
{
   pthread_once(&executable_name_once, executable_name_init);
   return executable_name;
}

static unsigned long long get_debug_flag(const char *option) {
   int index = 0;

   while (wrapper_log_options[index].name != NULL) {
      if (!strcmp(wrapper_log_options[index].name, option))
         return wrapper_log_options[index].value;

      index++;
   }

   return 0;
}

static void parse_wrapper_debug_str(const char *wrapper_log_level_env) {
   char *copy;
   char *saveptr = NULL;
   char *option;

   if (!wrapper_log_level_env) {
      wrapper_log_mask = 0;
      return;
   }

   /* strtok() writes NUL bytes into the string it parses.  It used to be fed
    * the string returned by getenv() itself, so WRAPPER_LOG_LEVEL=info,validation
    * was silently cut down to "info" in the process environment, for every later
    * reader and for every child process that inherits it. */
   copy = strdup(wrapper_log_level_env);
   if (!copy)
      return;

   for (option = strtok_r(copy, ",", &saveptr); option != NULL;
        option = strtok_r(NULL, ",", &saveptr)) {
      /* tolerate "info, validation" */
      char *end;
      while (*option == ' ' || *option == '\t')
         option++;
      end = option + strlen(option);
      while (end > option && (end[-1] == ' ' || end[-1] == '\t'))
         *--end = '\0';

      wrapper_log_mask |= get_debug_flag(option);
   }

   free(copy);
}

int get_wrapper_log_level(const char *option) {
    /* Logging is off unless WRAPPER_LOG_LEVEL asks for something.  Every
     * WRAPPER_LOG() call site tests its level here, hot paths included, and
     * resolving the level name is a string search: with nothing enabled the
     * answer is no without it. */
    const uint64_t mask = __atomic_load_n(&wrapper_log_mask, __ATOMIC_RELAXED);
    uint64_t flag;

    if (!mask)
       return 0;

    flag = get_debug_flag(option);

    if (mask & flag)
       return 1;

    return 0;
}

void write_to_logfile(const char *fmt, const char *level, ...)  {
   static FILE *wrapper_log_file = NULL;
   static int diag = -1;
   va_list va_args;

   pthread_mutex_lock(&wrapper_log_mutex);

   if (!wrapper_log_file) {
      const char *wrapper_log_filename = getenv("WRAPPER_LOG_FILE");
      char path[PATH_MAX_SIZE];

      if (!wrapper_log_filename) {
         char date[64];

         get_formatted_date_time(date, sizeof(date));
         snprintf(path, sizeof(path), "%s/%s_%s", WRAPPER_LOG_PATH,
                  get_executable_name(), date);
         wrapper_log_filename = path;
      }

      if (!strcmp("stdout", wrapper_log_filename)) {
         wrapper_log_file = stdout;
      }
      else {
         wrapper_log_file = fopen(wrapper_log_filename, "w");
      }
   }

   if (wrapper_log_file) {
      va_start(va_args, level);
      fprintf(wrapper_log_file, "[%s]: ", level);
      vfprintf(wrapper_log_file, fmt, va_args);
      fprintf(wrapper_log_file, "\n");
      fflush(wrapper_log_file);
      va_end(va_args);
   }

   /* When WRAPPER_DIAG is on, also emit to stderr — which for a D3D process is
    * redirected into the single per-game diag file, so the wrapper's own
    * decisions (faked extensions, disabled features) join the device report and
    * the vkd3d/DXVK output in one shareable file. */
   if (diag == -1)
      diag = getenv("WRAPPER_DIAG") ? atoi(getenv("WRAPPER_DIAG")) : 0;
   if (diag) {
      va_start(va_args, level);
      fprintf(stderr, "[%s]: ", level);
      vfprintf(stderr, fmt, va_args);
      fprintf(stderr, "\n");
      va_end(va_args);
   }

   pthread_mutex_unlock(&wrapper_log_mutex);
}

void init_wrapper_logging()
{
   const char *wrapper_log_level_env = getenv("WRAPPER_LOG_LEVEL");
   parse_wrapper_debug_str(wrapper_log_level_env);

   CREATE_FOLDER(WRAPPER_DIR, 0770);
   CREATE_FOLDER(WRAPPER_LOG_PATH, 0770);
   CREATE_FOLDER(WRAPPER_SHADER_LOG_PATH, 0770);
   CREATE_FOLDER(WRAPPER_VALIDATION_LOG_PATH, 0770);
}

void dump_shader_code_tagged(const char *tag, const uint32_t *code, size_t size) {
   char file[PATH_MAX_SIZE];
   static unsigned int index = 0;
   unsigned int shader_index = __atomic_fetch_add(&index, 1, __ATOMIC_RELAXED);

   snprintf(file, sizeof(file), "%s/%s_%s_%u.spv", WRAPPER_SHADER_LOG_PATH,
            get_executable_name(), tag ? tag : "shader", shader_index);

   FILE *fp = fopen(file, "wb");
   if (fp) {
      fwrite(code, 1, size, fp);
      fclose(fp);
   }
}

void dump_shader_code(const uint32_t *code, size_t size) {
   dump_shader_code_tagged("shader", code, size);
}

VKAPI_ATTR VkBool32 VKAPI_CALL
wrapper_debug_utils_messenger(VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
                              VkDebugUtilsMessageTypeFlagsEXT messageTypes,
                              const VkDebugUtilsMessengerCallbackDataEXT *callbackData,
                              void *userData)
{
   static FILE *vvl_log_file = NULL;
   static pthread_mutex_t vvl_log_mutex = PTHREAD_MUTEX_INITIALIZER;
   const char* messageIdName = callbackData->pMessageIdName ? callbackData->pMessageIdName : "";
   int32_t messageIdNumber = callbackData->messageIdNumber;
   const char* message = callbackData->pMessage ? callbackData->pMessage : "";

   /* The layer may call back from any thread. */
   pthread_mutex_lock(&vvl_log_mutex);

   if (!vvl_log_file) {
       char date[64];
       char path[PATH_MAX_SIZE];

       get_formatted_date_time(date, sizeof(date));

       snprintf(path, sizeof(path), "%s/%s_%s", WRAPPER_VALIDATION_LOG_PATH,
                get_executable_name(), date);
       vvl_log_file = fopen(path, "w");
   }

   if (vvl_log_file) {
      fprintf(vvl_log_file, "[%s] Code %i : %s\n", messageIdName, messageIdNumber, message);
      fflush(vvl_log_file);
   }

   pthread_mutex_unlock(&vvl_log_mutex);

   return VK_FALSE;
}
