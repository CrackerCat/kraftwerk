// Variadic functions (SysV va_start save area) and their callers.
#include <stdarg.h>
#include <stddef.h>
int *__errno_location(void);
int vsnprintf(char *, size_t, const char *, va_list);
void *dlopen(const char *, int);
char g_buf[256];
__attribute__((noinline)) int snprintf_chk(char *buf, size_t n, const char *fmt, ...) {
  if (!buf || !n || !fmt) {
    *__errno_location() = 22;
    return 22;
  }
  va_list ap;
  va_start(ap, fmt);
  int r = vsnprintf(buf, n, fmt, ap);
  va_end(ap);
  return r;
}
__attribute__((noinline)) void log_value(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(g_buf, sizeof g_buf, fmt, ap);
  va_end(ap);
}
__attribute__((noinline)) void *open_lib(const char *name, int flags) {
  snprintf_chk(g_buf, 0xff, "%s.so.%d", name ? name : "libdefault", flags);
  return dlopen(g_buf, 2);
}
__attribute__((noinline)) void report(double x, int n) { log_value("%f %d", x, n); }
__attribute__((noinline)) int report_twice(double x, const char *what) {
  log_value("%s=%f", what, x);
  log_value("%s", what);
  return 1;
}
