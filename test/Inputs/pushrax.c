// A callee that aligns the stack with `push rax` and drops the slot with
// `pop rcx` (clang -O2), called with three arguments; for call summaries.
#include <stddef.h>
int *__errno_location(void);
void *dlopen(const char *, int);
char g_path[256];
__attribute__((noinline)) int copy_chk(char *dst, size_t n, const char *src) {
  if (!dst || !n || !src) {
    *__errno_location() = 22;
    return 22;
  }
  size_t i = 0;
  for (; src[i]; ++i) {
    if (i + 1 == n) {
      dst[0] = 0;
      *__errno_location() = 34;
      return 34;
    }
    dst[i] = src[i];
  }
  dst[i] = 0;
  return 0;
}
__attribute__((noinline)) void *open_named(const char *name) {
  copy_chk(g_path, 0xff, name ? name : "libdefault.so");
  return dlopen(g_path, 0x101);
}
