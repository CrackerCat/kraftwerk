// Inlined code whose variables live in registers (debug info tests).
static inline int clamp_scale(int v, int lo, int hi) {
  int scaled = v * 3 + 1;
  return scaled < lo ? lo : scaled > hi ? hi : scaled;
}
__attribute__((noinline)) int sum_clamped(const int *a, int n, int lo, int hi) {
  int s = 0;
  for (int i = 0; i < n; ++i)
    s += clamp_scale(a[i], lo, hi);
  return s;
}
int mainCRTStartup(void) { int a[2] = {1, 2}; return sum_clamped(a, 2, 0, 5); }
