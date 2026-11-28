// Functions for kraftwerk-difftest: stack protector (fs-relative canary),
// scalar and packed floating point, bit scans, atomics, SSE integer code and
// string instructions. Built with -O2 -fstack-protector-all; see
// test/Lift/functions-more.test.

void __stack_chk_fail(void) { __builtin_trap(); }

// Stack protector: the canary is loaded from fs:[0x28].
int guarded(const char *p, int n) {
  char buf[32];
  for (int i = 0; i < 32; ++i)
    buf[i] = p[i] ^ (char)n;
  int s = 0;
  for (int i = 0; i < 32; ++i)
    s += buf[i] * (i + 1);
  return s;
}

double dot(const double *a, const double *b, int n) {
  double s = 0;
  for (int i = 0; i < n; ++i)
    s += a[i] * b[i];
  return s;
}

float scale_sum(const float *a, int n, float k) {
  float s = 0;
  for (int i = 0; i < n; ++i)
    s += a[i] * k;
  return s;
}

int to_int(double x) { return (int)x; }
long to_long(float x) { return (long)x; }
double from_long(long v) { return (double)v / 3.0; }
float narrow(double x) { return (float)x; }
int fless(double a, double b) { return a < b; }
double fmin2(double a, double b) { return a < b ? a : b; }

int clz32(unsigned v) { return v ? __builtin_clz(v) : 32; }
int ctz64(unsigned long v) { return v ? __builtin_ctzll(v) : 64; }
int log2_floor(unsigned long v) { return 63 - __builtin_clzll(v | 1); }

long fetch_add(long *p, long v) {
  return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST);
}
int cas(int *p, int expected, int desired) {
  return __sync_val_compare_and_swap(p, expected, desired);
}

// Vectorized at -O2 (psadbw / punpck / paddq).
unsigned long sum_bytes(const unsigned char *p, unsigned long n) {
  unsigned long s = 0;
  for (unsigned long i = 0; i < n * 16; ++i)
    s += p[i];
  return s;
}

void copy_bytes(char *d, const char *s, unsigned long n) {
  __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
}

int find_byte(const char *p, int c, unsigned long n) {
  const char *q = p;
  __asm__ volatile("repne scasb" : "+D"(q), "+c"(n) : "a"(c) : "memory", "cc");
  return (int)(q - p);
}
