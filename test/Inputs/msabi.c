// Microsoft x64 calling convention (ms_abi) functions for
// kraftwerk-difftest --abi=win64: stack arguments above the home space,
// callee-saved xmm6-15 and a stack-protected buffer. See
// test/Lift/abi.test.

#define MS __attribute__((ms_abi))

void __stack_chk_fail(void) { __builtin_trap(); }

// a..d in rcx, rdx, r8, r9; e and f on the stack above the home space.
MS long ms_sum6(long a, long b, long c, long d, long e, long f) {
  return a + 2 * b + 3 * c + 4 * d + 5 * e + 6 * f;
}

// Twelve live accumulators need more than xmm0-5, so the function saves and
// restores some of xmm6-15.
MS double ms_poly(const double *x, int n) {
  double a0 = 1, a1 = 2, a2 = 3, a3 = 4, a4 = 5, a5 = 6;
  double a6 = 7, a7 = 8, a8 = 9, a9 = 10, a10 = 11, a11 = 12;
  for (int i = 0; i < n; ++i) {
    double v = x[i & 7];
    a0 = a0 * v + 1; a1 = a1 * v - 2; a2 = a2 * v + 3; a3 = a3 * v - 4;
    a4 = a4 * v + 5; a5 = a5 * v - 6; a6 = a6 * v + 7; a7 = a7 * v - 8;
    a8 = a8 * v + 9; a9 = a9 * v - 10; a10 = a10 * v + 11; a11 = a11 * v - 12;
  }
  return ((a0 + a1) * (a2 + a3) + (a4 + a5) * (a6 + a7)) *
         ((a8 + a9) - (a10 + a11));
}

MS int ms_guarded(const char *p, int n) {
  char buf[24];
  for (int i = 0; i < 24; ++i)
    buf[i] = p[i] + (char)n;
  int s = 0;
  for (int i = 0; i < 24; ++i)
    s = s * 3 + buf[i];
  return s;
}
