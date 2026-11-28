// Functions with calls, for the difftest's call bridge
// (test/Lift/bridge.test): callees run in Unicorn on the same memory.

__attribute__((noinline)) long helper(long x) { return x * 7 + (x >> 3); }

__attribute__((noinline)) void store_sum(long *p, long a, long b) {
  p[0] = a + b;
  p[1] = a ^ b;
}

long caller(long a, long b) { return helper(a) + helper(b) * 3; }

long writes_through_callee(long *p, long a) {
  store_sum(p, a, helper(a));
  return p[0] - p[1];
}

__attribute__((noinline)) long fact(long n) { return n < 2 ? 1 : n * fact(n - 1); }
