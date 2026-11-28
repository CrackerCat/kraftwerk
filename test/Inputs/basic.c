// Unobfuscated leaf functions for lifter round-trip tests.
// Built with: clang -O2 -fno-pie -no-pie -nostdlib -static -Wl,-e,0
#include <stdint.h>

uint64_t add3(uint64_t a, uint64_t b, uint64_t c) { return a + b + c; }

int64_t abs_diff(int64_t a, int64_t b) { return a > b ? a - b : b - a; }

uint32_t popcount_loop(uint32_t x) {
  uint32_t n = 0;
  while (x) {
    x &= x - 1;
    ++n;
  }
  return n;
}

uint64_t fib(uint32_t n) {
  uint64_t a = 0, b = 1;
  for (uint32_t i = 0; i < n; ++i) {
    uint64_t t = a + b;
    a = b;
    b = t;
  }
  return a;
}

int32_t clamp(int32_t v, int32_t lo, int32_t hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

uint64_t mix(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdull;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ull;
  x ^= x >> 33;
  return x;
}

uint8_t byte_ops(uint8_t a, uint8_t b) {
  uint8_t r = (uint8_t)(a << 3) | (uint8_t)(b >> 2);
  return (uint8_t)(r * 7 + (a ^ b));
}

int64_t divmod(int64_t a, int64_t b) {
  if (b == 0)
    return 0;
  return a / b + a % b;
}

uint64_t rotl13(uint64_t x) { return (x << 13) | (x >> 51); }

int sign_of(int64_t x) { return (x > 0) - (x < 0); }

uint64_t sum_array(const uint64_t *p, uint64_t n) {
  uint64_t s = 0;
  for (uint64_t i = 0; i < n; ++i)
    s += p[i];
  return s;
}

void swap_mem(uint64_t *a, uint64_t *b) {
  uint64_t t = *a;
  *a = *b;
  *b = t;
}

uint32_t mul_hi(uint32_t a, uint32_t b) {
  return (uint32_t)(((uint64_t)a * b) >> 32);
}

int16_t s16(int16_t a, int16_t b) { return (int16_t)(a * b - (a >> 3)); }

uint64_t bswap64(uint64_t x) { return __builtin_bswap64(x); }

int switchy(int x) {
  switch (x) {
  case 0: return 11;
  case 1: return 22;
  case 2: return 35;
  case 3: return 47;
  case 4: return 51;
  default: return -1;
  }
}
