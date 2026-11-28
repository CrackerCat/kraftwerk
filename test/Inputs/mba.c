// MBA-obfuscated functions in inline assembly (so the compiler cannot fold
// them) for mba-simplify (test/Lift/mba.test).

// x + y as (x ^ y) + 2 * (x & y).
long mba_add(long x, long y) {
  long r;
  __asm__("mov %1, %%rax\n\t"
          "xor %2, %%rax\n\t"
          "mov %1, %%rcx\n\t"
          "and %2, %%rcx\n\t"
          "lea (%%rax,%%rcx,2), %0"
          : "=r"(r) : "r"(x), "r"(y) : "rax", "rcx");
  return r;
}

// x - y as (x & ~y) - (~x & y).
long mba_sub(long x, long y) {
  long r;
  __asm__("mov %2, %%rax\n\t"
          "not %%rax\n\t"
          "and %1, %%rax\n\t"
          "mov %1, %%rcx\n\t"
          "not %%rcx\n\t"
          "and %2, %%rcx\n\t"
          "sub %%rcx, %%rax\n\t"
          "mov %%rax, %0"
          : "=r"(r) : "r"(x), "r"(y) : "rax", "rcx");
  return r;
}

// x + y + z: t = (x ^ y) + 2 * (x & y), then (t | z) + (t & z).
long mba_nested(long x, long y, long z) {
  long r;
  __asm__("mov %1, %%rax\n\t"
          "xor %2, %%rax\n\t"
          "mov %1, %%rcx\n\t"
          "and %2, %%rcx\n\t"
          "lea (%%rax,%%rcx,2), %%rax\n\t"
          "mov %%rax, %%rcx\n\t"
          "or %3, %%rcx\n\t"
          "and %3, %%rax\n\t"
          "add %%rcx, %%rax\n\t"
          "mov %%rax, %0"
          : "=r"(r) : "r"(x), "r"(y), "r"(z) : "rax", "rcx");
  return r;
}

// 32-bit x ^ y as (x | y) - (x & y).
int mba_xor32(int x, int y) {
  int r;
  __asm__("mov %1, %%eax\n\t"
          "or %2, %%eax\n\t"
          "mov %1, %%ecx\n\t"
          "and %2, %%ecx\n\t"
          "sub %%ecx, %%eax\n\t"
          "mov %%eax, %0"
          : "=r"(r) : "r"(x), "r"(y) : "rax", "rcx");
  return r;
}

// x * y as (x & y) * (x | y) + (x & ~y) * (~x & y) (nonlinear).
long mba_mul(long x, long y) {
  long r;
  __asm__("mov %1, %%rax\n\t"
          "and %2, %%rax\n\t"
          "mov %1, %%rcx\n\t"
          "or %2, %%rcx\n\t"
          "imul %%rcx, %%rax\n\t"
          "mov %2, %%rcx\n\t"
          "not %%rcx\n\t"
          "and %1, %%rcx\n\t"
          "mov %1, %%rdx\n\t"
          "not %%rdx\n\t"
          "and %2, %%rdx\n\t"
          "imul %%rdx, %%rcx\n\t"
          "add %%rcx, %%rax\n\t"
          "mov %%rax, %0"
          : "=r"(r) : "r"(x), "r"(y) : "rax", "rcx", "rdx");
  return r;
}
