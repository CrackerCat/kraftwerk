// Jump tables and computed jumps for --resolve (test/Lift/resolve.test).

// Dense switch: a jump table at -O2.
int dense(int x) {
  switch (x) {
  case 0: return 11;
  case 1: return x * 7;
  case 2: return 23 - x;
  case 3: return x << 4;
  case 4: return 5;
  case 5: return x ^ 0x55;
  case 6: return -x;
  case 7: return x * x;
  case 8: return 99;
  default: return -1;
  }
}

// Switch with an offset range and a loop around it.
long interp(const unsigned char *code, long acc) {
  for (int pc = 0; pc < 16; ++pc) {
    switch (code[pc] % 8 + 10) {
    case 10: acc += 3; break;
    case 11: acc *= 5; break;
    case 12: acc ^= 0x1234; break;
    case 13: acc -= pc; break;
    case 14: acc = acc << 1 | acc >> 63; break;
    case 15: acc += code[pc]; break;
    case 16: acc = ~acc; break;
    case 17: return acc;
    }
  }
  return acc;
}

// A computed jump the simplifier folds to a constant, and a branch whose
// condition goes through the stack and folds: its untaken side is junk.
int opaque(int x) {
  int r;
  __asm__ volatile(
      "lea 1f(%%rip), %%rax\n\t"
      "xor $0x5a5a, %%rax\n\t"
      "xor $0x5a5a, %%rax\n\t"
      "jmp *%%rax\n\t"
      ".byte 0x0f, 0x0b\n"   // never reached
      "1:\n\t"
      "push $7\n\t"
      "pop %%rcx\n\t"
      "cmp $7, %%ecx\n\t"
      "je 2f\n\t"
      ".byte 0xff, 0xff, 0xff\n"  // junk on the untaken side
      "2:\n\t"
      "lea 3(%1), %0\n\t"
      : "=r"(r)
      : "r"(x)
      : "rax", "rcx", "cc", "memory");
  return r;
}

// A computed goto through a constant label table: no bound check in sight,
// so the resolver scans the table.
int computed_goto(int i) {
  static void *const labels[] = {&&l0, &&l1, &&l2, &&l3};
  int r = 1;
  goto *labels[i & 3];
l0:
  return r + 10;
l1:
  return r * 7;
l2:
  return r - 30;
l3:
  return r << 5;
}

// The same without the mask: the index is not bounded anywhere.
int computed_goto_unbounded(long i) {
  static void *const labels[] = {&&l0, &&l1, &&l2, &&l3};
  int r = 2;
  goto *labels[i];
l0:
  return r + 10;
l1:
  return r * 7;
l2:
  return r - 30;
l3:
  return r << 5;
}
