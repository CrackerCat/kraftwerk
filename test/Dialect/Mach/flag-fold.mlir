// RUN: kraftwerk-opt %s -canonicalize | FileCheck %s

// Constant flag evaluation against known x86 results.
// CHECK-LABEL: @fold
// CHECK-DAG: %[[T:.*]] = arith.constant true
// CHECK-DAG: %[[F:.*]] = arith.constant false
// CHECK: return %[[T]], %[[T]], %[[T]], %[[T]], %[[F]], %[[T]], %[[T]], %[[T]], %[[T]], %[[T]], %[[F]], %[[T]]
func.func @fold() -> (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1) {
  %ff = arith.constant 255 : i8
  %one = arith.constant 1 : i8
  %max = arith.constant 127 : i8
  %min = arith.constant -128 : i8
  %zero = arith.constant 0 : i8
  %t = arith.constant true
  // 0xff + 1 = 0: CF=1 ZF=1 AF=1 PF=1 OF=0
  %a0 = mach.flag cf, add(%ff, %one) : i8, i8
  %a1 = mach.flag zf, add(%ff, %one) : i8, i8
  %a2 = mach.flag af, add(%ff, %one) : i8, i8
  %a3 = mach.flag pf, add(%ff, %one) : i8, i8
  %a4 = mach.flag of, add(%ff, %one) : i8, i8
  // 0x7f + 1: OF=1 SF=1
  %b0 = mach.flag of, add(%max, %one) : i8, i8
  %b1 = mach.flag sf, add(%max, %one) : i8, i8
  // 0 - 1: CF=1
  %c0 = mach.flag cf, sub(%zero, %one) : i8, i8
  // 0 - 0 - carry: CF=1 (borrow propagates)
  %c1 = mach.flag cf, sbb(%zero, %zero, %t) : i8, i8, i1
  // 0xff + 0 + carry: CF=1
  %c2 = mach.flag cf, adc(%ff, %zero, %t) : i8, i8, i1
  // neg 0: CF=0; neg -128: OF=1
  %d0 = mach.flag cf, neg(%zero) : i8
  %d1 = mach.flag of, neg(%min) : i8
  return %a0, %a1, %a2, %a3, %a4, %b0, %b1, %c0, %c1, %c2, %d0, %d1
      : i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i1
}
