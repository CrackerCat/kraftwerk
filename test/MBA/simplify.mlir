// REQUIRES: simba
// RUN: kraftwerk-opt %s -mba-simplify -canonicalize -split-input-file | FileCheck %s

// Nested linear MBAs, simplified bottom-up: the inner sum is abstracted as a
// variable under the bitwise operators of the outer one.
// CHECK-LABEL: @nested
// CHECK-NEXT: %[[S:.*]] = arith.addi %arg0, %arg1 : i64
// CHECK-NEXT: %[[T:.*]] = arith.addi %[[S]], %arg2 : i64
// CHECK-NEXT: return %[[T]]
func.func @nested(%x: i64, %y: i64, %z: i64) -> i64 {
  %c2 = arith.constant 2 : i64
  %a = arith.xori %x, %y : i64
  %b = arith.andi %x, %y : i64
  %c = arith.muli %b, %c2 : i64
  %d = arith.addi %a, %c : i64
  %e = arith.ori %d, %z : i64
  %f = arith.andi %d, %z : i64
  %g = arith.addi %e, %f : i64
  return %g : i64
}

// -----

// ~y is xor with all ones: (x & ~y) - (~x & y) == x - y.
// CHECK-LABEL: @sub
// CHECK-NEXT: %[[R:.*]] = arith.subi %arg0, %arg1 : i32
// CHECK-NEXT: return %[[R]]
func.func @sub(%x: i32, %y: i32) -> i32 {
  %m = arith.constant -1 : i32
  %ny = arith.xori %y, %m : i32
  %nx = arith.xori %x, %m : i32
  %a = arith.andi %x, %ny : i32
  %b = arith.andi %nx, %y : i32
  %r = arith.subi %a, %b : i32
  return %r : i32
}

// -----

// Plain arithmetic or plain bitwise code is left alone.
// CHECK-LABEL: @plain
// CHECK: arith.andi
// CHECK: arith.ori
func.func @plain(%x: i64, %y: i64) -> i64 {
  %a = arith.andi %x, %y : i64
  %b = arith.ori %a, %x : i64
  return %b : i64
}
