// RUN: kraftwerk-opt %s -mach-expand | FileCheck %s

// CHECK-LABEL: @slice
// CHECK: %[[C:.*]] = arith.constant 8 : i64
// CHECK: %[[S:.*]] = arith.shrui %arg0, %[[C]] : i64
// CHECK: %[[T:.*]] = arith.trunci %[[S]] : i64 to i8
// CHECK: return %[[T]]
func.func @slice(%x: i64) -> i8 {
  %r = mach.slice %x[8] : i64 -> i8
  return %r : i8
}

// CHECK-LABEL: @insert
// CHECK-DAG: %[[C:.*]] = arith.constant 8 : i64
// CHECK-DAG: %[[M:.*]] = arith.constant -65281 : i64
// CHECK: %[[K:.*]] = arith.andi %arg0, %[[M]] : i64
// CHECK: %[[E:.*]] = arith.extui %arg1 : i8 to i64
// CHECK: %[[V:.*]] = arith.shli %[[E]], %[[C]] : i64
// CHECK: %[[R:.*]] = arith.ori %[[K]], %[[V]] : i64
// CHECK: return %[[R]]
func.func @insert(%x: i64, %v: i8) -> i64 {
  %r = mach.insert %v into %x[8] : i8 into i64
  return %r : i64
}

// CHECK-LABEL: @flag
// CHECK-NOT: mach.flag
// CHECK: arith.subi
// CHECK: arith.cmpi eq
func.func @flag(%a: i32, %b: i32) -> i1 {
  %zf = mach.flag zf, sub(%a, %b) : i32, i32
  return %zf : i1
}
