// RUN: kraftwerk-opt %s -mach-vectorize -canonicalize -split-input-file | FileCheck %s

// Lane-wise add (paddd).
// CHECK-LABEL: @add_lanes
// CHECK-DAG: %[[A:.*]] = mach.bitcast %arg0 : i128 to vector<4xi32>
// CHECK-DAG: %[[B:.*]] = mach.bitcast %arg1 : i128 to vector<4xi32>
// CHECK: %[[S:.*]] = arith.addi %[[A]], %[[B]] : vector<4xi32>
// CHECK: %[[R:.*]] = mach.bitcast %[[S]] : vector<4xi32> to i128
// CHECK: return %[[R]]
func.func @add_lanes(%x: i128, %y: i128) -> i128 {
  %a0 = mach.slice %x[0] : i128 -> i32
  %a1 = mach.slice %x[32] : i128 -> i32
  %a2 = mach.slice %x[64] : i128 -> i32
  %a3 = mach.slice %x[96] : i128 -> i32
  %b0 = mach.slice %y[0] : i128 -> i32
  %b1 = mach.slice %y[32] : i128 -> i32
  %b2 = mach.slice %y[64] : i128 -> i32
  %b3 = mach.slice %y[96] : i128 -> i32
  %s0 = arith.addi %a0, %b0 : i32
  %s1 = arith.addi %a1, %b1 : i32
  %s2 = arith.addi %a2, %b2 : i32
  %s3 = arith.addi %a3, %b3 : i32
  %r = mach.concat %s0, %s1, %s2, %s3 : i32, i32, i32, i32 -> i128
  return %r : i128
}

// -----

// Lane permutation of two sources (unpcklps-like), and a shared shift
// count (broadcast) with per-lane constants.
// CHECK-LABEL: @shuffle_and_broadcast
// CHECK-DAG: vector.shuffle %{{.*}}, %{{.*}} [0, 4, 1, 5] : vector<4xi32>, vector<4xi32>
// CHECK-DAG: arith.constant dense<[1, 2, 3, 4]> : vector<4xi32>
// CHECK-DAG: vector.broadcast %arg2 : i32 to vector<4xi32>
func.func @shuffle_and_broadcast(%x: i128, %y: i128, %c: i32) -> i128 {
  %a0 = mach.slice %x[0] : i128 -> i32
  %b0 = mach.slice %y[0] : i128 -> i32
  %a1 = mach.slice %x[32] : i128 -> i32
  %b1 = mach.slice %y[32] : i128 -> i32
  %k1 = arith.constant 1 : i32
  %k2 = arith.constant 2 : i32
  %k3 = arith.constant 3 : i32
  %k4 = arith.constant 4 : i32
  %m0 = arith.muli %a0, %k1 : i32
  %m1 = arith.muli %b0, %k2 : i32
  %m2 = arith.muli %a1, %k3 : i32
  %m3 = arith.muli %b1, %k4 : i32
  %s0 = arith.shli %m0, %c : i32
  %s1 = arith.shli %m1, %c : i32
  %s2 = arith.shli %m2, %c : i32
  %s3 = arith.shli %m3, %c : i32
  %r = mach.concat %s0, %s1, %s2, %s3 : i32, i32, i32, i32 -> i128
  return %r : i128
}

// -----

// Lanes that compute different things stay scalar.
// CHECK-LABEL: @mixed
// CHECK-NOT: vector
// CHECK: mach.concat
func.func @mixed(%x: i64, %y: i64) -> i64 {
  %a0 = mach.slice %x[0] : i64 -> i32
  %a1 = mach.slice %x[32] : i64 -> i32
  %b0 = mach.slice %y[0] : i64 -> i32
  %b1 = mach.slice %y[32] : i64 -> i32
  %s0 = arith.addi %a0, %b0 : i32
  %s1 = arith.subi %a1, %b1 : i32
  %r = mach.concat %s0, %s1 : i32, i32 -> i64
  return %r : i64
}
