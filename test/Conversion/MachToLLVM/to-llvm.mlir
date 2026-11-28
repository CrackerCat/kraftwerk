// RUN: kraftwerk-opt %s -convert-mach-to-llvm | FileCheck %s
// RUN: kraftwerk-opt %s -convert-mach-to-llvm | mlir-translate -mlir-to-llvmir | FileCheck %s --check-prefix=IR

// CHECK-DAG: llvm.func @__kraftwerk_jump_indirect(i64, ...)
// CHECK-DAG: llvm.func @__kraftwerk_call.i64.i1.from.i64.i64.i1(i64, i64, i1) -> !llvm.struct<(i64, i1)>

// CHECK-LABEL: llvm.func @block
// CHECK-SAME: (%{{.*}}: i64, %[[M:.*]]: i1, %[[P:.*]]: i64)
func.func @block(%rax: i64, %m: !mach.mem, %p: i64) -> (i64, !mach.mem) {
  // CHECK: %[[PTR:.*]] = llvm.inttoptr %[[P]] : i64 to !llvm.ptr
  // CHECK: llvm.load %[[PTR]] {alignment = 1 : i64} : !llvm.ptr -> i32
  %x = mach.load %m[%p] : i32
  %r = mach.insert %x into %rax[0] : i32 into i64
  // CHECK: llvm.store %{{.*}}, %{{.*}} {alignment = 1 : i64} : i8, !llvm.ptr
  %b = mach.slice %r[8] : i64 -> i8
  %m1 = mach.store %b, %m[%p] : i8
  // CHECK: llvm.freeze
  %u = mach.undef : i64
  %s = arith.xori %r, %u : i64
  // CHECK: llvm.return
  return %s, %m1 : i64, !mach.mem
}

// CHECK-LABEL: llvm.func @exit
func.func @exit(%t: i64, %rax: i64, %m: !mach.mem) {
  // CHECK: llvm.call @__kraftwerk_call.i64.i1.from.i64.i64.i1
  %r, %m1 = mach.call %t(%rax, %m) : (i64, !mach.mem) -> (i64, !mach.mem)
  // CHECK: llvm.call @__kraftwerk_jump_indirect(%{{.*}}, %{{.*}}, %{{.*}}) vararg
  // CHECK-NEXT: llvm.unreachable
  mach.jump_indirect %t(%r, %m1 : i64, !mach.mem)
}

// An exitless loop must survive export: no forward-progress assumption.
// CHECK-LABEL: llvm.func @spin
// CHECK-NOT: mustprogress
func.func @spin(%x: i64) {
  cf.br ^loop(%x : i64)
^loop(%v: i64):
  %c = arith.constant 1 : i64
  %n = arith.addi %v, %c : i64
  cf.br ^loop(%n : i64)
}

// IR-NOT: mustprogress
// IR: define void @spin(

// CHECK-LABEL: llvm.func @trap
// CHECK: llvm.intr.trap
// CHECK-NEXT: llvm.unreachable
func.func @trap() {
  mach.trap
}

// -----

// CHECK-LABEL: @vector_lanes
// CHECK: llvm.bitcast %{{.*}} : i128 to vector<4xi32>
// CHECK: llvm.add %{{.*}}, %{{.*}} : vector<4xi32>
// CHECK: llvm.bitcast %{{.*}} : vector<4xi32> to i128
func.func @vector_lanes(%x: i128) -> i128 {
  %v = mach.bitcast %x : i128 to vector<4xi32>
  %s = arith.addi %v, %v : vector<4xi32>
  %r = mach.bitcast %s : vector<4xi32> to i128
  return %r : i128
}

// -----

// CHECK-LABEL: @concat_expand
// CHECK: llvm.zext
// CHECK: llvm.shl
// CHECK: llvm.or
func.func @concat_expand(%a: i32, %b: i32) -> i64 {
  %c = mach.concat %a, %b : i32, i32 -> i64
  return %c : i64
}
