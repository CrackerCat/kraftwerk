// RUN: kraftwerk-opt %s | kraftwerk-opt | FileCheck %s

// CHECK-LABEL: func.func @views
func.func @views(%rax: i64, %v: i8) -> (i32, i64) {
  // CHECK: mach.slice %{{.*}}[0] : i64 -> i32
  %eax = mach.slice %rax[0] : i64 -> i32
  // CHECK: mach.insert %{{.*}} into %{{.*}}[8] : i8 into i64
  %r = mach.insert %v into %rax[8] : i8 into i64
  return %eax, %r : i32, i64
}

// CHECK-LABEL: func.func @flags
func.func @flags(%a: i64, %b: i64, %c: i1) -> (i1, i1, i1) {
  // CHECK: mach.flag zf, sub(%{{.*}}, %{{.*}}) : i64, i64
  %zf = mach.flag zf, sub(%a, %b) : i64, i64
  // CHECK: mach.flag cf, adc(%{{.*}}, %{{.*}}, %{{.*}}) : i64, i64, i1
  %cf = mach.flag cf, adc(%a, %b, %c) : i64, i64, i1
  // CHECK: mach.flag of, logic(%{{.*}}) : i64
  %of = mach.flag of, logic(%a) : i64
  return %zf, %cf, %of : i1, i1, i1
}

// CHECK-LABEL: func.func @memory
func.func @memory(%m: !mach.mem, %p: i64) -> (i32, !mach.mem) {
  // CHECK: mach.load %{{.*}}[%{{.*}}] : i32
  %x = mach.load %m[%p] : i32
  // CHECK: mach.store %{{.*}}, %{{.*}}[%{{.*}}] : i32
  %m1 = mach.store %x, %m[%p] : i32
  return %x, %m1 : i32, !mach.mem
}

// CHECK-LABEL: func.func @control
func.func @control(%t: i64, %rax: i64, %m: !mach.mem) {
  // CHECK: mach.undef : i64
  %u = mach.undef : i64
  // CHECK: mach.call %{{.*}}(%{{.*}}, %{{.*}}) : (i64, !mach.mem) -> (i64, !mach.mem)
  %r, %m1 = mach.call %t(%rax, %m) : (i64, !mach.mem) -> (i64, !mach.mem)
  // CHECK: mach.jump_indirect %{{.*}}(%{{.*}}, %{{.*}}, %{{.*}} : i64, i64, !mach.mem)
  mach.jump_indirect %t(%r, %u, %m1 : i64, i64, !mach.mem)
}
