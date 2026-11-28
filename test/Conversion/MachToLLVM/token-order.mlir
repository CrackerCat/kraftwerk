// RUN: kraftwerk-opt %s -convert-mach-to-llvm -split-input-file -verify-diagnostics

func.func @load_after_store(%m: !mach.mem, %p: i64, %v: i32) -> (i32, !mach.mem) {
  // expected-note @+1 {{replacing store}}
  %m1 = mach.store %v, %m[%p] : i32
  // expected-error @+1 {{reads a memory state after a store has replaced it}}
  %x = mach.load %m[%p] : i32
  return %x, %m1 : i32, !mach.mem
}

// -----

func.func @two_stores(%m: !mach.mem, %p: i64, %v: i32) -> (!mach.mem, !mach.mem) {
  // expected-error @+1 {{memory state is consumed by two stores}}
  %m1 = mach.store %v, %m[%p] : i32
  %m2 = mach.store %v, %m[%p] : i32
  return %m1, %m2 : !mach.mem, !mach.mem
}

// -----

func.func @stale_return(%m: !mach.mem, %p: i64, %v: i32) -> !mach.mem {
  // expected-note @+1 {{replacing store}}
  %m1 = mach.store %v, %m[%p] : i32
  // expected-error @+1 {{passes on a memory state that a store has replaced}}
  return %m : !mach.mem
}

// -----

// Loads before the store are fine.
func.func @ok(%m: !mach.mem, %p: i64, %v: i32) -> (i32, !mach.mem) {
  %x = mach.load %m[%p] : i32
  %m1 = mach.store %v, %m[%p] : i32
  return %x, %m1 : i32, !mach.mem
}

// -----

// A store in one branch and a use of the old state in the other exclude
// each other.
func.func @exclusive_branches(%m: !mach.mem, %p: i64, %v: i32, %c: i1) -> !mach.mem {
  cf.cond_br %c, ^a, ^b
^a:
  %m1 = mach.store %v, %m[%p] : i32
  return %m1 : !mach.mem
^b:
  return %m : !mach.mem
}

// -----

// The old state reaches a later block through a branch.
func.func @stale_after_branch(%m: !mach.mem, %p: i64, %v: i32) -> !mach.mem {
  // expected-note @+1 {{replacing store}}
  %m1 = mach.store %v, %m[%p] : i32
  cf.br ^next
^next:
  // expected-error @+1 {{passes on a memory state that a store has replaced}}
  return %m : !mach.mem
}
