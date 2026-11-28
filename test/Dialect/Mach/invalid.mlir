// RUN: kraftwerk-opt %s -split-input-file -verify-diagnostics

func.func @slice_oob(%x: i64) -> i32 {
  // expected-error @+1 {{bit range [40, 72) exceeds input width 64}}
  %r = mach.slice %x[40] : i64 -> i32
  return %r : i32
}

// -----

func.func @insert_oob(%x: i16, %v: i8) -> i16 {
  // expected-error @+1 {{bit range [9, 17) exceeds destination width 16}}
  %r = mach.insert %v into %x[9] : i8 into i16
  return %r : i16
}

// -----

func.func @flag_arity(%a: i64) -> i1 {
  // expected-error @+1 {{'add' takes 2 operands, got 1}}
  %r = mach.flag zf, add(%a) : i64
  return %r : i1
}

// -----

func.func @flag_undefined(%a: i64) -> i1 {
  // expected-error @+1 {{'inc' does not define cf}}
  %r = mach.flag cf, inc(%a) : i64
  return %r : i1
}

// -----

func.func @flag_af_logic(%a: i32) -> i1 {
  // expected-error @+1 {{'logic' does not define af}}
  %r = mach.flag af, logic(%a) : i32
  return %r : i1
}

// -----

func.func @flag_carry(%a: i64, %c: i8) -> i1 {
  // expected-error @+1 {{carry operand must be i1}}
  %r = mach.flag cf, adc(%a, %a, %c) : i64, i64, i8
  return %r : i1
}

// -----

func.func @load_width(%m: !mach.mem, %p: i64) -> i12 {
  // expected-error @+1 {{access width must be a multiple of 8 bits}}
  %r = mach.load %m[%p] : i12
  return %r : i12
}

// -----

func.func @concat_width(%a: i32) -> i48 {
  // expected-error @+1 {{parts are 32 bits wide, the result 48}}
  %c = mach.concat %a : i32 -> i48
  return %c : i48
}

// -----

func.func @bitcast_width(%a: i128) -> vector<2xi32> {
  // expected-error @+1 {{needs integer or integer-vector types of equal width}}
  %v = mach.bitcast %a : i128 to vector<2xi32>
  return %v : vector<2xi32>
}
