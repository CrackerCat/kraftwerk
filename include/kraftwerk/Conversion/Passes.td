#ifndef KRAFTWERK_CONVERSION_PASSES_TD
#define KRAFTWERK_CONVERSION_PASSES_TD

include "mlir/Pass/PassBase.td"

def MachExpand : Pass<"mach-expand"> {
  let summary = "Expand mach bit views and lazy flags into arith";
  let description = [{
    Rewrites `mach.slice`, `mach.insert` and `mach.flag` into `arith` ops.
    Memory, undef and control ops are left for `convert-mach-to-llvm`.
  }];
  let dependentDialects = ["::mlir::arith::ArithDialect"];
}

def MachVectorize : Pass<"mach-vectorize"> {
  let summary = "Rewrite lane-wise mach.concat trees into vector ops";
  let description = [{
    A `mach.concat` whose parts compute the same expression per lane (the
    SSE semantics build these) becomes that expression on vectors, viewed
    through `mach.bitcast`. Leaves: lane-aligned slices (vector views and
    shuffles), constants, a shared value (broadcast), `mach.undef`.
  }];
  let dependentDialects = ["::mlir::arith::ArithDialect",
                           "::mlir::vector::VectorDialect"];
}

def ConvertMachToLLVM : Pass<"convert-mach-to-llvm", "::mlir::ModuleOp"> {
  let summary = "Lower mach (with func, cf and arith) to the llvm dialect";
  let description = [{
    `!mach.mem` becomes an unused `i1` that keeps the token's place in
    signatures; loads and stores become `llvm.load`/`llvm.store` through
    `inttoptr` in block order. `mach.undef` becomes `freeze poison`.
    Unresolved jumps and calls become calls to the runtime hooks
    `__kraftwerk_jump_indirect` and `__kraftwerk_call*`. No `mustprogress` or other
    forward-progress attribute is ever added.
  }];
  let options = [
    Option<"callBridge", "call-bridge", "bool", /*default=*/"false",
           "Lower calls to __kraftwerk_call_state(target, buffer) with the "
           "state in 16-byte slots (for embedders that run callees)">
  ];
  let dependentDialects = ["::mlir::LLVM::LLVMDialect"];
}

#endif
