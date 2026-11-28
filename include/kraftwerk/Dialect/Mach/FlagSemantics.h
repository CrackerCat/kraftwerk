//===- FlagSemantics.h - x86-style status flag semantics -------*- C++ -*-===//
//
// One definition of what each `mach.flag` computes, in two forms: constant
// evaluation on APInts (folding) and arith IR (expansion before export).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_DIALECT_MACH_FLAGSEMANTICS_H
#define KRAFTWERK_DIALECT_MACH_FLAGSEMANTICS_H

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/APInt.h"

namespace kraftwerk::mach {

/// Number of operands `kind` takes (the carry of adc/sbb counts).
unsigned flagOpArity(FlagOp kind);

/// False for flags the operation leaves undefined or unchanged.
bool isFlagDefined(FlagKind flag, FlagOp kind);

/// Constant value of `flag` for `kind` applied to `args`. `args` must match
/// the arity; the carry operand is a 1-bit APInt.
bool evalFlag(FlagKind flag, FlagOp kind, llvm::ArrayRef<llvm::APInt> args);

/// Emits arith ops computing `flag` for `kind` applied to `args`; returns i1.
mlir::Value buildFlag(mlir::OpBuilder &b, mlir::Location loc, FlagKind flag,
                      FlagOp kind, mlir::ValueRange args);

} // namespace kraftwerk::mach

#endif
