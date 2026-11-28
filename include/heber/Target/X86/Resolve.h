//===- Resolve.h - Iterative control-flow resolution -----------*- C++ -*-===//
//
// Lifts a function, simplifies it, and feeds what the simplified code proves
// back into the lifter until nothing changes (see Resolve.cpp).
//
//===----------------------------------------------------------------------===//

#ifndef HEBER_TARGET_X86_RESOLVE_H
#define HEBER_TARGET_X86_RESOLVE_H

#include "heber/Target/X86/Lifter.h"
#include "heber/Target/X86/Passes.h"

namespace heber::x86 {

struct ResolveOptions {
  unsigned maxIterations = 16;
  /// Largest jump table (entries) that is enumerated.
  unsigned maxTableEntries = 4096;
  /// Stack promotion during resolution (computed targets often go through
  /// the stack); with a convention also state pruning.
  PromoteStackOptions stack;
};

struct ResolveStats {
  unsigned iterations = 0;
  unsigned tables = 0;          // indirect jumps resolved as jump tables
  unsigned constantTargets = 0; // indirect jumps with one constant target
  unsigned foldedBranches = 0;  // conditional branches proven constant
  unsigned revoked = 0;         // branch decisions taken back
  unsigned unresolved = 0;      // jump_indirect left in the final lift
};

/// liftFunction with resolution of indirect jumps (jump tables, constant
/// targets) and constant conditional branches. `options` supplies the base
/// options (its resolution fields are overwritten).
mlir::FailureOr<mlir::func::FuncOp>
liftFunctionResolved(mlir::ModuleOp module, const BinaryImage &image,
                     uint64_t entry, llvm::StringRef name,
                     const LiftOptions &options,
                     const ResolveOptions &resolve = {},
                     ResolveStats *stats = nullptr);

} // namespace heber::x86

#endif
