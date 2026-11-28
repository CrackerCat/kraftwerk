#ifndef KRAFTWERK_CONVERSION_PASSES_H
#define KRAFTWERK_CONVERSION_PASSES_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

namespace kraftwerk {

#define GEN_PASS_DECL
#include "kraftwerk/Conversion/Passes.h.inc"

/// Patterns rewriting mach.slice / mach.insert / mach.flag into arith.
void populateMachExpandPatterns(mlir::RewritePatternSet &patterns);

#define GEN_PASS_REGISTRATION
#include "kraftwerk/Conversion/Passes.h.inc"

} // namespace kraftwerk

#endif
