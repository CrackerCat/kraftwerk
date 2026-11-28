#ifndef HEBER_CONVERSION_PASSES_H
#define HEBER_CONVERSION_PASSES_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"

namespace heber {

#define GEN_PASS_DECL
#include "heber/Conversion/Passes.h.inc"

/// Patterns rewriting mach.slice / mach.insert / mach.flag into arith.
void populateMachExpandPatterns(mlir::RewritePatternSet &patterns);

#define GEN_PASS_REGISTRATION
#include "heber/Conversion/Passes.h.inc"

} // namespace heber

#endif
