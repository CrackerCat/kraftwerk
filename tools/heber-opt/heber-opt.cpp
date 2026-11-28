//===- heber-opt.cpp - Heber pass driver ----------------------------------===//

#include "heber/Conversion/Passes.h"
#include "heber/Dialect/Mach/MachDialect.h"
#include "heber/Target/X86/Passes.h"
#ifdef HEBER_HAVE_SIMBA
#include "heber/MBA/MBA.h"
#endif

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::registerTransformsPasses();
  heber::registerHeberConversionPasses();
  heber::x86::registerX86Passes();
#ifdef HEBER_HAVE_SIMBA
  heber::mba::registerMBAPasses();
#endif

  mlir::DialectRegistry registry;
  registry.insert<heber::mach::MachDialect, mlir::arith::ArithDialect, mlir::math::MathDialect,
                  mlir::cf::ControlFlowDialect, mlir::func::FuncDialect,
                  mlir::LLVM::LLVMDialect, mlir::vector::VectorDialect>();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Heber optimizer driver\n", registry));
}
