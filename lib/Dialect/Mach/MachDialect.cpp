#include "kraftwerk/Dialect/Mach/MachDialect.h"
#include "kraftwerk/Dialect/Mach/MachOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace kraftwerk::mach;

#include "kraftwerk/Dialect/Mach/MachOpsDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "kraftwerk/Dialect/Mach/MachOpsTypes.cpp.inc"

void MachDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "kraftwerk/Dialect/Mach/MachOps.cpp.inc"
      >();
  registerTypes();
}

void MachDialect::registerTypes() {
  addTypes<
#define GET_TYPEDEF_LIST
#include "kraftwerk/Dialect/Mach/MachOpsTypes.cpp.inc"
      >();
}

Operation *MachDialect::materializeConstant(OpBuilder &builder,
                                            Attribute value, Type type,
                                            Location loc) {
  if (auto intAttr = dyn_cast<IntegerAttr>(value))
    if (intAttr.getType() == type)
      return arith::ConstantOp::create(builder, loc, type, intAttr);
  return nullptr;
}
