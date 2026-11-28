#ifndef KRAFTWERK_DIALECT_MACH_MACHOPS_H
#define KRAFTWERK_DIALECT_MACH_MACHOPS_H

#include "kraftwerk/Dialect/Mach/MachDialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "kraftwerk/Dialect/Mach/MachEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "kraftwerk/Dialect/Mach/MachOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "kraftwerk/Dialect/Mach/MachOps.h.inc"

#endif
