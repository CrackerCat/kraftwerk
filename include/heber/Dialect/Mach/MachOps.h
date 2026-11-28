#ifndef HEBER_DIALECT_MACH_MACHOPS_H
#define HEBER_DIALECT_MACH_MACHOPS_H

#include "heber/Dialect/Mach/MachDialect.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "heber/Dialect/Mach/MachEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "heber/Dialect/Mach/MachOpsTypes.h.inc"

#define GET_OP_CLASSES
#include "heber/Dialect/Mach/MachOps.h.inc"

#endif
