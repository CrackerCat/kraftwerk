add_mlir_dialect(MachOps mach)
add_mlir_doc(MachOps MachOps Mach/ -gen-op-doc)

set(LLVM_TARGET_DEFINITIONS MachOps.td)
mlir_tablegen(MachEnums.h.inc -gen-enum-decls)
mlir_tablegen(MachEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(MLIRMachEnumsIncGen)
