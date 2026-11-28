add_mlir_dialect_library(KraftwerkMach
  MachDialect.cpp
  MachOps.cpp
  FlagSemantics.cpp

  ADDITIONAL_HEADER_DIRS
  ${KRAFTWERK_SOURCE_DIR}/include/kraftwerk/Dialect/Mach

  DEPENDS
  MLIRMachOpsIncGen
  MLIRMachEnumsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRArithDialect
  MLIRSideEffectInterfaces
  MLIRControlFlowInterfaces
  )
