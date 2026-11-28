add_mlir_dialect_library(HeberMach
  MachDialect.cpp
  MachOps.cpp
  FlagSemantics.cpp

  ADDITIONAL_HEADER_DIRS
  ${HEBER_SOURCE_DIR}/include/heber/Dialect/Mach

  DEPENDS
  MLIRMachOpsIncGen
  MLIRMachEnumsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRArithDialect
  MLIRSideEffectInterfaces
  MLIRControlFlowInterfaces
  )
