add_mlir_library(HeberMBA
  SimplifyMBA.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRFuncDialect
  MLIRPass
  SiMBA::Core
  )
