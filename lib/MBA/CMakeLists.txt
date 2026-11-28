add_mlir_library(KraftwerkMBA
  SimplifyMBA.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRFuncDialect
  MLIRPass
  SiMBA::Core
  )
