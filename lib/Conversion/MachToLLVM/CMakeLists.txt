add_mlir_conversion_library(KraftwerkMachToLLVM
  MachExpand.cpp
  MachVectorize.cpp
  MachToLLVM.cpp

  DEPENDS
  KraftwerkConversionPassIncGen

  LINK_LIBS PUBLIC
  KraftwerkMach
  MLIRArithDialect
  MLIRArithToLLVM
  MLIRControlFlowToLLVM
  MLIRFuncToLLVM
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRMathToLLVM
  MLIRVectorDialect
  MLIRVectorToLLVM
  MLIRUBToLLVM
  MLIRPass
  MLIRTransforms
  MLIRTransformUtils
  )
