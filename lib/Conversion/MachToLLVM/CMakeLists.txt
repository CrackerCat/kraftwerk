add_mlir_conversion_library(HeberMachToLLVM
  MachExpand.cpp
  MachVectorize.cpp
  MachToLLVM.cpp

  DEPENDS
  HeberConversionPassIncGen

  LINK_LIBS PUBLIC
  HeberMach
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
