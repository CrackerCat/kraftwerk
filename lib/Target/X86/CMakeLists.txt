set(LLVM_TARGET_DEFINITIONS X86Semantics.td)
tablegen(HEBER X86Semantics.inc -gen-x86-semantics
  -I ${HEBER_SOURCE_DIR}/include)
add_public_tablegen_target(HeberX86SemanticsIncGen)

add_mlir_library(HeberX86
  FoldImageLoads.cpp
  Lifter.cpp
  MachineState.cpp
  PromoteStack.cpp
  PruneState.cpp
  Resolve.cpp
  SemBuilder.cpp
  X86Semantics.cpp

  DEPENDS
  HeberX86SemanticsIncGen

  LINK_LIBS PUBLIC
  HeberMach
  HeberSupport
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRPass
  MLIRTransforms
  Zydis::Zydis
  )
target_include_directories(obj.HeberX86 PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
