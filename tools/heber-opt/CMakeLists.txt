add_llvm_executable(heber-opt heber-opt.cpp)
llvm_update_compile_flags(heber-opt)
target_link_libraries(heber-opt PRIVATE
  HeberMach
  HeberMachToLLVM
  HeberX86
  MLIRArithDialect
  MLIRControlFlowDialect
  MLIRFuncDialect
  MLIRLLVMDialect
  MLIRMathDialect
  MLIROptLib
  MLIRTransforms
  )
mlir_check_all_link_libraries(heber-opt)
if(HEBER_HAVE_SIMBA)
  target_link_libraries(heber-opt PRIVATE HeberMBA)
endif()
