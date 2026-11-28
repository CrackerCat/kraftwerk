add_llvm_executable(heber-lift heber-lift.cpp)
llvm_update_compile_flags(heber-lift)
target_link_libraries(heber-lift PRIVATE
  HeberX86
  HeberMachToLLVM
  MLIRBuiltinToLLVMIRTranslation
  MLIRLLVMToLLVMIRTranslation
  MLIRTargetLLVMIRExport
  MLIRTransforms
  )
if(HEBER_HAVE_SIMBA)
  target_link_libraries(heber-lift PRIVATE HeberMBA)
endif()
