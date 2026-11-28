set(LLVM_LINK_COMPONENTS Core OrcJIT Support nativecodegen native)
add_llvm_executable(heber-difftest heber-difftest.cpp)
llvm_update_compile_flags(heber-difftest)
target_link_libraries(heber-difftest PRIVATE
  HeberX86
  HeberMachToLLVM
  MLIRBuiltinToLLVMIRTranslation
  MLIRExecutionEngine
  MLIRLLVMToLLVMIRTranslation
  MLIRTargetLLVMIRExport
  MLIRTransforms
  PkgConfig::UNICORN
  )
if(HEBER_HAVE_SIMBA)
  target_link_libraries(heber-difftest PRIVATE HeberMBA)
endif()
