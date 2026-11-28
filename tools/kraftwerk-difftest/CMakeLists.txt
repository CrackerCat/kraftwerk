set(LLVM_LINK_COMPONENTS Core OrcJIT Support nativecodegen native)
add_llvm_executable(kraftwerk-difftest kraftwerk-difftest.cpp)
llvm_update_compile_flags(kraftwerk-difftest)
target_link_libraries(kraftwerk-difftest PRIVATE
  KraftwerkX86
  KraftwerkEmu
  KraftwerkMachToLLVM
  MLIRBuiltinToLLVMIRTranslation
  MLIRExecutionEngine
  MLIRLLVMToLLVMIRTranslation
  MLIRTargetLLVMIRExport
  MLIRTransforms
  PkgConfig::UNICORN
  )
if(KRAFTWERK_HAVE_SIMBA)
  target_link_libraries(kraftwerk-difftest PRIVATE KraftwerkMBA)
endif()
