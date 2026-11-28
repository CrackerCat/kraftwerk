
add_llvm_executable(heber-flagcheck heber-flagcheck.cpp)
llvm_update_compile_flags(heber-flagcheck)
target_link_libraries(heber-flagcheck PRIVATE
  HeberMach
  MLIRArithDialect
  MLIRFuncDialect
  MLIRTransforms
  MLIRTransformUtils
  PkgConfig::UNICORN
  )
