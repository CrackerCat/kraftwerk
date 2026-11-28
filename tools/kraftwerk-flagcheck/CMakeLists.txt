
add_llvm_executable(kraftwerk-flagcheck kraftwerk-flagcheck.cpp)
llvm_update_compile_flags(kraftwerk-flagcheck)
target_link_libraries(kraftwerk-flagcheck PRIVATE
  KraftwerkMach
  MLIRArithDialect
  MLIRFuncDialect
  MLIRTransforms
  MLIRTransformUtils
  PkgConfig::UNICORN
  )
