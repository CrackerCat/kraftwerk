set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name HeberConversion)
add_public_tablegen_target(HeberConversionPassIncGen)
