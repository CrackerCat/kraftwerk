add_mlir_library(KraftwerkEmu
  LoaderEmulator.cpp

  LINK_LIBS PUBLIC
  KraftwerkSupport
  PkgConfig::UNICORN
  )
