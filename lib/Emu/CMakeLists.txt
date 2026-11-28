add_mlir_library(KraftwerkEmu
  LoaderEmulator.cpp
  WinEnvironment.cpp

  LINK_LIBS PUBLIC
  KraftwerkSupport
  PkgConfig::UNICORN
  )
