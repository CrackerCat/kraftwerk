// Instantiates the semantics generated from X86Semantics.td.
#include "kraftwerk/Target/X86/SemBuilder.h"

using namespace kraftwerk::x86;
using mlir::Value;
using FlagKind = kraftwerk::mach::FlagKind;
using FlagOp = kraftwerk::mach::FlagOp;

#include "X86Semantics.inc"
