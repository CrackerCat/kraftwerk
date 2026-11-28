// Instantiates the semantics generated from X86Semantics.td.
#include "heber/Target/X86/SemBuilder.h"

using namespace heber::x86;
using mlir::Value;
using FlagKind = heber::mach::FlagKind;
using FlagOp = heber::mach::FlagOp;

#include "X86Semantics.inc"
