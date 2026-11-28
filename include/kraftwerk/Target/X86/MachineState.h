//===- MachineState.h - x86-64 machine state layout ------------*- C++ -*-===//
//
// The lifted function signature and every block's arguments are the full
// machine state in this order:
//   16 GPRs (i64), 6 status flags (i1), 16 XMM registers (i128),
//   the fs and gs segment bases (i64), memory.
// The C struct `kraftwerk_x86_state` (lifted test wrappers) uses the same order.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_X86_MACHINESTATE_H
#define KRAFTWERK_TARGET_X86_MACHINESTATE_H

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cstdint>

namespace kraftwerk::x86 {

enum class Reg : unsigned {
  RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI,
  R8, R9, R10, R11, R12, R13, R14, R15
};

constexpr unsigned kNumGPRs = 16;
constexpr unsigned kNumFlags = 6; // order of mach::FlagKind
constexpr unsigned kNumXMMs = 16;
constexpr unsigned kNumSegs = 2;  // fs base, gs base
constexpr unsigned kNumStateValues =
    kNumGPRs + kNumFlags + kNumXMMs + kNumSegs + 1;

/// x86 condition codes, named as in the Jcc/SETcc/CMOVcc mnemonics.
enum class CondCode {
  O, NO, B, NB, Z, NZ, BE, NBE, S, NS, P, NP, L, NL, LE, NLE
};

const char *regName(Reg r);
const char *flagName(unsigned i);
const char *segName(unsigned i);

/// SSA values of the machine state at one program point.
struct MachineState {
  std::array<mlir::Value, kNumGPRs> gpr;
  std::array<mlir::Value, kNumFlags> flags;
  std::array<mlir::Value, kNumXMMs> xmm;
  std::array<mlir::Value, kNumSegs> seg; // fs base, gs base
  mlir::Value mem;

  llvm::SmallVector<mlir::Value> flatten() const;
  static MachineState fromRange(mlir::ValueRange values);
  static llvm::SmallVector<mlir::Type> types(mlir::MLIRContext *ctx);
};

/// C layout used by test wrappers: field offsets in bytes.
struct StateLayout {
  static constexpr unsigned gpr(unsigned i) { return 8 * i; }
  static constexpr unsigned flag(unsigned i) { return 128 + i; }
  static constexpr unsigned xmm(unsigned i) { return 144 + 16 * i; }
  static constexpr unsigned seg(unsigned i) {
    return 144 + 16 * kNumXMMs + 8 * i;
  }
  static constexpr unsigned size = 144 + 16 * kNumXMMs + 8 * kNumSegs;
};

} // namespace kraftwerk::x86

#endif
