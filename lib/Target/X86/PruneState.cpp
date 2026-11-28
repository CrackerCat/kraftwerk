//===- PruneState.cpp - Drop state a calling convention makes dead --------===//
//
// x86-prune-state applies a calling convention (SysV or Win64) to lifted
// functions:
//
// - return: only the return registers (SysV rax, rdx, xmm0, xmm1; Win64
//   rax, xmm0), the callee-saved registers, rsp, the fs/gs bases and memory
//   are live; every other state value is replaced by mach.undef, so the
//   computations that only fed it disappear.
// - call: the callee reads only its argument registers (plus rax on SysV,
//   the vector-register count of variadic calls) and the callee-saved
//   registers, which it returns unchanged. Other operands become
//   mach.undef, and the callee-saved results are replaced by the operands.
// - jump_indirect through a fixed address (a tail call, see
//   PromoteStack.cpp): like a call's operands, since the target returns to
//   this function's caller.
//
// The lifted function then implements only the convention's contract:
// kraftwerk-difftest --abi compares just those registers.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/X86/Passes.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Target/X86/MachineState.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/BitVector.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::x86;

namespace {

constexpr unsigned kXmm0 = kXmmIdx0;
constexpr unsigned kSeg0 = kSegIdx0;

unsigned gpr(Reg r) { return unsigned(r); }
unsigned xmm(unsigned i) { return kXmm0 + i; }
unsigned ymmh(unsigned i) { return kYmmhIdx0 + i; }

} // namespace

ConventionInfo kraftwerk::x86::conventionInfo(Convention c) {
  ConventionInfo info;
  info.calleeSaved.resize(kNumStateValues);
  info.returned.resize(kNumStateValues);
  info.arguments.resize(kNumStateValues);
  // Always preserved: rsp (balanced calls), the segment bases, memory.
  for (unsigned i : {gpr(Reg::RSP), kSeg0, kSeg0 + 1, kMemIdx})
    info.calleeSaved.set(i);
  if (c == Convention::SysV) {
    for (Reg r : {Reg::RBX, Reg::RBP, Reg::R12, Reg::R13, Reg::R14, Reg::R15})
      info.calleeSaved.set(gpr(r));
    for (Reg r : {Reg::RAX, Reg::RDX})
      info.returned.set(gpr(r));
    info.returned.set(xmm(0));
    info.returned.set(xmm(1));
    info.returned.set(ymmh(0)); // __m256 results
    for (Reg r : {Reg::RDI, Reg::RSI, Reg::RDX, Reg::RCX, Reg::R8, Reg::R9,
                  Reg::RAX})
      info.arguments.set(gpr(r));
    for (unsigned i = 0; i < 8; ++i) {
      info.arguments.set(xmm(i));
      info.arguments.set(ymmh(i)); // __m256 arguments
    }
  } else if (c == Convention::Win64) {
    for (Reg r : {Reg::RBX, Reg::RBP, Reg::RDI, Reg::RSI, Reg::R12, Reg::R13,
                  Reg::R14, Reg::R15})
      info.calleeSaved.set(gpr(r));
    // Only the low halves of xmm6-15 are preserved; the upper ymm halves
    // are volatile in both conventions.
    for (unsigned i = 6; i < 16; ++i)
      info.calleeSaved.set(xmm(i));
    info.returned.set(gpr(Reg::RAX));
    info.returned.set(xmm(0));
    for (Reg r : {Reg::RCX, Reg::RDX, Reg::R8, Reg::R9})
      info.arguments.set(gpr(r));
    for (unsigned i = 0; i < 4; ++i)
      info.arguments.set(xmm(i));
  }
  return info;
}

namespace {

struct PruneStatePass
    : PassWrapper<PruneStatePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PruneStatePass)

  PruneStatePass() = default;
  PruneStatePass(const PruneStatePass &other) : PassWrapper(other) {}
  explicit PruneStatePass(Convention c) {
    convention = c == Convention::SysV ? "sysv" : "win64";
  }

  StringRef getArgument() const override { return "x86-prune-state"; }
  StringRef getDescription() const override {
    return "Drop machine state that a calling convention makes dead";
  }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<mach::MachDialect>();
  }

  Option<std::string> convention{
      *this, "convention", llvm::cl::desc("sysv or win64"),
      llvm::cl::init("sysv")};

  void runOnOperation() override {
    func::FuncOp fn = getOperation();
    auto conv = parseConvention(convention);
    if (!conv || *conv == Convention::None) {
      fn.emitError("x86-prune-state needs convention=sysv or win64");
      return signalPassFailure();
    }
    if (fn.isExternal() || fn.getNumArguments() != kNumStateValues ||
        !isa<mach::MemType>(fn.getArgument(kMemIdx).getType()))
      return;
    ConventionInfo info = conventionInfo(*conv);
    llvm::BitVector liveAtReturn = info.calleeSaved;
    liveAtReturn |= info.returned;
    llvm::BitVector liveAtCall = info.calleeSaved;
    liveAtCall |= info.arguments;

    OpBuilder b(fn.getContext());
    auto undefize = [&](Operation *op, unsigned first,
                        const llvm::BitVector &live) {
      b.setInsertionPoint(op);
      for (unsigned i = 0; i < kNumStateValues; ++i) {
        if (live[i])
          continue;
        OpOperand &o = op->getOpOperand(first + i);
        if (o.get().getDefiningOp<mach::UndefOp>())
          continue;
        o.set(mach::UndefOp::create(b, op->getLoc(), o.get().getType()));
      }
    };

    fn.walk([&](Operation *op) {
      if (auto ret = dyn_cast<func::ReturnOp>(op)) {
        undefize(ret, 0, liveAtReturn);
      } else if (auto call = dyn_cast<mach::CallOp>(op)) {
        unsigned first = call.getArgs().getBeginOperandIndex();
        for (unsigned i = 0; i < kNumStateValues; ++i)
          if (info.calleeSaved[i] && i != gpr(Reg::RSP) && i != kMemIdx)
            call.getResult(i).replaceAllUsesWith(call.getArgs()[i]);
        undefize(call, first, liveAtCall);
      } else if (auto jmp = dyn_cast<mach::JumpIndirectOp>(op)) {
        Value t = jmp.getTarget();
        auto ld = t.getDefiningOp<mach::LoadOp>();
        bool tailCall = matchPattern(t, m_Constant()) ||
                        (ld && matchPattern(ld.getAddr(), m_Constant()));
        if (tailCall)
          undefize(jmp, jmp.getState().getBeginOperandIndex(), liveAtCall);
      }
    });
  }
};

} // namespace

std::unique_ptr<Pass> kraftwerk::x86::createPruneStatePass(Convention c) {
  return std::make_unique<PruneStatePass>(c);
}

void kraftwerk::x86::registerPruneStatePass() {
  PassRegistration<PruneStatePass>();
}
