#include "kraftwerk/Target/X86/MachineState.h"

#include "mlir/IR/BuiltinTypes.h"

using namespace mlir;

namespace kraftwerk::x86 {

const char *regName(Reg r) {
  static const char *names[] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp",
                                "rsi", "rdi", "r8",  "r9",  "r10", "r11",
                                "r12", "r13", "r14", "r15"};
  return names[unsigned(r)];
}

const char *flagName(unsigned i) {
  static const char *names[] = {"cf", "pf", "af", "zf", "sf", "of"};
  return names[i];
}

const char *segName(unsigned i) {
  static const char *names[] = {"fsbase", "gsbase"};
  return names[i];
}

SmallVector<Value> MachineState::flatten() const {
  SmallVector<Value> out;
  out.append(gpr.begin(), gpr.end());
  out.append(flags.begin(), flags.end());
  out.append(xmm.begin(), xmm.end());
  out.append(seg.begin(), seg.end());
  out.append(ymmh.begin(), ymmh.end());
  out.push_back(mem);
  return out;
}

MachineState MachineState::fromRange(ValueRange values) {
  assert(values.size() == kNumStateValues && "bad state arity");
  MachineState s;
  unsigned i = 0;
  for (auto &v : s.gpr)
    v = values[i++];
  for (auto &v : s.flags)
    v = values[i++];
  for (auto &v : s.xmm)
    v = values[i++];
  for (auto &v : s.seg)
    v = values[i++];
  for (auto &v : s.ymmh)
    v = values[i++];
  s.mem = values[i];
  return s;
}

SmallVector<Type> MachineState::types(MLIRContext *ctx) {
  SmallVector<Type> out;
  out.append(kNumGPRs, IntegerType::get(ctx, 64));
  out.append(kNumFlags, IntegerType::get(ctx, 1));
  out.append(kNumXMMs, IntegerType::get(ctx, 128));
  out.append(kNumSegs, IntegerType::get(ctx, 64));
  out.append(kNumYMMHs, IntegerType::get(ctx, 128));
  out.push_back(mach::MemType::get(ctx));
  return out;
}

} // namespace kraftwerk::x86
