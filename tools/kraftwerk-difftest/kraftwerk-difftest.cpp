//===- kraftwerk-difftest.cpp - Lifted code vs. Unicorn ------------------------===//
//
//   kraftwerk-difftest BINARY --func=NAME[:ARGKINDS] ... [--trials=N]
//   kraftwerk-difftest --forms [--filter=MNEMONIC] [--trials=N]
//
// --forms encodes every instruction form in the built-in table (random
// registers, immediates and memory operands) followed by `ret`, and tests
// each one the same way, including the flags the instruction defines.
//
// Lifts each function (with its state wrapper), lowers it to LLVM and JITs
// it, then runs it and the original bytes under Unicorn from the same random
// machine state and memory. Registers, XMM registers, the stack and a
// scratch buffer must match afterwards.
//
// ARGKINDS is a comma list for the SysV argument registers (rdi, rsi, rdx,
// rcx, r8, r9): `any` (random), `small` (0..63), `ptr` (pointer into a
// random-filled scratch buffer). Unlisted registers are random. A `nan32`
// or `nan64` entry makes XMM lanes that are NaN on both sides compare equal.
//
// Lifted code accesses memory at its real addresses, so the image segments,
// stack and scratch buffer are mapped at the same addresses in this process
// and in Unicorn.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Dialect/Mach/MachDialect.h"
#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/X86/Lifter.h"
#include "kraftwerk/Target/X86/Passes.h"
#include "kraftwerk/Target/X86/Resolve.h"
#ifdef KRAFTWERK_HAVE_SIMBA
#include "kraftwerk/MBA/MBA.h"
#endif
#include "kraftwerk/Target/X86/MachineState.h"

#include <Zydis/Zydis.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

#include <unicorn/unicorn.h>

#include <cmath>
#include <cstring>
#include <random>
#include <sys/mman.h>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::x86;

static cl::opt<std::string> inputFile(cl::Positional, cl::Optional,
                                      cl::desc("<binary>"));
static cl::list<std::string> funcs("func", cl::desc("NAME[:argkinds]"));
static cl::opt<bool> forms("forms", cl::desc("test the instruction forms"));
static cl::opt<std::string> filter("filter",
                                   cl::desc("only forms of this mnemonic"));
static cl::opt<unsigned> variants("variants", cl::init(3),
                                  cl::desc("encodings per form"));
static cl::opt<bool> verbose("v", cl::desc("print every form"));
static cl::opt<unsigned> trials("trials", cl::init(100));
static cl::opt<unsigned> seed("seed", cl::init(1));
static cl::opt<bool> mbaSimplify(
    "mba", cl::desc("run mba-simplify (SiMBA) before export"));
static cl::opt<bool> resolve(
    "resolve", cl::desc("resolve indirect jumps and constant branches"));
static cl::opt<bool> noVectorize(
    "no-vectorize", cl::desc("do not run mach-vectorize before export"));
static cl::opt<std::string> abi(
    "abi",
    cl::desc("apply a calling convention (sysv or win64) with stack "
             "promotion and state pruning; then only the registers the "
             "convention defines at return are compared, and not the stack "
             "below the final rsp"),
    cl::value_desc("convention"));
static cl::opt<std::string> promoteStack(
    "promote-stack",
    cl::desc("run x86-promote-stack with this convention (none, sysv, "
             "win64); the stack below the final rsp is then not compared"),
    cl::value_desc("convention"));

namespace {

constexpr uint64_t kPage = 0x1000;
constexpr uint64_t kStackSize = 1 << 20;
constexpr uint64_t kScratchSize = 1 << 16;
constexpr uint64_t kReturnAddr = 0xdead0000;

const int kUcGpr[kNumGPRs] = {
    UC_X86_REG_RAX, UC_X86_REG_RCX, UC_X86_REG_RDX, UC_X86_REG_RBX,
    UC_X86_REG_RSP, UC_X86_REG_RBP, UC_X86_REG_RSI, UC_X86_REG_RDI,
    UC_X86_REG_R8,  UC_X86_REG_R9,  UC_X86_REG_R10, UC_X86_REG_R11,
    UC_X86_REG_R12, UC_X86_REG_R13, UC_X86_REG_R14, UC_X86_REG_R15};
const unsigned kEflagsBit[kNumFlags] = {0, 2, 4, 6, 7, 11};
const Reg kArgRegs[] = {Reg::RDI, Reg::RSI, Reg::RDX,
                        Reg::RCX, Reg::R8,  Reg::R9};

struct alignas(16) State {
  uint64_t gpr[kNumGPRs];
  uint8_t flags[kNumFlags];
  uint8_t pad[16 - kNumFlags];
  uint8_t xmm[kNumXMMs][16];
  uint64_t seg[kNumSegs];
};
static_assert(sizeof(State) == StateLayout::size, "layout mismatch");
static_assert(offsetof(State, xmm) == StateLayout::xmm(0), "layout");
static_assert(offsetof(State, seg) == StateLayout::seg(0), "layout");
const int kUcSeg[kNumSegs] = {UC_X86_REG_FS_BASE, UC_X86_REG_GS_BASE};

std::string hex16(const uint8_t *p) {
  std::string s;
  for (int i = 15; i >= 0; --i)
    s += utohexstr(p[i] >> 4) + utohexstr(p[i] & 15);
  return s;
}

/// True if every `lw`-bit float lane in which `a` and `b` differ is a NaN
/// in both (NaN payloads are not modelled).
bool bothNaN(const uint8_t *a, const uint8_t *b, unsigned lw) {
  auto isNaN = [&](const uint8_t *p) {
    if (lw == 32) {
      uint32_t v;
      std::memcpy(&v, p, 4);
      return (v & 0x7f800000u) == 0x7f800000u && (v & 0x007fffffu);
    }
    uint64_t v;
    std::memcpy(&v, p, 8);
    return (v & 0x7ff0000000000000ull) == 0x7ff0000000000000ull &&
           (v & 0x000fffffffffffffull);
  };
  for (unsigned off = 0; off < 16; off += lw / 8)
    if (std::memcmp(a + off, b + off, lw / 8) &&
        !(isNaN(a + off) && isNaN(b + off)))
      return false;
  return true;
}

struct Region {
  uint64_t addr, size;
  std::vector<uint8_t> initial;
};

extern "C" void kraftwerkJumpIndirect(uint64_t target) {
  errs() << "lifted code reached an unresolved jump to 0x"
         << utohexstr(target) << "\n";
  std::abort();
}

extern "C" void kraftwerkCallOut() {
  errs() << "lifted code called out of the function\n";
  std::abort();
}

class Harness {
public:
  Harness(const BinaryImage &img) : image(img), rng(seed) {}

  bool setup() {
    if (uc_open(UC_ARCH_X86, UC_MODE_64, &uc) != UC_ERR_OK)
      return fail("unicorn init failed");
    // A CPU with BMI1/LZCNT/POPCNT, so tzcnt/lzcnt are not bsf/bsr.
    if (uc_ctl_set_cpu_model(uc, UC_CPU_X86_HASWELL) != UC_ERR_OK)
      return fail("cannot select the unicorn CPU model");
    for (const auto &seg : image.segments()) {
      uint64_t lo = seg.addr & ~(kPage - 1);
      uint64_t hi = (seg.addr + seg.bytes.size() + kPage - 1) & ~(kPage - 1);
      // Segments may share pages: extend existing regions.
      if (!regions.empty() && lo < regions.back().addr + regions.back().size)
        lo = regions.back().addr + regions.back().size;
      if (lo < hi) {
        if (!mapBoth(lo, hi - lo))
          return false;
        regions.push_back({lo, hi - lo, std::vector<uint8_t>(hi - lo)});
      }
    }
    // Fill segment contents into the initial images.
    for (const auto &seg : image.segments())
      for (auto &r : regions)
        for (uint64_t i = 0; i < seg.bytes.size(); ++i) {
          uint64_t a = seg.addr + i;
          if (a >= r.addr && a < r.addr + r.size)
            r.initial[a - r.addr] = seg.bytes[i];
        }
    stack = allocBoth(kStackSize);
    scratch = allocBoth(kScratchSize);
    return stack && scratch;
  }

  /// Runs one trial; returns false and prints the first difference.
  /// Adjusts a trial's input: the state, given a pointer into the scratch
  /// buffer and the buffer's initial contents (at address `scratchBase()`).
  using Customize =
      function_ref<void(State &, uint64_t ptr, MutableArrayRef<uint8_t>)>;
  uint64_t scratchBase() const { return scratch; }

  /// Replaces the bytes at the start of the first region (forms mode).
  void setCode(ArrayRef<uint8_t> code) {
    std::fill(regions[0].initial.begin(), regions[0].initial.end(), 0);
    std::copy(code.begin(), code.end(), regions[0].initial.begin());
  }

  /// Result of one trial: Ok, Mismatch (see error()), or Skipped when the
  /// hardware run faulted (e.g. #DE).
  enum Outcome { Ok, Mismatch, Skipped };

  Outcome trial(uint64_t entry, void (*lifted)(void *),
                ArrayRef<std::string> argKinds, unsigned n,
                Customize customize = nullptr, uint32_t flagMask = 0,
                unsigned fpLane = 0, uint64_t gprMask = ~0ull) {
    State in{};
    for (auto &g : in.gpr)
      g = rng();
    for (auto &f : in.flags)
      f = rng() & 1;
    for (auto &x : in.xmm)
      for (auto &byte : x)
        byte = rng();
    for (size_t i = 0; i < argKinds.size() && i < 6; ++i) {
      static const Reg kWinArgRegs[] = {Reg::RCX, Reg::RDX, Reg::R8, Reg::R9};
      if (abi == "win64" && i >= 4)
        break;
      uint64_t &r = in.gpr[unsigned(abi == "win64" ? kWinArgRegs[i]
                                                   : kArgRegs[i])];
      if (argKinds[i] == "small")
        r = rng() % 64;
      else if (argKinds[i] == "ptr")
        r = scratch + kScratchSize / 2 + 8 * (rng() % 64);
    }
    // Segment bases point into the scratch buffer (fs:[disp8] etc.).
    for (unsigned i = 0; i < kNumSegs; ++i)
      in.seg[i] = scratch + kScratchSize / 4 + 0x1000 * i;
    uint64_t sp = (stack + kStackSize / 2) & ~uint64_t(15);
    sp -= 8; // as after the call instruction
    in.gpr[unsigned(Reg::RSP)] = sp;
    std::vector<uint8_t> scratchInit(kScratchSize);
    for (auto &byte : scratchInit)
      byte = rng();
    if (customize)
      customize(in, scratch + kScratchSize / 2, scratchInit);

    // Hardware run.
    resetMemory(scratchInit);
    uint64_t ret = kReturnAddr;
    std::memcpy(reinterpret_cast<void *>(sp), &ret, 8);
    uc_mem_write(uc, sp, &ret, 8);
    for (unsigned i = 0; i < kNumGPRs; ++i)
      uc_reg_write(uc, kUcGpr[i], &in.gpr[i]);
    uint64_t eflags = 0x202;
    for (unsigned i = 0; i < kNumFlags; ++i)
      eflags |= uint64_t(in.flags[i]) << kEflagsBit[i];
    uc_reg_write(uc, UC_X86_REG_EFLAGS, &eflags);
    // The lifter assumes the process default MXCSR.
    uint32_t mxcsr = 0x1F80;
    uc_reg_write(uc, UC_X86_REG_MXCSR, &mxcsr);
    for (unsigned i = 0; i < kNumXMMs; ++i)
      uc_reg_write(uc, UC_X86_REG_XMM0 + i, in.xmm[i]);
    for (unsigned i = 0; i < kNumSegs; ++i)
      uc_reg_write(uc, kUcSeg[i], &in.seg[i]);
    uc_err e = uc_emu_start(uc, entry, kReturnAddr, 0, 50'000'000);
    if (e == UC_ERR_EXCEPTION)
      return Skipped;
    if (e != UC_ERR_OK)
      return mismatch("unicorn: " + std::string(uc_strerror(e)));
    uint64_t pcAfter;
    uc_reg_read(uc, UC_X86_REG_RIP, &pcAfter);
    // A fault on the instruction itself (#DE from div) leaves rip there.
    if (pcAfter == entry)
      return Skipped;
    if (pcAfter != kReturnAddr)
      return mismatch("unicorn stopped at 0x" + utohexstr(pcAfter) +
                      " (instruction budget?)");
    State hw{};
    for (unsigned i = 0; i < kNumGPRs; ++i)
      uc_reg_read(uc, kUcGpr[i], &hw.gpr[i]);
    uc_reg_read(uc, UC_X86_REG_EFLAGS, &eflags);
    for (unsigned i = 0; i < kNumFlags; ++i)
      hw.flags[i] = (eflags >> kEflagsBit[i]) & 1;
    for (unsigned i = 0; i < kNumXMMs; ++i)
      uc_reg_read(uc, UC_X86_REG_XMM0 + i, hw.xmm[i]);
    for (unsigned i = 0; i < kNumSegs; ++i)
      uc_reg_read(uc, kUcSeg[i], &hw.seg[i]);
    std::vector<uint8_t> hwStack(kStackSize), hwScratch(kScratchSize);
    uc_mem_read(uc, stack, hwStack.data(), kStackSize);
    uc_mem_read(uc, scratch, hwScratch.data(), kScratchSize);

    // Lifted run (host memory was reset above, same contents).
    State out = in;
    lifted(&out);

    // With --abi, only the registers the convention defines at return.
    // The table is written out here, independently of the lifter's
    // ConventionInfo, so a mistake there shows up as a mismatch.
    llvm::BitVector live(kNumStateValues, true);
    if (!abi.empty()) {
      live.reset();
      bool win = abi == "win64";
      std::vector<Reg> regs = {Reg::RAX, Reg::RBX, Reg::RBP, Reg::RSP,
                               Reg::R12, Reg::R13, Reg::R14, Reg::R15};
      if (win) {
        regs.push_back(Reg::RSI);
        regs.push_back(Reg::RDI);
      } else {
        regs.push_back(Reg::RDX);
      }
      for (Reg r : regs)
        live.set(unsigned(r));
      unsigned x0 = kNumGPRs + kNumFlags;
      live.set(x0); // xmm0
      if (win)
        for (unsigned i = 6; i < 16; ++i)
          live.set(x0 + i);
      else
        live.set(x0 + 1);
    }
    for (unsigned i = 0; i < kNumGPRs; ++i)
      if (live[i] && ((out.gpr[i] ^ hw.gpr[i]) & gprMask))
        return mismatch(formatv("trial {0}: {1} lifted={2:x} hw={3:x} "
                                "(input {4:x})",
                                n, regName(Reg(i)), out.gpr[i], hw.gpr[i],
                                in.gpr[i])
                            .str());
    for (unsigned i = 0; i < kNumFlags; ++i)
      if (live[kNumGPRs + i] && ((flagMask >> kEflagsBit[i]) & 1))
        if ((out.flags[i] & 1) != hw.flags[i])
          return mismatch(formatv("trial {0}: {1} lifted={2} hw={3}", n,
                                  flagName(i), out.flags[i] & 1, hw.flags[i])
                              .str());
    for (unsigned i = 0; i < kNumXMMs; ++i)
      if (live[kNumGPRs + kNumFlags + i] &&
          std::memcmp(out.xmm[i], hw.xmm[i], 16) &&
          !(fpLane && bothNaN(out.xmm[i], hw.xmm[i], fpLane)))
        return mismatch(formatv("trial {0}: xmm{1} lifted={2} hw={3}", n, i,
                                hex16(out.xmm[i]), hex16(hw.xmm[i]))
                            .str());
    for (unsigned i = 0; i < kNumSegs; ++i)
      if (out.seg[i] != hw.seg[i])
        return mismatch(formatv("trial {0}: {1} lifted={2:x} hw={3:x}", n,
                                segName(i), out.seg[i], hw.seg[i])
                            .str());
    // With stack promotion, memory below the final rsp is dead.
    size_t liveFrom = 0;
    if ((!promoteStack.empty() || !abi.empty()) && hw.gpr[4] > stack &&
        hw.gpr[4] <= stack + kStackSize)
      liveFrom = hw.gpr[4] - stack;
    if (auto d = firstDiff(stack, hwStack, liveFrom))
      return mismatch(
          formatv("trial {0}: stack differs at {1:x}", n, *d).str());
    if (auto d = firstDiff(scratch, hwScratch))
      return mismatch(
          formatv("trial {0}: memory differs at {1:x}", n, *d).str());
    return Ok;
  }

  const std::string &error() const { return err; }

private:
  bool fail(const std::string &m) {
    err = m;
    return false;
  }
  Outcome mismatch(const std::string &m) {
    err = m;
    return Mismatch;
  }

  bool mapBoth(uint64_t addr, uint64_t size) {
    void *p = mmap(reinterpret_cast<void *>(addr), size,
                   PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED || p != reinterpret_cast<void *>(addr))
      return fail("cannot map 0x" + utohexstr(addr) + " in this process");
    if (uc_mem_map(uc, addr, size, UC_PROT_ALL) != UC_ERR_OK)
      return fail("cannot map 0x" + utohexstr(addr) + " in unicorn");
    return true;
  }

  uint64_t allocBoth(uint64_t size) {
    void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      fail("mmap failed");
      return 0;
    }
    uint64_t a = reinterpret_cast<uint64_t>(p);
    if (uc_mem_map(uc, a, size, UC_PROT_ALL) != UC_ERR_OK) {
      fail("cannot map scratch in unicorn");
      return 0;
    }
    return a;
  }

  void resetMemory(const std::vector<uint8_t> &scratchInit) {
    for (const Region &r : regions) {
      std::memcpy(reinterpret_cast<void *>(r.addr), r.initial.data(), r.size);
      uc_mem_write(uc, r.addr, r.initial.data(), r.size);
      // Unicorn caches translated code; drop it when code bytes change.
      uc_ctl_remove_cache(uc, r.addr, r.addr + r.size);
    }
    std::vector<uint8_t> zeros(kStackSize, 0);
    std::memcpy(reinterpret_cast<void *>(stack), zeros.data(), kStackSize);
    uc_mem_write(uc, stack, zeros.data(), kStackSize);
    std::memcpy(reinterpret_cast<void *>(scratch), scratchInit.data(),
                kScratchSize);
    uc_mem_write(uc, scratch, scratchInit.data(), kScratchSize);
  }

  std::optional<uint64_t> firstDiff(uint64_t host,
                                    const std::vector<uint8_t> &hw,
                                    size_t from = 0) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(host);
    for (size_t i = from; i < hw.size(); ++i)
      if (p[i] != hw[i])
        return host + i;
    return std::nullopt;
  }

  const BinaryImage &image;
  std::mt19937_64 rng;
  uc_engine *uc = nullptr;
  std::vector<Region> regions;
  uint64_t stack = 0, scratch = 0;
  std::string err;
};

} // namespace

/// A lifted, JIT-compiled function.
struct Jitted {
  std::unique_ptr<mlir::ExecutionEngine> engine;
  void (*fn)(void *) = nullptr;
};

Expected<Jitted> liftAndJit(mlir::MLIRContext &ctx, const BinaryImage &image,
                            uint64_t addr, StringRef name) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx));
  LiftOptions opts;
  opts.emitStateWrapper = true;
  ResolveOptions ro;
  if (auto c = parseConvention(!abi.empty() ? abi.getValue()
                                            : promoteStack.getValue()))
    ro.stack.convention = *c;
  if (failed(resolve ? liftFunctionResolved(*module, image, addr, name, opts,
                                            ro)
                     : liftFunction(*module, image, addr, name, opts)))
    return createStringError("lift failed");
  mlir::PassManager pm(&ctx);
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  // Always checked: loads from read-only segments become constants, and
  // lane-wise SSE code becomes vector ops.
  pm.addNestedPass<mlir::func::FuncOp>(
      kraftwerk::x86::createFoldImageLoadsPass(image));
  if (mbaSimplify) {
#ifdef KRAFTWERK_HAVE_SIMBA
    pm.addNestedPass<mlir::func::FuncOp>(kraftwerk::mba::createSimplifyMBAPass());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
#else
    return createStringError("--mba needs a build with -DKRAFTWERK_SIMBA_DIR");
#endif
  }
  if (!noVectorize) {
    pm.addPass(kraftwerk::createMachVectorize());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
  }
  if (!abi.empty()) {
    auto conv = kraftwerk::x86::parseConvention(abi);
    if (!conv || *conv == kraftwerk::x86::Convention::None)
      return createStringError("--abi needs sysv or win64");
    kraftwerk::x86::addAbiPipeline(pm, {*conv});
  } else if (!promoteStack.empty()) {
    auto conv = kraftwerk::x86::parseConvention(promoteStack);
    if (!conv)
      return createStringError("unknown convention " + promoteStack);
    kraftwerk::x86::addPromoteStackPipeline(pm, {*conv});
  }
  pm.addPass(kraftwerk::createConvertMachToLLVM());
  if (failed(pm.run(*module)))
    return createStringError("lowering failed");
  auto engine = mlir::ExecutionEngine::create(*module);
  if (!engine)
    return engine.takeError();
  // Calls out of the lifted function (e.g. to a noreturn error handler on
  // a path the trial does not take) resolve to a stub that aborts.
  std::vector<std::string> callStubs;
  module->walk([&](mlir::LLVM::LLVMFuncOp f) {
    if (f.isExternal() && f.getName().starts_with("__kraftwerk_call"))
      callStubs.push_back(f.getName().str());
  });
  (*engine)->registerSymbols([&](orc::MangleAndInterner interner) {
    orc::SymbolMap map;
    map[interner("__kraftwerk_jump_indirect")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkJumpIndirect),
        JITSymbolFlags::Exported};
    for (const std::string &name : callStubs)
      map[interner(name)] = {orc::ExecutorAddr::fromPtr(&kraftwerkCallOut),
                             JITSymbolFlags::Exported};
    return map;
  });
  auto fnAddr = (*engine)->lookup((name + ".state").str());
  if (!fnAddr)
    return fnAddr.takeError();
  Jitted j;
  j.fn = reinterpret_cast<void (*)(void *)>(*fnAddr);
  j.engine = std::move(*engine);
  return j;
}

//===----------------------------------------------------------------------===//
// Instruction forms
//===----------------------------------------------------------------------===//

/// Operand letters: r GPR, m memory [base+disp8], i immediate, c CL,
/// 1 the immediate 1, a/d fixed rAX/rDX.
struct Form {
  ZydisMnemonic mnemonic;
  const char *operands;
  unsigned width;     // operand width; 0 = no sized operands
  unsigned srcWidth;  // width of the second operand when it differs
  enum Init {
    None,
    SmallDividend, // rDX = 0 so most divisions do not fault
    FramePointer,  // rbp = rsp - 8 (leave)
    SparseSrc,     // source often 0 or a single bit (bit scans)
    EqualAcc,      // rAX often equals the destination (cmpxchg)
    SmallCount,    // xmm/memory shift count often below 80
    Float32,       // xmm and memory operands hold float lanes
    Float64,       // ... double lanes
    String,        // rsi/rdi point into scratch, small rcx, equal runs
  } init = None;
  /// Bytes appended before the `ret` (to undo stack effects).
  std::vector<uint8_t> suffix = {};
  /// Compare only the low 32 bits of GPRs: Unicorn (an older QEMU)
  /// zero-extends 32-bit registers that hardware leaves untouched.
  bool low32 = false;
  /// Instruction bytes to use instead of encoding (string instructions).
  std::vector<uint8_t> raw = {};
};

using I = Form::Init;

std::vector<Form> buildForms() {
  std::vector<Form> f;
  const unsigned W[] = {8, 16, 32, 64};
  const unsigned W3[] = {16, 32, 64};
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_ADD, ZYDIS_MNEMONIC_SUB, ZYDIS_MNEMONIC_ADC,
        ZYDIS_MNEMONIC_SBB, ZYDIS_MNEMONIC_AND, ZYDIS_MNEMONIC_OR,
        ZYDIS_MNEMONIC_XOR, ZYDIS_MNEMONIC_CMP})
    for (unsigned w : W)
      for (const char *ops : {"r,r", "r,i", "r,m", "m,r", "m,i"})
        f.push_back({m, ops, w, 0});
  for (unsigned w : W)
    for (const char *ops : {"r,r", "r,i", "m,r", "m,i"})
      f.push_back({ZYDIS_MNEMONIC_TEST, ops, w, 0});
  for (unsigned w : W)
    for (const char *ops : {"r,r", "r,i", "r,m", "m,r", "m,i"})
      f.push_back({ZYDIS_MNEMONIC_MOV, ops, w, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_INC, ZYDIS_MNEMONIC_DEC,
                          ZYDIS_MNEMONIC_NEG, ZYDIS_MNEMONIC_NOT})
    for (unsigned w : W)
      for (const char *ops : {"r", "m"})
        f.push_back({m, ops, w, 0});
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_SHL, ZYDIS_MNEMONIC_SHR, ZYDIS_MNEMONIC_SAR,
        ZYDIS_MNEMONIC_ROL, ZYDIS_MNEMONIC_ROR, ZYDIS_MNEMONIC_RCL,
        ZYDIS_MNEMONIC_RCR})
    for (unsigned w : W)
      for (const char *ops : {"r,i", "r,c", "r,1", "m,c"})
        f.push_back({m, ops, w, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_MUL, ZYDIS_MNEMONIC_IMUL})
    for (unsigned w : W)
      for (const char *ops : {"r", "m"})
        f.push_back({m, ops, w, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_DIV, ZYDIS_MNEMONIC_IDIV})
    for (unsigned w : W)
      f.push_back({m, "r", w, 0, Form::SmallDividend});
  for (unsigned w : W3) {
    f.push_back({ZYDIS_MNEMONIC_IMUL, "r,r", w, 0});
    f.push_back({ZYDIS_MNEMONIC_IMUL, "r,m", w, 0});
    f.push_back({ZYDIS_MNEMONIC_IMUL, "r,r,i", w, 0});
    f.push_back({ZYDIS_MNEMONIC_LEA, "r,m", w, 0});
    f.push_back({ZYDIS_MNEMONIC_BSWAP, "r", w == 16 ? 32 : w, 0});
    for (ZydisMnemonic m : {ZYDIS_MNEMONIC_BT, ZYDIS_MNEMONIC_BTS,
                            ZYDIS_MNEMONIC_BTR, ZYDIS_MNEMONIC_BTC}) {
      f.push_back({m, "r,r", w, 0});
      f.push_back({m, "r,i", w, 0});
      f.push_back({m, "m,i", w, 0});
    }
    for (unsigned cc = ZYDIS_MNEMONIC_CMOVB; cc <= ZYDIS_MNEMONIC_CMOVZ; ++cc)
      if (StringRef(ZydisMnemonicGetString(ZydisMnemonic(cc)))
              .starts_with("cmov"))
        for (const char *ops : {"r,r", "r,m"})
          f.push_back({ZydisMnemonic(cc), ops, w, 0});
  }
  for (unsigned w : {16u, 32u, 64u})
    for (unsigned sw : {8u, 16u})
      if (sw < w) {
        f.push_back({ZYDIS_MNEMONIC_MOVZX, "r,r", w, sw});
        f.push_back({ZYDIS_MNEMONIC_MOVSX, "r,r", w, sw});
        f.push_back({ZYDIS_MNEMONIC_MOVZX, "r,m", w, sw});
        f.push_back({ZYDIS_MNEMONIC_MOVSX, "r,m", w, sw});
      }
  f.push_back({ZYDIS_MNEMONIC_MOVSXD, "r,r", 64, 32});
  f.push_back({ZYDIS_MNEMONIC_MOVSXD, "r,m", 64, 32});
  for (unsigned cc = ZYDIS_MNEMONIC_SETB; cc <= ZYDIS_MNEMONIC_SETZ; ++cc)
    if (StringRef(ZydisMnemonicGetString(ZydisMnemonic(cc)))
            .starts_with("set") &&
        cc != ZYDIS_MNEMONIC_SETSSBSY)
      for (const char *ops : {"r", "m"})
        f.push_back({ZydisMnemonic(cc), ops, 8, 0});
  for (unsigned w : W)
    f.push_back({ZYDIS_MNEMONIC_XCHG, "r,r", w, 0});
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_PADDB, ZYDIS_MNEMONIC_PADDW, ZYDIS_MNEMONIC_PADDD,
        ZYDIS_MNEMONIC_PADDQ, ZYDIS_MNEMONIC_PSUBB, ZYDIS_MNEMONIC_PSUBW,
        ZYDIS_MNEMONIC_PSUBD, ZYDIS_MNEMONIC_PSUBQ, ZYDIS_MNEMONIC_PCMPEQB,
        ZYDIS_MNEMONIC_PCMPEQW, ZYDIS_MNEMONIC_PCMPEQD,
        ZYDIS_MNEMONIC_PCMPEQQ, ZYDIS_MNEMONIC_PXOR, ZYDIS_MNEMONIC_POR,
        ZYDIS_MNEMONIC_PAND, ZYDIS_MNEMONIC_PANDN, ZYDIS_MNEMONIC_XORPS})
    for (const char *ops : {"x,x", "x,m"})
      f.push_back({m, ops, 128, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_MOVDQA, ZYDIS_MNEMONIC_MOVDQU,
                          ZYDIS_MNEMONIC_MOVUPS})
    for (const char *ops : {"x,x", "x,m", "m,x"})
      f.push_back({m, ops, 128, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_MOVNTPS, ZYDIS_MNEMONIC_MOVNTPD,
                          ZYDIS_MNEMONIC_MOVNTDQ})
    f.push_back({m, "m,x", 128, 0});
  for (unsigned w : {32u, 64u})
    f.push_back({ZYDIS_MNEMONIC_MOVNTI, "m,r", w, 0});
  f.push_back({ZYDIS_MNEMONIC_STMXCSR, "m", 32, 0});
  for (const char *ops : {"x,x,i", "x,m,i"})
    f.push_back({ZYDIS_MNEMONIC_PSHUFD, ops, 128, 0});
  f.push_back({ZYDIS_MNEMONIC_MOVD, "x,r", 32, 32});
  f.push_back({ZYDIS_MNEMONIC_MOVD, "r,x", 32, 32});
  f.push_back({ZYDIS_MNEMONIC_MOVQ, "x,r", 64, 64});
  f.push_back({ZYDIS_MNEMONIC_MOVQ, "r,x", 64, 64});
  f.push_back({ZYDIS_MNEMONIC_MOVQ, "x,x", 64, 64});
  // lea rsp, [rsp +/- 8] restores the return address slot without flags.
  const std::vector<uint8_t> rspUp = {0x48, 0x8D, 0x64, 0x24, 0x08};
  const std::vector<uint8_t> rspDown = {0x48, 0x8D, 0x64, 0x24, 0xF8};
  for (const char *ops : {"r", "m", "i"})
    f.push_back({ZYDIS_MNEMONIC_PUSH, ops, 64, 0, Form::None, rspUp});
  for (const char *ops : {"r", "m"})
    f.push_back({ZYDIS_MNEMONIC_POP, ops, 64, 0, Form::None, rspDown});
  // pushfq; and push imm32; popfq with chosen flag images (a random popped
  // value could set TF or DF).
  f.push_back({ZYDIS_MNEMONIC_PUSHFQ, "", 64, 0, Form::None, {}, false,
               {0x9C, 0x48, 0x8D, 0x64, 0x24, 0x08}});
  for (uint32_t img : {0x0u, 0x8D5u, 0x841u, 0x094u, 0x202u})
    f.push_back({ZYDIS_MNEMONIC_POPFQ, "", 64, 0, Form::None, {}, false,
                 {0x68, uint8_t(img), uint8_t(img >> 8), uint8_t(img >> 16),
                  uint8_t(img >> 24), 0x9D}});
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_CBW, ZYDIS_MNEMONIC_CWDE, ZYDIS_MNEMONIC_CDQE,
        ZYDIS_MNEMONIC_CWD, ZYDIS_MNEMONIC_CDQ, ZYDIS_MNEMONIC_CQO,
        ZYDIS_MNEMONIC_CLC, ZYDIS_MNEMONIC_STC, ZYDIS_MNEMONIC_CMC})
    f.push_back({m, "", 0, 0});
  f.push_back({ZYDIS_MNEMONIC_LEAVE, "", 0, 0, Form::FramePointer});

  // Bit scans and counts.
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_BSF, ZYDIS_MNEMONIC_BSR,
                          ZYDIS_MNEMONIC_TZCNT, ZYDIS_MNEMONIC_LZCNT,
                          ZYDIS_MNEMONIC_POPCNT})
    for (unsigned w : W3)
      for (const char *ops : {"r,r", "r,m"})
        f.push_back({m, ops, w, 0, I::SparseSrc, {},
                     w == 32 && (m == ZYDIS_MNEMONIC_BSF ||
                                 m == ZYDIS_MNEMONIC_BSR)});
  // Double shifts (16-bit counts above 16 are undefined: imm only).
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_SHLD, ZYDIS_MNEMONIC_SHRD})
    for (unsigned w : W3)
      for (const char *ops : {"r,r,i", "m,r,i", "r,r,c", "m,r,c"})
        if (w != 16 || StringRef(ops).back() == 'i')
          f.push_back({m, ops, w, 0});
  // Atomics.
  for (unsigned w : W)
    for (const char *ops : {"r,r", "m,r"}) {
      f.push_back({ZYDIS_MNEMONIC_XADD, ops, w, 0});
      f.push_back({ZYDIS_MNEMONIC_CMPXCHG, ops, w, 0, I::EqualAcc, {},
                   w == 32});
    }

  // SSE integer, xmm/m128 sources.
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_PCMPGTB, ZYDIS_MNEMONIC_PCMPGTW, ZYDIS_MNEMONIC_PCMPGTD,
        ZYDIS_MNEMONIC_PCMPGTQ, ZYDIS_MNEMONIC_PADDUSB, ZYDIS_MNEMONIC_PADDUSW,
        ZYDIS_MNEMONIC_PSUBUSB, ZYDIS_MNEMONIC_PSUBUSW, ZYDIS_MNEMONIC_PADDSB,
        ZYDIS_MNEMONIC_PADDSW, ZYDIS_MNEMONIC_PSUBSB, ZYDIS_MNEMONIC_PSUBSW,
        ZYDIS_MNEMONIC_PAVGB, ZYDIS_MNEMONIC_PAVGW, ZYDIS_MNEMONIC_PMAXUB,
        ZYDIS_MNEMONIC_PMINUB, ZYDIS_MNEMONIC_PMAXSW, ZYDIS_MNEMONIC_PMINSW,
        ZYDIS_MNEMONIC_PMAXUW, ZYDIS_MNEMONIC_PMINUW, ZYDIS_MNEMONIC_PMAXUD,
        ZYDIS_MNEMONIC_PMINUD, ZYDIS_MNEMONIC_PMAXSB, ZYDIS_MNEMONIC_PMINSB,
        ZYDIS_MNEMONIC_PMAXSD, ZYDIS_MNEMONIC_PMINSD, ZYDIS_MNEMONIC_PMULLW,
        ZYDIS_MNEMONIC_PMULLD, ZYDIS_MNEMONIC_PMULHW, ZYDIS_MNEMONIC_PMULHUW,
        ZYDIS_MNEMONIC_PMULUDQ, ZYDIS_MNEMONIC_PMADDWD, ZYDIS_MNEMONIC_PSADBW,
        ZYDIS_MNEMONIC_PUNPCKLBW, ZYDIS_MNEMONIC_PUNPCKLWD,
        ZYDIS_MNEMONIC_PUNPCKLDQ, ZYDIS_MNEMONIC_PUNPCKLQDQ,
        ZYDIS_MNEMONIC_PUNPCKHBW, ZYDIS_MNEMONIC_PUNPCKHWD,
        ZYDIS_MNEMONIC_PUNPCKHDQ, ZYDIS_MNEMONIC_PUNPCKHQDQ,
        ZYDIS_MNEMONIC_UNPCKLPS, ZYDIS_MNEMONIC_UNPCKHPS,
        ZYDIS_MNEMONIC_UNPCKLPD, ZYDIS_MNEMONIC_UNPCKHPD,
        ZYDIS_MNEMONIC_PACKSSWB, ZYDIS_MNEMONIC_PACKSSDW,
        ZYDIS_MNEMONIC_PACKUSWB, ZYDIS_MNEMONIC_PACKUSDW})
    for (const char *ops : {"x,x", "x,m"})
      f.push_back({m, ops, 128, 0});
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_PSLLW, ZYDIS_MNEMONIC_PSLLD, ZYDIS_MNEMONIC_PSLLQ,
        ZYDIS_MNEMONIC_PSRLW, ZYDIS_MNEMONIC_PSRLD, ZYDIS_MNEMONIC_PSRLQ,
        ZYDIS_MNEMONIC_PSRAW, ZYDIS_MNEMONIC_PSRAD})
    for (const char *ops : {"x,x", "x,m", "x,i"})
      f.push_back({m, ops, 128, 0, I::SmallCount});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_PSLLDQ, ZYDIS_MNEMONIC_PSRLDQ})
    f.push_back({m, "x,i", 128, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_PSHUFLW, ZYDIS_MNEMONIC_PSHUFHW,
                          ZYDIS_MNEMONIC_SHUFPS, ZYDIS_MNEMONIC_SHUFPD})
    for (const char *ops : {"x,x,i", "x,m,i"})
      f.push_back({m, ops, 128, 0});
  f.push_back({ZYDIS_MNEMONIC_PEXTRW, "r,x,i", 32, 0});
  f.push_back({ZYDIS_MNEMONIC_PINSRW, "x,r,i", 128, 32});
  f.push_back({ZYDIS_MNEMONIC_PINSRW, "x,m,i", 128, 16});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_PMOVMSKB, ZYDIS_MNEMONIC_MOVMSKPS,
                          ZYDIS_MNEMONIC_MOVMSKPD})
    f.push_back({m, "r,x", 32, 0});
  // Partial-register moves.
  for (auto [m, w] : {std::pair{ZYDIS_MNEMONIC_MOVSS, 32u},
                      std::pair{ZYDIS_MNEMONIC_MOVSD, 64u}}) {
    f.push_back({m, "x,x", 128, 0});
    f.push_back({m, "x,m", 128, w});
    f.push_back({m, "m,x", w, 128});
  }
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_MOVLPS, ZYDIS_MNEMONIC_MOVHPS,
                          ZYDIS_MNEMONIC_MOVLPD, ZYDIS_MNEMONIC_MOVHPD}) {
    f.push_back({m, "x,m", 128, 64});
    f.push_back({m, "m,x", 64, 128});
  }
  f.push_back({ZYDIS_MNEMONIC_MOVLHPS, "x,x", 128, 0});
  f.push_back({ZYDIS_MNEMONIC_MOVHLPS, "x,x", 128, 0});

  // Floating point.
  for (auto [sfx, fw] : {std::pair{"s", 32u}, std::pair{"d", 64u}}) {
    I init = fw == 32 ? I::Float32 : I::Float64;
    auto mnem = [](const std::string &name) {
      for (unsigned m = 0; m <= ZYDIS_MNEMONIC_MAX_VALUE; ++m)
        if (name == ZydisMnemonicGetString(ZydisMnemonic(m)))
          return ZydisMnemonic(m);
      llvm_unreachable("unknown mnemonic");
    };
    for (const char *op : {"add", "sub", "mul", "div", "min", "max", "sqrt"}) {
      ZydisMnemonic sc = mnem(std::string(op) + "s" + sfx);
      ZydisMnemonic pk = mnem(std::string(op) + "p" + sfx);
      f.push_back({sc, "x,x", 128, 0, init});
      f.push_back({sc, "x,m", 128, fw, init});
      f.push_back({pk, "x,x", 128, 0, init});
      f.push_back({pk, "x,m", 128, 128, init});
    }
    for (ZydisMnemonic m : {mnem(std::string("ucomis") + sfx),
                            mnem(std::string("comis") + sfx)}) {
      f.push_back({m, "x,x", 128, 0, init});
      f.push_back({m, "x,m", 128, fw, init});
    }
    for (unsigned w : {32u, 64u}) {
      ZydisMnemonic toF = mnem(std::string("cvtsi2s") + sfx);
      f.push_back({toF, "x,r", 128, w});
      f.push_back({toF, "x,m", 128, w});
      for (const char *cv : {"cvtts", "cvts"}) {
        ZydisMnemonic toI = mnem(std::string(cv) + sfx + "2si");
        f.push_back({toI, "r,x", w, 0, init});
        f.push_back({toI, "r,m", w, fw, init});
      }
    }
  }
  for (auto [m, fw] : {std::pair{ZYDIS_MNEMONIC_CMPSS, 32u},
                       std::pair{ZYDIS_MNEMONIC_CMPSD, 64u},
                       std::pair{ZYDIS_MNEMONIC_CMPPS, 32u},
                       std::pair{ZYDIS_MNEMONIC_CMPPD, 64u}}) {
    bool packed = m == ZYDIS_MNEMONIC_CMPPS || m == ZYDIS_MNEMONIC_CMPPD;
    I init = fw == 32 ? I::Float32 : I::Float64;
    f.push_back({m, "x,x,i", 128, 0, init});
    f.push_back({m, "x,m,i", 128, packed ? 128 : fw, init});
  }
  // SSSE3 / SSE4.1.
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_PSHUFB, ZYDIS_MNEMONIC_PABSB, ZYDIS_MNEMONIC_PABSW,
        ZYDIS_MNEMONIC_PABSD, ZYDIS_MNEMONIC_PTEST})
    for (const char *ops : {"x,x", "x,m"})
      f.push_back({m, ops, 128, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_PALIGNR, ZYDIS_MNEMONIC_PBLENDW,
                          ZYDIS_MNEMONIC_BLENDPS, ZYDIS_MNEMONIC_BLENDPD})
    for (const char *ops : {"x,x,i", "x,m,i"})
      f.push_back({m, ops, 128, 0});
  for (auto [ins, ext, lw] : {std::tuple{ZYDIS_MNEMONIC_PINSRB,
                                         ZYDIS_MNEMONIC_PEXTRB, 8u},
                              std::tuple{ZYDIS_MNEMONIC_PINSRD,
                                         ZYDIS_MNEMONIC_PEXTRD, 32u},
                              std::tuple{ZYDIS_MNEMONIC_PINSRQ,
                                         ZYDIS_MNEMONIC_PEXTRQ, 64u}}) {
    f.push_back({ins, "x,r,i", 128, lw == 64 ? 64u : 32u});
    f.push_back({ins, "x,m,i", 128, lw});
    f.push_back({ext, "r,x,i", lw == 64 ? 64u : 32u, 0});
    f.push_back({ext, "m,x,i", lw, 0});
  }
  f.push_back({ZYDIS_MNEMONIC_PEXTRW, "m,x,i", 16, 0});
  for (auto [m, src] : {std::pair{ZYDIS_MNEMONIC_PMOVZXBW, 64u},
                        std::pair{ZYDIS_MNEMONIC_PMOVZXBD, 32u},
                        std::pair{ZYDIS_MNEMONIC_PMOVZXBQ, 16u},
                        std::pair{ZYDIS_MNEMONIC_PMOVZXWD, 64u},
                        std::pair{ZYDIS_MNEMONIC_PMOVZXWQ, 32u},
                        std::pair{ZYDIS_MNEMONIC_PMOVZXDQ, 64u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXBW, 64u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXBD, 32u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXBQ, 16u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXWD, 64u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXWQ, 32u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXDQ, 64u}}) {
    f.push_back({m, "x,x", 128, 0});
    f.push_back({m, "x,m", 128, src});
  }
  // String instructions, plain and rep/repe/repne (raw bytes).
  for (auto [m, op] : {std::pair{ZYDIS_MNEMONIC_MOVSB, 0xA4},
                       std::pair{ZYDIS_MNEMONIC_STOSB, 0xAA},
                       std::pair{ZYDIS_MNEMONIC_LODSB, 0xAC},
                       std::pair{ZYDIS_MNEMONIC_CMPSB, 0xA6},
                       std::pair{ZYDIS_MNEMONIC_SCASB, 0xAE}}) {
    bool cmp = op == 0xA6 || op == 0xAE;
    for (unsigned w : W) {
      std::vector<uint8_t> insn;
      if (w == 16)
        insn.push_back(0x66);
      if (w == 64)
        insn.push_back(0x48);
      insn.push_back(uint8_t(w == 8 ? op : op + 1));
      for (int rep : {0, 0xF3, 0xF2}) {
        if (rep == 0xF2 && !cmp)
          continue;
        std::vector<uint8_t> bytes;
        if (rep)
          bytes.push_back(uint8_t(rep));
        bytes.insert(bytes.end(), insn.begin(), insn.end());
        f.push_back({m, "", w, 0, I::String, {}, false, bytes});
      }
    }
  }
  f.push_back({ZYDIS_MNEMONIC_CVTSS2SD, "x,x", 128, 0, I::Float32});
  f.push_back({ZYDIS_MNEMONIC_CVTSS2SD, "x,m", 128, 32, I::Float32});
  f.push_back({ZYDIS_MNEMONIC_CVTSD2SS, "x,x", 128, 0, I::Float64});
  f.push_back({ZYDIS_MNEMONIC_CVTSD2SS, "x,m", 128, 64, I::Float64});
  for (auto [m, init] : {std::pair{ZYDIS_MNEMONIC_CVTDQ2PD, I::None},
                         std::pair{ZYDIS_MNEMONIC_CVTDQ2PS, I::None},
                         std::pair{ZYDIS_MNEMONIC_CVTTPS2DQ, I::Float32},
                         std::pair{ZYDIS_MNEMONIC_CVTPS2PD, I::Float32},
                         std::pair{ZYDIS_MNEMONIC_CVTPD2PS, I::Float64},
                         std::pair{ZYDIS_MNEMONIC_CVTTPD2DQ, I::Float64},
                         std::pair{ZYDIS_MNEMONIC_CVTPS2DQ, I::Float32},
                         std::pair{ZYDIS_MNEMONIC_CVTPD2DQ, I::Float64},
                         std::pair{ZYDIS_MNEMONIC_MOVSLDUP, I::None},
                         std::pair{ZYDIS_MNEMONIC_MOVSHDUP, I::None}})
    f.push_back({m, "x,x", 128, 0, init});
  f.push_back({ZYDIS_MNEMONIC_MOVDDUP, "x,x", 128, 0});
  f.push_back({ZYDIS_MNEMONIC_MOVDDUP, "x,m", 128, 64});
  return f;
}

ZydisRegister gprOf(unsigned idx, unsigned width) {
  switch (width) {
  case 8: return ZydisRegisterEncode(ZYDIS_REGCLASS_GPR8, idx);
  case 16: return ZydisRegisterEncode(ZYDIS_REGCLASS_GPR16, idx);
  case 32: return ZydisRegisterEncode(ZYDIS_REGCLASS_GPR32, idx);
  default: return ZydisRegisterEncode(ZYDIS_REGCLASS_GPR64, idx);
  }
}

/// One encoded variant of a form plus what the trial must set up.
struct Encoded {
  std::vector<uint8_t> bytes;
  int baseReg = -1; // GPR index that must hold the scratch pointer
  int64_t disp = 0; // memory displacement from that pointer
  int gpr[4] = {-1, -1, -1, -1}; // GPR index per operand (full register)
  int xmm[4] = {-1, -1, -1, -1}; // XMM index per operand
  uint32_t undefinedFlags = 0;
  std::string text;
};

std::optional<Encoded> encodeForm(const Form &form, std::mt19937_64 &rng) {
  if (!form.raw.empty()) {
    Encoded enc;
    enc.bytes = form.raw;
    enc.bytes.push_back(0xC3);
    ZydisDecoder dec;
    ZydisDecoderInit(&dec, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    ZydisDecodedInstruction insn;
    ZydisDecodedOperand dops[ZYDIS_MAX_OPERAND_COUNT];
    if (ZYAN_FAILED(ZydisDecoderDecodeFull(&dec, form.raw.data(),
                                           form.raw.size(), &insn, dops)))
      return std::nullopt;
    ZydisFormatter fmt;
    ZydisFormatterInit(&fmt, ZYDIS_FORMATTER_STYLE_INTEL);
    char text[128];
    ZydisFormatterFormatInstruction(&fmt, &insn, dops,
                                    insn.operand_count_visible, text,
                                    sizeof(text), 0, nullptr);
    enc.text = text;
    return enc;
  }
  for (int attempt = 0; attempt < 64; ++attempt) {
    ZydisEncoderRequest req;
    std::memset(&req, 0, sizeof(req));
    req.machine_mode = ZYDIS_MACHINE_MODE_LONG_64;
    req.mnemonic = form.mnemonic;
    Encoded enc;
    // Memory base: any GPR but rsp; data registers avoid it.
    unsigned base = rng() % 15;
    if (base >= 4)
      ++base;
    // EqualAcc rewrites rAX, so it cannot hold the pointer.
    if (form.init == Form::EqualAcc && base == 0)
      continue;
    StringRef ops(form.operands);
    SmallVector<StringRef> parts;
    if (!ops.empty())
      ops.split(parts, ',');
    req.operand_count = parts.size();
    for (unsigned i = 0; i < parts.size(); ++i) {
      ZydisEncoderOperand &o = req.operands[i];
      unsigned w = (i == 1 && form.srcWidth) ? form.srcWidth : form.width;
      switch (parts[i].front()) {
      case 'r': {
        unsigned maxId = w == 8 ? 20 : 16;
        // GPR8 ids: al..bl, ah..bh, spl..dil, r8b..r15b.
        auto gprIndex = [&](unsigned id) {
          return w == 8 ? (id < 4 ? id : id - 4) : id;
        };
        unsigned id;
        do
          id = rng() % maxId;
        while (gprIndex(id) == base || gprIndex(id) == 4 ||
               // divisors must not alias the rDX:rAX dividend
               (form.init == Form::SmallDividend &&
                (gprIndex(id) == 0 || gprIndex(id) == 2)));
        o.type = ZYDIS_OPERAND_TYPE_REGISTER;
        o.reg.value = w == 8 ? ZydisRegisterEncode(ZYDIS_REGCLASS_GPR8, id)
                             : gprOf(id, w);
        // ah..bh are not full registers; leave them out of the setup.
        if (!(w == 8 && id >= 4 && id < 8))
          enc.gpr[i] = gprIndex(id);
        break;
      }
      case 'm':
        o.type = ZYDIS_OPERAND_TYPE_MEMORY;
        o.mem.base = gprOf(base, 64);
        // Keep 16-byte operands 16-byte aligned (movaps-style faults).
        o.mem.displacement = int8_t(rng()) & (w >= 128 ? ~15 : ~0);
        // Zydis wants LEA's memory operand sized by the address width.
        o.mem.size = form.mnemonic == ZYDIS_MNEMONIC_LEA ? 8 : w / 8;
        enc.baseReg = base;
        enc.disp = o.mem.displacement;
        break;
      case 'i': {
        o.type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
        int64_t v = int64_t(rng());
        bool isShift = form.mnemonic == ZYDIS_MNEMONIC_SHL ||
                       form.mnemonic == ZYDIS_MNEMONIC_SHR ||
                       form.mnemonic == ZYDIS_MNEMONIC_SAR ||
                       form.mnemonic == ZYDIS_MNEMONIC_ROL ||
                       form.mnemonic == ZYDIS_MNEMONIC_ROR ||
                       form.mnemonic == ZYDIS_MNEMONIC_RCL ||
                       form.mnemonic == ZYDIS_MNEMONIC_RCR ||
                       form.mnemonic == ZYDIS_MNEMONIC_BT ||
                       form.mnemonic == ZYDIS_MNEMONIC_BTS ||
                       form.mnemonic == ZYDIS_MNEMONIC_BTR ||
                       form.mnemonic == ZYDIS_MNEMONIC_BTC;
        bool dshift = form.mnemonic == ZYDIS_MNEMONIC_SHLD ||
                      form.mnemonic == ZYDIS_MNEMONIC_SHRD;
        if (dshift && form.width == 16)
          v = rng() % 17;
        else if (isShift || dshift)
          v = rng() % 64;
        else if (form.init == Form::SmallCount ||
                 form.mnemonic == ZYDIS_MNEMONIC_PSLLDQ ||
                 form.mnemonic == ZYDIS_MNEMONIC_PSRLDQ)
          v = rng() % 80;
        else if (form.mnemonic == ZYDIS_MNEMONIC_CMPSS ||
                 form.mnemonic == ZYDIS_MNEMONIC_CMPSD ||
                 form.mnemonic == ZYDIS_MNEMONIC_CMPPS ||
                 form.mnemonic == ZYDIS_MNEMONIC_CMPPD)
          v = rng() % 8; // legacy SSE predicates (VEX allows 0..31)
        else if (form.width == 128 || (form.width == 32 && i == 2))
          v = int8_t(rng()); // shuffle selectors and lane indices
        else if (w == 8 || rng() % 2)
          v = int8_t(v);
        else if (w == 16)
          v = int16_t(v);
        else if (!(form.mnemonic == ZYDIS_MNEMONIC_MOV && w == 64 &&
                   parts[0] == "r"))
          v = int32_t(v);
        o.imm.s = v;
        break;
      }
      case 'c':
        o.type = ZYDIS_OPERAND_TYPE_REGISTER;
        o.reg.value = ZYDIS_REGISTER_CL;
        break;
      case 'x':
        o.type = ZYDIS_OPERAND_TYPE_REGISTER;
        enc.xmm[i] = rng() % 16;
        o.reg.value = ZydisRegisterEncode(ZYDIS_REGCLASS_XMM, enc.xmm[i]);
        break;
      case '1':
        o.type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
        o.imm.u = 1;
        break;
      }
    }
    if (form.width && parts.empty())
      req.operand_size_hint = ZydisOperandSizeHint(form.width / 8);
    uint8_t buf[ZYDIS_MAX_INSTRUCTION_LENGTH];
    ZyanUSize len = sizeof(buf);
    if (ZYAN_FAILED(ZydisEncoderEncodeInstruction(&req, buf, &len)))
      continue;
    // A memory base that a register operand aliases would make the
    // pointer setup ambiguous; the register choice above avoids it.
    enc.bytes.assign(buf, buf + len);
    enc.bytes.insert(enc.bytes.end(), form.suffix.begin(), form.suffix.end());
    enc.bytes.push_back(0xC3); // ret

    ZydisDecoder dec;
    ZydisDecoderInit(&dec, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    ZydisDecodedInstruction insn;
    ZydisDecodedOperand dops[ZYDIS_MAX_OPERAND_COUNT];
    if (ZYAN_FAILED(ZydisDecoderDecodeFull(&dec, buf, len, &insn, dops)))
      continue;
    if (insn.cpu_flags)
      enc.undefinedFlags = insn.cpu_flags->undefined;
    // Shifts/rotates: OF is architecturally undefined unless the count is 1.
    bool shiftLike = form.mnemonic == ZYDIS_MNEMONIC_SHL ||
                     form.mnemonic == ZYDIS_MNEMONIC_SHR ||
                     form.mnemonic == ZYDIS_MNEMONIC_SAR ||
                     form.mnemonic == ZYDIS_MNEMONIC_ROL ||
                     form.mnemonic == ZYDIS_MNEMONIC_ROR ||
                     form.mnemonic == ZYDIS_MNEMONIC_RCL ||
                     form.mnemonic == ZYDIS_MNEMONIC_RCR;
    // Zydis marks OF undefined for every rotate; it is defined for an
    // immediate count of 1.
    if (shiftLike) {
      bool one = dops[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
                 dops[1].imm.value.u == 1;
      if (one)
        enc.undefinedFlags &= ~(1u << 11);
      else
        enc.undefinedFlags |= 1u << 11;
    }
    ZydisFormatter fmt;
    ZydisFormatterInit(&fmt, ZYDIS_FORMATTER_STYLE_INTEL);
    char text[128];
    ZydisFormatterFormatInstruction(&fmt, &insn, dops,
                                    insn.operand_count_visible, text,
                                    sizeof(text), 0, nullptr);
    enc.text = text;
    return enc;
  }
  return std::nullopt;
}

int runForms(mlir::MLIRContext &ctx) {
  constexpr uint64_t kCodeAddr = 0x20000000;
  BinaryImage pageImage =
      BinaryImage::fromBytes(kCodeAddr, std::vector<uint8_t>(kPage, 0));
  Harness harness(pageImage);
  if (!harness.setup()) {
    errs() << harness.error() << "\n";
    return 2;
  }
  std::mt19937_64 rng(seed);
  std::mt19937_64 inputRng(seed + 1);
  // Mostly moderate values that convert to integers in range, plus random
  // bit patterns, signed zeros, infinities and NaNs.
  // Integer conversion boundaries (cvtt*2si range checks).
  const double kEdges[] = {0x1p31,  -0x1p31,       0x1p31 - 0.5,
                           -0x1p31 - 0.5, -0x1p31 - 1, 0x1p31 - 1,
                           0x1p63,  -0x1p63,       0x1p63 - 1024,
                           -0x1p63 - 2048, 0.5,    -0.5,
                           1.5,     2.5,           -2.5};
  auto randomFloat = [&]() -> double {
    switch (inputRng() % 18) {
    case 16: case 17:
      return kEdges[inputRng() % std::size(kEdges)];
    case 0: return 0.0;
    case 1: return -0.0;
    case 2: return (inputRng() % 2 ? 1 : -1) * HUGE_VAL;
    case 3: return std::nan("");
    case 4: case 5: case 6: {
      uint64_t bits = inputRng();
      double d;
      std::memcpy(&d, &bits, 8);
      return d;
    }
    default:
      return std::ldexp(double(int64_t(inputRng())) / double(1ull << 62),
                        int(inputRng() % 80) - 20);
    }
  };
  unsigned tested = 0, failedForms = 0, skippedTrials = 0;
  constexpr uint32_t kAllFlags = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6) |
                                 (1 << 7) | (1 << 11);
  for (const Form &form : buildForms()) {
    if (!filter.empty() && filter != ZydisMnemonicGetString(form.mnemonic))
      continue;
    for (unsigned v = 0; v < variants; ++v) {
      auto enc = encodeForm(form, rng);
      if (!enc) {
        outs() << "SKIP " << ZydisMnemonicGetString(form.mnemonic) << " "
               << form.operands << " w" << form.width << ": not encodable\n";
        break;
      }
      ++tested;
      std::vector<uint8_t> page(kPage, 0);
      std::copy(enc->bytes.begin(), enc->bytes.end(), page.begin());
      BinaryImage img = BinaryImage::fromBytes(kCodeAddr, page);
      harness.setCode(enc->bytes);
      auto j = liftAndJit(ctx, img, kCodeAddr, "form");
      if (!j) {
        outs() << "FAIL " << enc->text << ": "
               << toString(j.takeError()) << "\n";
        ++failedForms;
        continue;
      }
      const Encoded &e = *enc;
      auto customize = [&](State &s, uint64_t ptr,
                           MutableArrayRef<uint8_t> mem) {
        uint8_t *memOp = nullptr;
        if (e.baseReg >= 0) {
          s.gpr[e.baseReg] = ptr;
          memOp = &mem[ptr + e.disp - harness.scratchBase()];
        }
        // leave: rsp = rbp; pop rbp. With rbp = rsp - 8 it returns normally.
        if (form.init == Form::FramePointer)
          s.gpr[unsigned(Reg::RBP)] = s.gpr[unsigned(Reg::RSP)] - 8;
        if (form.init == Form::SmallDividend) {
          // Keep rDX:rAX / divisor in range most of the time.
          s.gpr[unsigned(Reg::RDX)] = 0;
          if (form.width == 8)
            s.gpr[unsigned(Reg::RAX)] &= ~0xff00ull;
        }
        uint64_t mask = form.width >= 64 ? ~0ull : (1ull << form.width) - 1;
        if (form.init == Form::SparseSrc) {
          uint64_t v = 0;
          switch (inputRng() % 4) {
          case 0: v = 0; break;
          case 1: v = 1ull << (inputRng() % form.width); break;
          default: v = inputRng(); break;
          }
          if (e.gpr[1] >= 0)
            s.gpr[e.gpr[1]] = v;
          else if (memOp)
            std::memcpy(memOp, &v, form.width / 8);
        }
        if (form.init == Form::EqualAcc && inputRng() % 2) {
          uint64_t d = 0;
          if (e.gpr[0] >= 0)
            d = s.gpr[e.gpr[0]];
          else if (memOp)
            std::memcpy(&d, memOp, 8);
          uint64_t &rax = s.gpr[unsigned(Reg::RAX)];
          rax = (rax & ~mask) | (d & mask);
        }
        if (form.init == Form::SmallCount && inputRng() % 4) {
          uint64_t c = inputRng() % 80;
          if (e.xmm[1] >= 0)
            std::memcpy(s.xmm[e.xmm[1]], &c, 8);
          else if (memOp)
            std::memcpy(memOp, &c, 8);
        }
        if (form.init == Form::String) {
          // rsi -> ptr, rdi -> ptr + 512, rcx small; equal runs so that
          // repe cmps/scas iterate.
          uint64_t base = ptr - harness.scratchBase();
          s.gpr[unsigned(Reg::RSI)] = ptr;
          s.gpr[unsigned(Reg::RDI)] = ptr + 512;
          s.gpr[unsigned(Reg::RCX)] = inputRng() % 4 ? inputRng() % 24 : 0;
          unsigned run = inputRng() % 200;
          uint8_t fillByte = uint8_t(s.gpr[unsigned(Reg::RAX)]);
          for (unsigned k = 0; k < run; ++k) {
            mem[base + 512 + k] = inputRng() % 2 ? mem[base + k] : fillByte;
            if (inputRng() % 3 == 0)
              mem[base + k] = mem[base + 512 + k];
          }
        }
        if (form.init == Form::Float32 || form.init == Form::Float64) {
          bool dbl = form.init == Form::Float64;
          auto fill = [&](uint8_t *p, unsigned bytes) {
            for (unsigned off = 0; off < bytes; off += dbl ? 8 : 4) {
              double v = randomFloat();
              if (dbl) {
                std::memcpy(p + off, &v, 8);
              } else {
                float f32 = float(v);
                std::memcpy(p + off, &f32, 4);
              }
            }
          };
          for (auto &x : s.xmm)
            fill(x, 16);
          if (memOp)
            fill(memOp, 16);
        }
      };
      bool ok = true;
      for (unsigned t = 0; t < trials && ok; ++t) {
        unsigned fpLane = form.init == Form::Float32   ? 32
                          : form.init == Form::Float64 ? 64
                                                       : 0;
        auto r = harness.trial(kCodeAddr, j->fn, {}, t, customize,
                               kAllFlags & ~enc->undefinedFlags, fpLane,
                               form.low32 ? 0xffffffffull : ~0ull);
        if (r == Harness::Skipped)
          ++skippedTrials;
        ok = r != Harness::Mismatch;
      }
      if (!ok) {
        outs() << "FAIL " << enc->text << ": " << harness.error() << "\n";
        ++failedForms;
      } else if (verbose) {
        outs() << "ok   " << enc->text << "\n";
      }
    }
  }
  outs() << tested << " encodings tested, " << failedForms << " failed, "
         << skippedTrials << " trials skipped (hardware fault)\n";
  return failedForms ? 1 : 0;
}

int main(int argc, char **argv) {
  InitLLVM init(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "Kraftwerk differential tester\n");
  InitializeNativeTarget();
  InitializeNativeTargetAsmPrinter();

  mlir::MLIRContext ctx;
  ctx.loadDialect<mach::MachDialect, mlir::arith::ArithDialect, mlir::math::MathDialect,
                  mlir::cf::ControlFlowDialect, mlir::func::FuncDialect,
                  mlir::LLVM::LLVMDialect>();
  mlir::registerBuiltinDialectTranslation(ctx);
  mlir::registerLLVMDialectTranslation(ctx);

  if (forms)
    return runForms(ctx);
  if (inputFile.empty() || funcs.empty()) {
    errs() << "need BINARY --func=... or --forms\n";
    return 2;
  }
  auto image = BinaryImage::load(inputFile);
  if (!image) {
    errs() << toString(image.takeError()) << "\n";
    return 2;
  }

  Harness harness(*image);
  if (!harness.setup()) {
    errs() << harness.error() << "\n";
    return 2;
  }

  unsigned failures = 0;
  for (const std::string &spec : funcs) {
    auto [name, kindStr] = StringRef(spec).split(':');
    SmallVector<StringRef> kindRefs;
    if (!kindStr.empty())
      kindStr.split(kindRefs, ',');
    // `nan32` / `nan64` in the list: XMM lanes that are NaN on both sides
    // compare equal (payloads are not modelled).
    unsigned nanLane = 0;
    std::vector<std::string> kinds;
    for (StringRef k : kindRefs) {
      if (k == "nan32" || k == "nan64")
        nanLane = k == "nan32" ? 32 : 64;
      else
        kinds.push_back(k.str());
    }

    auto addr = image->symbolAddress(name);
    if (!addr) {
      outs() << "FAIL " << name << ": unknown symbol\n";
      ++failures;
      continue;
    }
    auto j = liftAndJit(ctx, *image, *addr, name);
    if (!j) {
      outs() << "FAIL " << name << ": " << toString(j.takeError()) << "\n";
      ++failures;
      continue;
    }
    auto fn = j->fn;
    bool ok = true;
    for (unsigned t = 0; t < trials && ok; ++t)
      ok = harness.trial(*addr, fn, kinds, t, nullptr, 0, nanLane) !=
           Harness::Mismatch;
    if (ok) {
      outs() << "PASS " << name << " (" << trials << " trials)\n";
    } else {
      outs() << "FAIL " << name << ": " << harness.error() << "\n";
      ++failures;
    }
  }
  return failures ? 1 : 0;
}
