//===- SemBuilder.h - Builder API for generated x86 semantics --*- C++ -*-===//
//
// The TableGen-generated semantic functions (X86Semantics.inc) are written
// against this API. One SemBuilder lifts one instruction at a time into
// mach/arith ops, reading and updating a MachineState.
//
// Reads (op, gpr, flag, ...) always see the state at instruction start;
// writes become visible only to the next instruction.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_X86_SEMBUILDER_H
#define KRAFTWERK_TARGET_X86_SEMBUILDER_H

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Target/X86/MachineState.h"

#include "mlir/IR/Builders.h"
#include "llvm/ADT/DenseMap.h"

#include <Zydis/Zydis.h>
#include <optional>

namespace kraftwerk::x86 {

/// How the instruction ends its basic block.
struct Terminator {
  enum Kind { None, Jump, Branch, Return, Trap } kind = None;
  mlir::Value target; // Jump / Branch
  mlir::Value cond;   // Branch
};

class SemBuilder {
public:
  using Value = mlir::Value;
  using FlagKind = mach::FlagKind;
  using FlagOp = mach::FlagOp;

  SemBuilder(mlir::OpBuilder &b, MachineState &state)
      : b(b), state(state), loc(b.getUnknownLoc()) {}

  /// Starts lifting `insn` at `pc`; the initial state is the current one.
  void begin(uint64_t pc, const ZydisDecodedInstruction &insn,
             const ZydisDecodedOperand *ops, mlir::Location loc);
  /// Commits all writes into the state. Returns failure if an operand could
  /// not be lifted (diagnostic in `error()`).
  mlir::LogicalResult finish();
  const Terminator &terminator() const { return term; }
  const std::string &error() const { return err; }

  //===--- Instruction shape -------------------------------------------===//
  unsigned numOps() const { return insn->operand_count_visible; }
  /// Operand-kind pattern, e.g. "r,m" (r GPR, x XMM, m mem, i imm, ? any).
  bool matches(llvm::StringRef pattern) const;
  unsigned opWidth(unsigned i) const;
  unsigned width() const { return insn->operand_width; }
  uint64_t pc() const { return curPc; }
  uint64_t nextPcValue() const { return curPc + insn->length; }

  //===--- Operands, registers, flags ----------------------------------===//
  Value op(unsigned i);
  void setOp(unsigned i, Value v);
  Value addr(unsigned i);
  Value gpr(Reg r);
  void setGpr(Reg r, Value v);
  /// Low `w` bits of `r`; writes follow x86 rules (32 zero-extends).
  Value reg(Reg r, unsigned w);
  void setReg(Reg r, unsigned w, Value v);
  /// `r` at the width of operand 0.
  Value acc(Reg r) { return reg(r, opWidth(0)); }
  void setAcc(Reg r, Value v) { setReg(r, opWidth(0), v); }
  /// Conditional writes: the destination keeps its full old value (no
  /// 32-bit zero extension) when `c` is false. Used by cmpxchg.
  void setOpIf(unsigned i, Value c, Value v);
  void setAccIf(Reg r, Value c, Value v);
  /// fs (0) / gs (1) segment base.
  Value seg(unsigned i) { return state.seg[i]; }
  void setSeg(unsigned i, Value v) { next.seg[i] = v; }
  Value flag(FlagKind f);
  void setFlag(FlagKind f, Value v);
  /// One flag of a flag computation, as a value.
  Value flagOf(FlagKind f, FlagOp kind, Value a);
  Value flagOf(FlagKind f, FlagOp kind, Value a, Value b2);
  /// Sets every flag `kind` defines; undefined ones become mach.undef, except
  /// that inc/dec keep CF.
  void flags(FlagOp kind, llvm::ArrayRef<Value> args);
  void flags(FlagOp kind, Value a) { flags(kind, llvm::ArrayRef<Value>{a}); }
  void flags(FlagOp kind, Value a, Value b2) {
    flags(kind, llvm::ArrayRef<Value>{a, b2});
  }
  void flags(FlagOp kind, Value a, Value b2, Value c) {
    flags(kind, llvm::ArrayRef<Value>{a, b2, c});
  }
  /// Flags of a shift/rotate by an already-masked count: unchanged when the
  /// count is 0, OF undefined unless the count is 1.
  void shiftFlags(FlagOp kind, Value a, Value count);
  Value cond(CondCode cc);
  Value nextPc();
  Value bytes(unsigned i); // width of operand i in bytes, as i64
  /// Width of operand i as a constant of that width.
  Value wbits(unsigned i) { return cst(opWidth(i), opWidth(i)); }

  //===--- Values ------------------------------------------------------===//
  Value cst(int64_t v, Value like);
  Value cst(int64_t v, unsigned w);
  Value cst(const llvm::APInt &v);
  Value undef(unsigned w);
  Value add(Value a, Value b);
  Value sub(Value a, Value b);
  Value mul(Value a, Value b);
  Value and_(Value a, Value b);
  Value or_(Value a, Value b);
  Value xor_(Value a, Value b);
  Value not_(Value a);
  Value neg(Value a);
  /// x86-safe shifts: counts >= width give 0 (sign fill for ashr).
  Value shl(Value a, Value c);
  Value lshr(Value a, Value c);
  Value ashr(Value a, Value c);
  Value rol(Value a, Value c);
  Value ror(Value a, Value c);
  /// Shift count masked as x86 does (5 bits, 6 for 64-bit operands) and
  /// resized to the width of operand 0.
  Value shcount(Value c);
  Value umulhi(Value a, Value b);
  Value smulhi(Value a, Value b);
  /// Divisions with a zero divisor replaced by 1 (x86 traps instead; LLVM
  /// division by zero would be undefined behaviour).
  Value udiv(Value a, Value b);
  Value sdiv(Value a, Value b);
  Value urem(Value a, Value b);
  Value srem(Value a, Value b);
  Value zext(unsigned w, Value a);
  Value sext(unsigned w, Value a);
  Value trunc(unsigned w, Value a);
  Value widen(Value a) { return zext(2 * widthOf(a), a); }
  Value swiden(Value a) { return sext(2 * widthOf(a), a); }
  Value resize(unsigned opIdx, Value a);  // zext/trunc to operand width
  Value zextto(unsigned opIdx, Value a);
  Value sextto(unsigned opIdx, Value a);
  Value slice(Value a, unsigned off, unsigned w);
  Value concat(Value hi, Value lo);
  /// mach.concat of `parts`, the first in the low bits.
  Value concatParts(llvm::ArrayRef<Value> parts);
  Value insertBits(Value v, Value into, unsigned off);
  Value select(Value c, Value a, Value b);
  Value eq(Value a, Value b);
  Value ne(Value a, Value b);
  Value ult(Value a, Value b);
  Value slt(Value a, Value b);
  Value bswap(Value a);
  Value ugt(Value a, Value b2) { return ult(b2, a); }
  Value sgt(Value a, Value b2) { return slt(b2, a); }
  Value umin(Value a, Value b2) { return select(ult(a, b2), a, b2); }
  Value umax(Value a, Value b2) { return select(ult(a, b2), b2, a); }
  Value smin(Value a, Value b2) { return select(slt(a, b2), a, b2); }
  Value smax(Value a, Value b2) { return select(slt(a, b2), b2, a); }
  /// Leading/trailing zero count (width for 0) and population count.
  Value ctlz(Value a);
  Value cttz(Value a);
  Value ctpop(Value a);
  /// Saturate the signed value `a` to a signed / unsigned `w`-bit value.
  Value ssat(unsigned w, Value a);
  Value usat(unsigned w, Value a);

  /// Vectors are wide integers with lane 0 in the low bits. `lanes` splits
  /// its inputs into `laneWidth`-bit lanes, applies `fn` per lane and
  /// concatenates the results (which may have any equal width).
  using LaneFn1 = llvm::function_ref<Value(Value)>;
  using LaneFn2 = llvm::function_ref<Value(Value, Value)>;
  Value lanes(unsigned laneWidth, Value a, LaneFn1 fn);
  Value lanes(unsigned laneWidth, Value a, Value b2, LaneFn2 fn);
  /// Sum of the lanes of `a`, at lane width.
  Value hadd(unsigned laneWidth, Value a);
  /// Lane i of the result is lane `field_i(imm)` of `src`, where fields are
  /// log2(#lanes) bits wide, lowest first (pshufd, pextrw, shufps, ...).
  /// `imm` must be a constant.
  Value shuffle(unsigned laneWidth, Value src, Value imm);
  /// `dst` with lane `imm mod #lanes` replaced by `v` (pinsrw).
  Value insertLane(unsigned laneWidth, Value dst, Value v, Value imm);
  /// Lane i is lane i of `b2` if bit i of the constant `imm` is set, else of
  /// `a` (pblendw, blendps).
  Value blend(unsigned laneWidth, Value a, Value b2, Value imm);

  /// Scalar IEEE arithmetic on bit patterns (32 = single, 64 = double) in
  /// the default MXCSR mode (round to nearest, no DAZ/FTZ).
  enum class FArith { Add, Sub, Mul, Div, Min, Max };
  Value farith(FArith k, Value a, Value b2);
  Value fadd(Value a, Value b2) { return farith(FArith::Add, a, b2); }
  Value fsub(Value a, Value b2) { return farith(FArith::Sub, a, b2); }
  Value fmul(Value a, Value b2) { return farith(FArith::Mul, a, b2); }
  Value fdiv(Value a, Value b2) { return farith(FArith::Div, a, b2); }
  /// x86 minss/maxss: the second operand unless a < b (a > b).
  Value fmin(Value a, Value b2) { return farith(FArith::Min, a, b2); }
  Value fmax(Value a, Value b2) { return farith(FArith::Max, a, b2); }
  Value fsqrt(Value a);
  /// Round to an integral value, ties to even (the default MXCSR mode).
  Value fround(Value a);
  /// cmpss predicate `imm & 7` (eq, lt, le, unord, neq, nlt, nle, ord) as
  /// an all-ones / zero mask of the operand width.
  Value fcmpMask(Value imm, Value a, Value b2);
  /// Sets ZF/PF/CF as (u)comiss does and clears OF/SF/AF.
  void fcmpFlags(Value a, Value b2);
  /// Integer -> float of width `fw`, rounding to nearest.
  Value sitofp(unsigned fw, Value a);
  /// Float -> `w`-bit integer, truncating; NaN and out-of-range values give
  /// the integer indefinite value 1 << (w - 1).
  Value fptosi(unsigned w, Value a);
  /// Float width conversion (cvtss2sd / cvtsd2ss).
  Value fpconv(unsigned fw, Value a);
  /// Environment queries (mach.opaque): cpuid leaf `a`, subleaf `c` as
  /// i128 eax|ebx|ecx|edx (eax lowest); xgetbv XCR `c` and rdtsc as i64
  /// edx:eax.
  Value cpuid(Value a, Value c);
  Value xgetbv(Value c);
  Value rdtsc();
  Value bit(Value a, Value index); // i1: bit `index` (taken modulo width)
  Value bitmask(Value like, Value index); // 1 << (index mod width)

  //===--- Memory and control ------------------------------------------===//
  Value load(unsigned w, Value addr);
  void store(Value addr, Value v);
  void push(Value v);
  Value pop(unsigned opIdx); // pop at the width of operand opIdx
  void jump(Value target);
  void branch(Value c, Value target);
  void call(Value target);
  void ret(Value extra = {});
  void trap();

private:
  unsigned widthOf(Value v) const;
  Value commitReg(Reg r, unsigned off, unsigned w, Value base, Value v);
  void fail(const llvm::Twine &msg);

  mlir::OpBuilder &b;
  MachineState &state;     // committed state (instruction start until finish)
  MachineState next;       // pending writes
  mlir::Location loc;
  const ZydisDecodedInstruction *insn = nullptr;
  const ZydisDecodedOperand *ops = nullptr;
  uint64_t curPc = 0;
  llvm::SmallDenseMap<unsigned, Value, 4> opCache;
  Terminator term;
  mlir::Value pendingCall;
  std::string err;
};

/// Generated from X86Semantics.td. Returns false if no semantic matches.
bool liftSemantics(SemBuilder &sb, ZydisMnemonic mnemonic);

/// Mnemonics with at least one semantic, null-terminated (generated).
extern const char *const kSupportedMnemonics[];

} // namespace kraftwerk::x86

#endif
