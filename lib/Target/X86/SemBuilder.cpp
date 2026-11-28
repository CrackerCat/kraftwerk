#include "kraftwerk/Target/X86/SemBuilder.h"
#include "kraftwerk/Dialect/Mach/FlagSemantics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Matchers.h"
#include "llvm/Support/Format.h"

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::x86;
using mach::FlagKind;
using mach::FlagOp;

namespace {

struct RegRef {
  enum Kind { GPR, XMM, Unsupported } kind = Unsupported;
  unsigned idx = 0, off = 0, width = 0;
};

RegRef mapReg(ZydisRegister r) {
  RegRef ref;
  switch (ZydisRegisterGetClass(r)) {
  case ZYDIS_REGCLASS_GPR8:
  case ZYDIS_REGCLASS_GPR16:
  case ZYDIS_REGCLASS_GPR32:
  case ZYDIS_REGCLASS_GPR64: {
    ZydisRegister full =
        ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, r);
    ref.kind = RegRef::GPR;
    ref.idx = ZydisRegisterGetId(full);
    ref.width = ZydisRegisterGetWidth(ZYDIS_MACHINE_MODE_LONG_64, r);
    ref.off = (r == ZYDIS_REGISTER_AH || r == ZYDIS_REGISTER_CH ||
               r == ZYDIS_REGISTER_DH || r == ZYDIS_REGISTER_BH)
                  ? 8
                  : 0;
    return ref;
  }
  case ZYDIS_REGCLASS_XMM:
    ref.kind = RegRef::XMM;
    ref.idx = ZydisRegisterGetId(r);
    ref.width = 128;
    return ref;
  default:
    return ref;
  }
}

} // namespace

//===----------------------------------------------------------------------===//
// Instruction lifecycle
//===----------------------------------------------------------------------===//

void SemBuilder::begin(uint64_t pc, const ZydisDecodedInstruction &i,
                       const ZydisDecodedOperand *o, Location l) {
  curPc = pc;
  insn = &i;
  ops = o;
  loc = l;
  next = state;
  opCache.clear();
  term = Terminator();
  err.clear();
  pendingCall = Value();
}

LogicalResult SemBuilder::finish() {
  if (!err.empty())
    return failure();
  state = next;
  if (pendingCall) {
    auto types = MachineState::types(b.getContext());
    auto call = mach::CallOp::create(b, loc, types, pendingCall,
                                     state.flatten());
    state = MachineState::fromRange(call.getResults());
  }
  return success();
}

void SemBuilder::fail(const Twine &msg) {
  if (err.empty())
    err = msg.str();
}

unsigned SemBuilder::widthOf(Value v) const {
  return cast<IntegerType>(v.getType()).getWidth();
}

unsigned SemBuilder::opWidth(unsigned i) const {
  if (i >= insn->operand_count_visible)
    return insn->operand_width;
  const ZydisDecodedOperand &o = ops[i];
  if (o.type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
    return o.imm.is_relative ? 64 : insn->operand_width;
  return o.size;
}

bool SemBuilder::matches(StringRef pattern) const {
  // One letter per visible operand: r GPR, x XMM, m memory, i immediate,
  // ? anything. Separated by commas.
  SmallVector<StringRef> parts;
  pattern.split(parts, ',');
  if (parts.size() != insn->operand_count_visible)
    return false;
  for (unsigned i = 0; i < parts.size(); ++i) {
    const ZydisDecodedOperand &o = ops[i];
    char want = parts[i].trim().front();
    bool ok = false;
    switch (want) {
    case '?': ok = true; break;
    case 'm': ok = o.type == ZYDIS_OPERAND_TYPE_MEMORY; break;
    case 'i': ok = o.type == ZYDIS_OPERAND_TYPE_IMMEDIATE; break;
    case 'r':
    case 'x':
      ok = o.type == ZYDIS_OPERAND_TYPE_REGISTER &&
           mapReg(o.reg.value).kind ==
               (want == 'r' ? RegRef::GPR : RegRef::XMM);
      break;
    }
    if (!ok)
      return false;
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Operands
//===----------------------------------------------------------------------===//

Value SemBuilder::addr(unsigned i) {
  const ZydisDecodedOperand &o = ops[i];
  if (o.type != ZYDIS_OPERAND_TYPE_MEMORY) {
    fail("operand is not a memory reference");
    return cst(0, 64);
  }
  Value a;
  auto addTerm = [&](Value t) { a = a ? add(a, t) : t; };
  if (o.mem.base == ZYDIS_REGISTER_RIP || o.mem.base == ZYDIS_REGISTER_EIP) {
    addTerm(cst(int64_t(nextPcValue()), 64));
  } else if (o.mem.base != ZYDIS_REGISTER_NONE) {
    RegRef r = mapReg(o.mem.base);
    if (r.kind != RegRef::GPR) {
      fail("unsupported base register");
      return cst(0, 64);
    }
    addTerm(zext(64, slice(state.gpr[r.idx], 0, r.width)));
  }
  if (o.mem.index != ZYDIS_REGISTER_NONE) {
    RegRef r = mapReg(o.mem.index);
    if (r.kind != RegRef::GPR) {
      fail("unsupported index register (VSIB?)");
      return cst(0, 64);
    }
    Value idx = zext(64, slice(state.gpr[r.idx], 0, r.width));
    if (o.mem.scale > 1)
      idx = mul(idx, cst(o.mem.scale, 64));
    addTerm(idx);
  }
  if (o.mem.disp.has_displacement && o.mem.disp.value != 0)
    addTerm(cst(o.mem.disp.value, 64));
  if (!a)
    a = cst(0, 64);
  if (insn->address_width == 32)
    a = zext(64, trunc(32, a));
  // fs/gs add their base after the (possibly truncated) offset; the other
  // segment bases are 0 in 64-bit mode.
  if (o.mem.segment == ZYDIS_REGISTER_FS)
    a = add(state.seg[0], a);
  else if (o.mem.segment == ZYDIS_REGISTER_GS)
    a = add(state.seg[1], a);
  return a;
}

Value SemBuilder::op(unsigned i) {
  if (auto it = opCache.find(i); it != opCache.end())
    return it->second;
  Value v;
  if (i >= insn->operand_count_visible) {
    fail("operand index out of range");
    return cst(0, insn->operand_width ? insn->operand_width : 64);
  }
  const ZydisDecodedOperand &o = ops[i];
  switch (o.type) {
  case ZYDIS_OPERAND_TYPE_REGISTER: {
    RegRef r = mapReg(o.reg.value);
    if (r.kind == RegRef::GPR) {
      v = slice(state.gpr[r.idx], r.off, r.width);
    } else if (r.kind == RegRef::XMM) {
      // Always the whole register: Zydis' operand sizes do not say which
      // part an instruction reads (movhlps reports 64 for the high half).
      v = state.xmm[r.idx];
    } else {
      fail(Twine("unsupported register ") +
           ZydisRegisterGetString(o.reg.value));
      v = cst(0, o.size ? o.size : 64);
    }
    break;
  }
  case ZYDIS_OPERAND_TYPE_MEMORY:
    v = load(o.size, addr(i));
    break;
  case ZYDIS_OPERAND_TYPE_IMMEDIATE:
    if (o.imm.is_relative)
      v = cst(int64_t(nextPcValue() + o.imm.value.u), 64);
    else
      v = cst(int64_t(o.imm.value.u), opWidth(i));
    break;
  default:
    fail("unsupported operand kind");
    v = cst(0, 64);
  }
  opCache[i] = v;
  return v;
}

Value SemBuilder::commitReg(Reg r, unsigned off, unsigned w, Value base,
                            Value v) {
  (void)r;
  if (w == 64)
    return v;
  if (w == 32 && off == 0)
    return zext(64, v); // x86-64: 32-bit writes clear the upper half
  return mach::InsertOp::create(b, loc, base.getType(), v, base, off);
}

void SemBuilder::setOp(unsigned i, Value v) {
  if (i >= insn->operand_count_visible)
    return fail("operand index out of range");
  const ZydisDecodedOperand &o = ops[i];
  switch (o.type) {
  case ZYDIS_OPERAND_TYPE_REGISTER: {
    RegRef r = mapReg(o.reg.value);
    if (r.kind == RegRef::GPR) {
      if (widthOf(v) != r.width)
        return fail("write width does not match register width");
      next.gpr[r.idx] =
          commitReg(Reg(r.idx), r.off, r.width, next.gpr[r.idx], v);
    } else if (r.kind == RegRef::XMM) {
      next.xmm[r.idx] =
          widthOf(v) == 128
              ? v
              : Value(mach::InsertOp::create(b, loc, next.xmm[r.idx].getType(), v,
                                           next.xmm[r.idx], 0));
    } else {
      fail("unsupported destination register");
    }
    return;
  }
  case ZYDIS_OPERAND_TYPE_MEMORY:
    if (widthOf(v) != o.size)
      return fail("store width does not match operand width");
    store(addr(i), v);
    return;
  default:
    fail("operand is not writable");
  }
}

Value SemBuilder::gpr(Reg r) { return state.gpr[unsigned(r)]; }
void SemBuilder::setGpr(Reg r, Value v) { next.gpr[unsigned(r)] = v; }

Value SemBuilder::reg(Reg r, unsigned w) {
  return slice(state.gpr[unsigned(r)], 0, w);
}

void SemBuilder::setReg(Reg r, unsigned w, Value v) {
  if (widthOf(v) != w)
    return fail("setReg width mismatch");
  next.gpr[unsigned(r)] = commitReg(r, 0, w, next.gpr[unsigned(r)], v);
}

void SemBuilder::setOpIf(unsigned i, Value c, Value v) {
  if (i >= insn->operand_count_visible)
    return fail("operand index out of range");
  const ZydisDecodedOperand &o = ops[i];
  if (o.type != ZYDIS_OPERAND_TYPE_REGISTER ||
      mapReg(o.reg.value).kind != RegRef::GPR)
    return fail("conditional write needs a GPR destination");
  RegRef r = mapReg(o.reg.value);
  if (widthOf(v) != r.width)
    return fail("write width does not match register width");
  Value old = next.gpr[r.idx];
  next.gpr[r.idx] =
      select(c, commitReg(Reg(r.idx), r.off, r.width, old, v), old);
}
void SemBuilder::setAccIf(Reg r, Value c, Value v) {
  unsigned w = opWidth(0);
  if (widthOf(v) != w)
    return fail("setAccIf width mismatch");
  Value old = next.gpr[unsigned(r)];
  next.gpr[unsigned(r)] = select(c, commitReg(r, 0, w, old, v), old);
}

Value SemBuilder::flagOf(FlagKind f, FlagOp kind, Value a) {
  return mach::FlagOpOp::create(b, loc, b.getI1Type(), f, kind,
                                ValueRange{a});
}
Value SemBuilder::flagOf(FlagKind f, FlagOp kind, Value a, Value b2) {
  return mach::FlagOpOp::create(b, loc, b.getI1Type(), f, kind,
                                ValueRange{a, b2});
}

Value SemBuilder::flag(FlagKind f) { return state.flags[unsigned(f)]; }
void SemBuilder::setFlag(FlagKind f, Value v) { next.flags[unsigned(f)] = v; }

static constexpr FlagKind kFlags[] = {FlagKind::cf, FlagKind::pf,
                                      FlagKind::af, FlagKind::zf,
                                      FlagKind::sf, FlagKind::of};

void SemBuilder::flags(FlagOp kind, ArrayRef<Value> args) {
  for (FlagKind f : kFlags) {
    Value v;
    if (mach::isFlagDefined(f, kind))
      v = mach::FlagOpOp::create(b, loc, b.getI1Type(), f, kind, args);
    else if ((kind == FlagOp::inc || kind == FlagOp::dec) &&
             f == FlagKind::cf)
      continue;
    else
      v = undef(1);
    next.flags[unsigned(f)] = v;
  }
}

void SemBuilder::shiftFlags(FlagOp kind, Value a, Value count) {
  bool rotate = kind == FlagOp::rol || kind == FlagOp::ror;
  Value isZero = eq(count, cst(0, count));
  Value isOne = eq(count, cst(1, count));
  for (FlagKind f : kFlags) {
    Value nv;
    if (mach::isFlagDefined(f, kind)) {
      nv = mach::FlagOpOp::create(b, loc, b.getI1Type(), f, kind,
                                  ValueRange{a, count});
      if (f == FlagKind::of)
        nv = select(isOne, nv, undef(1));
    } else if (rotate) {
      continue; // rotates leave SF/ZF/AF/PF alone
    } else {
      nv = undef(1);
    }
    next.flags[unsigned(f)] = select(isZero, flag(f), nv);
  }
}

Value SemBuilder::cond(CondCode cc) {
  Value cf = flag(FlagKind::cf), zf = flag(FlagKind::zf);
  Value sf = flag(FlagKind::sf), of = flag(FlagKind::of);
  Value pf = flag(FlagKind::pf);
  auto lnot = [&](Value v) { return xor_(v, cst(1, v)); };
  switch (cc) {
  case CondCode::O: return of;
  case CondCode::NO: return lnot(of);
  case CondCode::B: return cf;
  case CondCode::NB: return lnot(cf);
  case CondCode::Z: return zf;
  case CondCode::NZ: return lnot(zf);
  case CondCode::BE: return or_(cf, zf);
  case CondCode::NBE: return lnot(or_(cf, zf));
  case CondCode::S: return sf;
  case CondCode::NS: return lnot(sf);
  case CondCode::P: return pf;
  case CondCode::NP: return lnot(pf);
  case CondCode::L: return xor_(sf, of);
  case CondCode::NL: return lnot(xor_(sf, of));
  case CondCode::LE: return or_(zf, xor_(sf, of));
  case CondCode::NLE: return lnot(or_(zf, xor_(sf, of)));
  }
  llvm_unreachable("cc");
}

Value SemBuilder::nextPc() { return cst(int64_t(nextPcValue()), 64); }
Value SemBuilder::bytes(unsigned i) { return cst(opWidth(i) / 8, 64); }

//===----------------------------------------------------------------------===//
// Values
//===----------------------------------------------------------------------===//

Value SemBuilder::cst(const APInt &v) {
  Type t = b.getIntegerType(v.getBitWidth());
  return arith::ConstantOp::create(b, loc, t, b.getIntegerAttr(t, v));
}
Value SemBuilder::cst(int64_t v, unsigned w) {
  Type t = b.getIntegerType(w);
  return arith::ConstantOp::create(
      b, loc, t,
      b.getIntegerAttr(t, APInt(w, uint64_t(v), /*isSigned=*/true,
                                /*implicitTrunc=*/true)));
}
Value SemBuilder::cst(int64_t v, Value like) { return cst(v, widthOf(like)); }
Value SemBuilder::undef(unsigned w) {
  return mach::UndefOp::create(b, loc, b.getIntegerType(w));
}

Value SemBuilder::add(Value x, Value y) {
  return arith::AddIOp::create(b, loc, x, y);
}
Value SemBuilder::sub(Value x, Value y) {
  return arith::SubIOp::create(b, loc, x, y);
}
Value SemBuilder::mul(Value x, Value y) {
  return arith::MulIOp::create(b, loc, x, y);
}
Value SemBuilder::and_(Value x, Value y) {
  return arith::AndIOp::create(b, loc, x, y);
}
Value SemBuilder::or_(Value x, Value y) {
  return arith::OrIOp::create(b, loc, x, y);
}
Value SemBuilder::xor_(Value x, Value y) {
  return arith::XOrIOp::create(b, loc, x, y);
}
Value SemBuilder::not_(Value x) { return xor_(x, cst(-1, x)); }
Value SemBuilder::neg(Value x) { return sub(cst(0, x), x); }

/// Count `c` as a `w`-bit value plus whether it is >= w (counts may be
/// wider than the operand, e.g. psllq with an xmm count).
static std::pair<Value, Value> shiftCount(SemBuilder &sb, OpBuilder &b,
                                          Location loc, unsigned w, Value c) {
  unsigned cw = cast<IntegerType>(c.getType()).getWidth();
  Value big;
  if (cw > w) {
    big = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::uge, c,
                                sb.cst(w, cw));
    c = sb.trunc(w, c);
  } else {
    c = sb.zext(w, c);
    big = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::uge, c,
                                sb.cst(w, w));
  }
  return {c, big};
}
Value SemBuilder::shl(Value a, Value c) {
  auto [n, big] = shiftCount(*this, b, loc, widthOf(a), c);
  Value safe = select(big, cst(0, a), n);
  return select(big, cst(0, a), arith::ShLIOp::create(b, loc, a, safe));
}
Value SemBuilder::lshr(Value a, Value c) {
  auto [n, big] = shiftCount(*this, b, loc, widthOf(a), c);
  Value safe = select(big, cst(0, a), n);
  return select(big, cst(0, a), arith::ShRUIOp::create(b, loc, a, safe));
}
Value SemBuilder::ashr(Value a, Value c) {
  unsigned w = widthOf(a);
  auto [n, big] = shiftCount(*this, b, loc, w, c);
  return arith::ShRSIOp::create(b, loc, a, select(big, cst(w - 1, a), n));
}
Value SemBuilder::rol(Value a, Value c) {
  unsigned w = widthOf(a);
  Value n = arith::RemUIOp::create(b, loc, c, cst(w, c));
  Value inv = arith::RemUIOp::create(b, loc, sub(cst(w, c), n), cst(w, c));
  return or_(arith::ShLIOp::create(b, loc, a, n),
             arith::ShRUIOp::create(b, loc, a, inv));
}
Value SemBuilder::ror(Value a, Value c) {
  unsigned w = widthOf(a);
  Value n = arith::RemUIOp::create(b, loc, c, cst(w, c));
  Value inv = arith::RemUIOp::create(b, loc, sub(cst(w, c), n), cst(w, c));
  return or_(arith::ShRUIOp::create(b, loc, a, n),
             arith::ShLIOp::create(b, loc, a, inv));
}
Value SemBuilder::shcount(Value c) {
  unsigned w = opWidth(0);
  Value r = resize(0, c);
  return and_(r, cst(w == 64 ? 63 : 31, w));
}
Value SemBuilder::umulhi(Value x, Value y) {
  return arith::MulUIExtendedOp::create(b, loc, x, y).getHigh();
}
Value SemBuilder::smulhi(Value x, Value y) {
  return arith::MulSIExtendedOp::create(b, loc, x, y).getHigh();
}
static Value safeDivisor(SemBuilder &sb, Value d) {
  return sb.select(sb.eq(d, sb.cst(0, d)), sb.cst(1, d), d);
}
Value SemBuilder::udiv(Value x, Value y) {
  return arith::DivUIOp::create(b, loc, x, safeDivisor(*this, y));
}
Value SemBuilder::sdiv(Value x, Value y) {
  return arith::DivSIOp::create(b, loc, x, safeDivisor(*this, y));
}
Value SemBuilder::urem(Value x, Value y) {
  return arith::RemUIOp::create(b, loc, x, safeDivisor(*this, y));
}
Value SemBuilder::srem(Value x, Value y) {
  return arith::RemSIOp::create(b, loc, x, safeDivisor(*this, y));
}
Value SemBuilder::zext(unsigned w, Value a) {
  unsigned aw = widthOf(a);
  if (aw == w)
    return a;
  if (aw > w)
    return trunc(w, a);
  return arith::ExtUIOp::create(b, loc, b.getIntegerType(w), a);
}
Value SemBuilder::sext(unsigned w, Value a) {
  unsigned aw = widthOf(a);
  if (aw == w)
    return a;
  if (aw > w)
    return trunc(w, a);
  return arith::ExtSIOp::create(b, loc, b.getIntegerType(w), a);
}
Value SemBuilder::trunc(unsigned w, Value a) {
  unsigned aw = widthOf(a);
  if (aw == w)
    return a;
  if (aw < w)
    return zext(w, a);
  return mach::SliceOp::create(b, loc, b.getIntegerType(w), a, 0);
}
Value SemBuilder::resize(unsigned i, Value a) { return zext(opWidth(i), a); }
Value SemBuilder::zextto(unsigned i, Value a) { return zext(opWidth(i), a); }
Value SemBuilder::sextto(unsigned i, Value a) { return sext(opWidth(i), a); }
Value SemBuilder::slice(Value a, unsigned off, unsigned w) {
  if (off == 0 && widthOf(a) == w)
    return a;
  return mach::SliceOp::create(b, loc, b.getIntegerType(w), a, off);
}
Value SemBuilder::concat(Value hi, Value lo) {
  return concatParts({lo, hi});
}
Value SemBuilder::concatParts(ArrayRef<Value> parts) {
  if (parts.size() == 1)
    return parts[0];
  unsigned w = 0;
  for (Value p : parts)
    w += widthOf(p);
  return mach::ConcatOp::create(b, loc, b.getIntegerType(w), parts);
}
Value SemBuilder::select(Value c, Value x, Value y) {
  return arith::SelectOp::create(b, loc, c, x, y);
}
Value SemBuilder::eq(Value x, Value y) {
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, x, y);
}
Value SemBuilder::ne(Value x, Value y) {
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne, x, y);
}
Value SemBuilder::ult(Value x, Value y) {
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, x, y);
}
Value SemBuilder::slt(Value x, Value y) {
  return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, x, y);
}
Value SemBuilder::bswap(Value a) {
  unsigned w = widthOf(a);
  Value r = cst(0, a);
  for (unsigned i = 0; i < w / 8; ++i)
    r = mach::InsertOp::create(b, loc, a.getType(), slice(a, 8 * i, 8), r,
                               w - 8 * (i + 1));
  return r;
}
Value SemBuilder::lanes(unsigned lw, Value a, LaneFn1 fn) {
  unsigned w = widthOf(a);
  SmallVector<Value> parts;
  for (unsigned off = 0; off < w; off += lw)
    parts.push_back(fn(slice(a, off, lw)));
  return concatParts(parts);
}
Value SemBuilder::lanes(unsigned lw, Value a, Value b2, LaneFn2 fn) {
  if (widthOf(a) != widthOf(b2)) {
    fail("lanes: operand widths differ");
    return a;
  }
  unsigned w = widthOf(a);
  SmallVector<Value> parts;
  for (unsigned off = 0; off < w; off += lw)
    parts.push_back(fn(slice(a, off, lw), slice(b2, off, lw)));
  return concatParts(parts);
}
Value SemBuilder::hadd(unsigned lw, Value a) {
  Value r = slice(a, 0, lw);
  for (unsigned off = lw; off < widthOf(a); off += lw)
    r = add(r, slice(a, off, lw));
  return r;
}
static std::optional<uint64_t> constValue(Value v) {
  APInt c;
  if (!matchPattern(v, m_ConstantInt(&c)))
    return std::nullopt;
  return c.getZExtValue();
}
Value SemBuilder::shuffle(unsigned lw, Value src, Value imm) {
  auto sel = constValue(imm);
  if (!sel) {
    fail("shuffle needs a constant selector");
    return src;
  }
  unsigned n = widthOf(src) / lw;
  unsigned bits = llvm::Log2_32(n);
  SmallVector<Value> parts;
  for (unsigned i = 0; i < n; ++i)
    parts.push_back(slice(src, lw * ((*sel >> (bits * i)) & (n - 1)), lw));
  return concatParts(parts);
}
Value SemBuilder::insertLane(unsigned lw, Value dst, Value v, Value imm) {
  auto sel = constValue(imm);
  if (!sel) {
    fail("insertLane needs a constant index");
    return dst;
  }
  unsigned n = widthOf(dst) / lw;
  SmallVector<Value> parts;
  for (unsigned i = 0; i < n; ++i)
    parts.push_back(i == *sel % n ? trunc(lw, v) : slice(dst, lw * i, lw));
  return concatParts(parts);
}
Value SemBuilder::blend(unsigned lw, Value a, Value b2, Value imm) {
  auto sel = constValue(imm);
  if (!sel) {
    fail("blend needs a constant selector");
    return a;
  }
  SmallVector<Value> parts;
  for (unsigned i = 0; i < widthOf(a) / lw; ++i)
    parts.push_back(slice((*sel >> i) & 1 ? b2 : a, lw * i, lw));
  return concatParts(parts);
}
Value SemBuilder::ctlz(Value a) {
  return math::CountLeadingZerosOp::create(b, loc, a);
}
Value SemBuilder::cttz(Value a) {
  return math::CountTrailingZerosOp::create(b, loc, a);
}
Value SemBuilder::ctpop(Value a) { return math::CtPopOp::create(b, loc, a); }
Value SemBuilder::ssat(unsigned w, Value a) {
  unsigned aw = widthOf(a);
  Value lo = cst(APInt::getSignedMinValue(w).sext(aw).getSExtValue(), aw);
  Value hi = cst(APInt::getSignedMaxValue(w).sext(aw).getSExtValue(), aw);
  return trunc(w, smin(smax(a, lo), hi));
}
Value SemBuilder::usat(unsigned w, Value a) {
  unsigned aw = widthOf(a);
  Value hi = cst(int64_t(APInt::getMaxValue(w).getZExtValue()), aw);
  return trunc(w, smin(smax(a, cst(0, aw)), hi));
}

//===--- Floating point ------------------------------------------------===//

static FloatType floatOf(MLIRContext *ctx, unsigned w) {
  return w == 32 ? FloatType(Float32Type::get(ctx))
                 : FloatType(Float64Type::get(ctx));
}
Value SemBuilder::farith(FArith k, Value a, Value b2) {
  unsigned w = widthOf(a);
  if ((w != 32 && w != 64) || widthOf(b2) != w) {
    fail("float operands must be 32 or 64 bits");
    return a;
  }
  Type ft = floatOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value y = arith::BitcastOp::create(b, loc, ft, b2);
  Value r;
  switch (k) {
  case FArith::Add: r = arith::AddFOp::create(b, loc, x, y); break;
  case FArith::Sub: r = arith::SubFOp::create(b, loc, x, y); break;
  case FArith::Mul: r = arith::MulFOp::create(b, loc, x, y); break;
  case FArith::Div: r = arith::DivFOp::create(b, loc, x, y); break;
  case FArith::Min:
  case FArith::Max: {
    // Select on the original bits: x86 returns the second operand on
    // NaN and on +0/-0, without quieting.
    auto pred = k == FArith::Min ? arith::CmpFPredicate::OLT
                                 : arith::CmpFPredicate::OGT;
    Value c = arith::CmpFOp::create(b, loc, pred, x, y);
    return select(c, a, b2);
  }
  }
  return arith::BitcastOp::create(b, loc, a.getType(), r);
}
Value SemBuilder::fsqrt(Value a) {
  unsigned w = widthOf(a);
  if (w != 32 && w != 64) {
    fail("float operands must be 32 or 64 bits");
    return a;
  }
  Value x = arith::BitcastOp::create(b, loc, floatOf(b.getContext(), w), a);
  Value r = math::SqrtOp::create(b, loc, x);
  return arith::BitcastOp::create(b, loc, a.getType(), r);
}
Value SemBuilder::fround(Value a) {
  unsigned w = widthOf(a);
  if (w != 32 && w != 64) {
    fail("float operands must be 32 or 64 bits");
    return a;
  }
  Value x = arith::BitcastOp::create(b, loc, floatOf(b.getContext(), w), a);
  Value r = math::RoundEvenOp::create(b, loc, x);
  return arith::BitcastOp::create(b, loc, a.getType(), r);
}
Value SemBuilder::fcmpMask(Value imm, Value a, Value b2) {
  auto sel = constValue(imm);
  unsigned w = widthOf(a);
  if (!sel || (w != 32 && w != 64) || widthOf(b2) != w) {
    fail("fcmpMask needs a constant predicate and 32/64-bit operands");
    return a;
  }
  using P = arith::CmpFPredicate;
  static const P preds[] = {P::OEQ, P::OLT, P::OLE, P::UNO,
                            P::UNE, P::UGE, P::UGT, P::ORD};
  Type ft = floatOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value y = arith::BitcastOp::create(b, loc, ft, b2);
  Value c = arith::CmpFOp::create(b, loc, preds[*sel & 7], x, y);
  return sext(w, c);
}
void SemBuilder::fcmpFlags(Value a, Value b2) {
  unsigned w = widthOf(a);
  if ((w != 32 && w != 64) || widthOf(b2) != w)
    return fail("float operands must be 32 or 64 bits");
  Type ft = floatOf(b.getContext(), w);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  Value y = arith::BitcastOp::create(b, loc, ft, b2);
  auto cmp = [&](arith::CmpFPredicate p) -> Value {
    return arith::CmpFOp::create(b, loc, p, x, y);
  };
  // unordered: ZF=PF=CF=1; less: CF=1; equal: ZF=1; greater: all 0.
  setFlag(FlagKind::zf, cmp(arith::CmpFPredicate::UEQ));
  setFlag(FlagKind::pf, cmp(arith::CmpFPredicate::UNO));
  setFlag(FlagKind::cf, cmp(arith::CmpFPredicate::ULT));
  setFlag(FlagKind::of, cst(0, 1));
  setFlag(FlagKind::sf, cst(0, 1));
  setFlag(FlagKind::af, cst(0, 1));
}
Value SemBuilder::sitofp(unsigned fw, Value a) {
  Type ft = floatOf(b.getContext(), fw);
  Value f = arith::SIToFPOp::create(b, loc, ft, a);
  return arith::BitcastOp::create(b, loc, b.getIntegerType(fw), f);
}
Value SemBuilder::fptosi(unsigned w, Value a) {
  unsigned fw = widthOf(a);
  if (fw != 32 && fw != 64) {
    fail("float operands must be 32 or 64 bits");
    return cst(0, w);
  }
  FloatType ft = floatOf(b.getContext(), fw);
  Value x = arith::BitcastOp::create(b, loc, ft, a);
  // In range iff -2^(w-1) - 1 < x < 2^(w-1). Where -2^(w-1) - 1 is not
  // representable, no float lies strictly between it and -2^(w-1).
  auto fconst = [&](const APInt &v, bool isSigned) {
    APFloat f(ft.getFloatSemantics());
    auto st = f.convertFromAPInt(v, isSigned, APFloat::rmNearestTiesToEven);
    return std::make_pair(f, st == APFloat::opOK);
  };
  APInt minInt = APInt::getSignedMinValue(w).sext(w + 1);
  auto [hi, hiOk] = fconst(APInt::getOneBitSet(w + 1, w - 1), false);
  auto [loM1, exact] = fconst(minInt - 1, true);
  (void)hiOk;
  Value hiC = arith::ConstantOp::create(b, loc, ft, b.getFloatAttr(ft, hi));
  Value inRange = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLT, x,
                                        hiC);
  Value lowOk;
  if (exact) {
    Value c = arith::ConstantOp::create(b, loc, ft, b.getFloatAttr(ft, loM1));
    lowOk = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, x, c);
  } else {
    auto [lo, loOk] = fconst(minInt, true);
    (void)loOk;
    Value c = arith::ConstantOp::create(b, loc, ft, b.getFloatAttr(ft, lo));
    lowOk = arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGE, x, c);
  }
  inRange = and_(inRange, lowOk);
  // Keep fptosi's input in range so the conversion itself is defined.
  Value zero = arith::ConstantOp::create(b, loc, ft, b.getFloatAttr(ft, 0.0));
  Value safe = arith::SelectOp::create(b, loc, inRange, x, zero);
  Value r = arith::FPToSIOp::create(b, loc, b.getIntegerType(w), safe);
  return select(inRange, r, cst(APInt::getSignedMinValue(w).getSExtValue(), w));
}
Value SemBuilder::fpconv(unsigned fw, Value a) {
  unsigned w = widthOf(a);
  MLIRContext *ctx = b.getContext();
  Value x = arith::BitcastOp::create(b, loc, floatOf(ctx, w), a);
  Value r;
  if (fw > w)
    r = arith::ExtFOp::create(b, loc, floatOf(ctx, fw), x);
  else if (fw < w)
    r = arith::TruncFOp::create(b, loc, floatOf(ctx, fw), x);
  else
    return a;
  return arith::BitcastOp::create(b, loc, b.getIntegerType(fw), r);
}

Value SemBuilder::insertBits(Value v, Value into, unsigned off) {
  return mach::InsertOp::create(b, loc, into.getType(), v, into, off);
}

Value SemBuilder::bit(Value a, Value index) {
  unsigned w = widthOf(a);
  Value i = and_(zext(w, trunc(std::min(w, widthOf(index)), index)),
                 cst(w - 1, w));
  Value s = arith::ShRUIOp::create(b, loc, a, i);
  return trunc(1, s);
}
Value SemBuilder::bitmask(Value like, Value index) {
  unsigned w = widthOf(like);
  Value i = and_(zext(w, trunc(std::min(w, widthOf(index)), index)),
                 cst(w - 1, w));
  return arith::ShLIOp::create(b, loc, cst(1, w), i);
}

//===----------------------------------------------------------------------===//
// Memory and control
//===----------------------------------------------------------------------===//

Value SemBuilder::load(unsigned w, Value a) {
  return mach::LoadOp::create(b, loc, b.getIntegerType(w), next.mem, a);
}
void SemBuilder::store(Value a, Value v) {
  next.mem = mach::StoreOp::create(b, loc, next.mem.getType(), v, next.mem, a);
}
void SemBuilder::push(Value v) {
  Value sp = sub(next.gpr[unsigned(Reg::RSP)], cst(widthOf(v) / 8, 64));
  store(sp, v);
  next.gpr[unsigned(Reg::RSP)] = sp;
}
Value SemBuilder::pop(unsigned opIdx) {
  unsigned w = opWidth(opIdx);
  Value sp = next.gpr[unsigned(Reg::RSP)];
  Value v = load(w, sp);
  next.gpr[unsigned(Reg::RSP)] = add(sp, cst(w / 8, 64));
  return v;
}
void SemBuilder::jump(Value target) {
  term.kind = Terminator::Jump;
  term.target = target;
}
void SemBuilder::branch(Value c, Value target) {
  term.kind = Terminator::Branch;
  term.cond = c;
  term.target = target;
}
void SemBuilder::call(Value target) {
  push(nextPc());
  pendingCall = target;
}
void SemBuilder::ret(Value extra) {
  Value sp = add(next.gpr[unsigned(Reg::RSP)], cst(8, 64));
  if (extra)
    sp = add(sp, zext(64, extra));
  next.gpr[unsigned(Reg::RSP)] = sp;
  term.kind = Terminator::Return;
}
void SemBuilder::trap() { term.kind = Terminator::Trap; }

namespace kraftwerk::x86 {
Value SemBuilder::cpuid(Value a, Value c) {
  return mach::OpaqueOp::create(b, loc, b.getIntegerType(128), "cpuid",
                                mlir::ValueRange{a, c});
}
Value SemBuilder::xgetbv(Value c) {
  return mach::OpaqueOp::create(b, loc, b.getIntegerType(64), "xgetbv",
                                mlir::ValueRange{c});
}
Value SemBuilder::rdtsc() {
  return mach::OpaqueOp::create(b, loc, b.getIntegerType(64), "rdtsc",
                                mlir::ValueRange{});
}
} // namespace kraftwerk::x86
