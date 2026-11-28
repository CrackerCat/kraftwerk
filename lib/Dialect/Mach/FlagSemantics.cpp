#include "kraftwerk/Dialect/Mach/FlagSemantics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"

using namespace mlir;
using llvm::APInt;

namespace kraftwerk::mach {

unsigned flagOpArity(FlagOp kind) {
  switch (kind) {
  case FlagOp::add:
  case FlagOp::sub:
  case FlagOp::shl:
  case FlagOp::shr:
  case FlagOp::sar:
  case FlagOp::rol:
  case FlagOp::ror:
  case FlagOp::umul:
  case FlagOp::smul:
    return 2;
  case FlagOp::adc:
  case FlagOp::sbb:
    return 3;
  case FlagOp::logic:
  case FlagOp::inc:
  case FlagOp::dec:
  case FlagOp::neg:
    return 1;
  }
  llvm_unreachable("unknown FlagOp");
}

bool isFlagDefined(FlagKind flag, FlagOp kind) {
  if (kind == FlagOp::logic && flag == FlagKind::af)
    return false;
  if ((kind == FlagOp::inc || kind == FlagOp::dec) && flag == FlagKind::cf)
    return false;
  switch (kind) {
  case FlagOp::shl:
  case FlagOp::shr:
  case FlagOp::sar:
    return flag != FlagKind::af;
  case FlagOp::rol:
  case FlagOp::ror:
  case FlagOp::umul:
  case FlagOp::smul:
    return flag == FlagKind::cf || flag == FlagKind::of;
  default:
    return true;
  }
}

//===----------------------------------------------------------------------===//
// Constant evaluation
//===----------------------------------------------------------------------===//

static bool parityEven(const APInt &r) {
  return (r.getLoBits(8).popcount() & 1) == 0;
}

bool evalFlag(FlagKind flag, FlagOp kind, ArrayRef<APInt> args) {
  assert(args.size() == flagOpArity(kind) && "bad arity");
  assert(isFlagDefined(flag, kind) && "undefined flag");
  const APInt &a = args[0];
  unsigned w = a.getBitWidth();
  APInt zero = APInt::getZero(w);
  APInt b = args.size() > 1 ? args[1] : zero;
  APInt c = args.size() > 2 ? args[2].zext(w) : zero;

  APInt r;
  switch (kind) {
  case FlagOp::add: r = a + b; break;
  case FlagOp::adc: r = a + b + c; break;
  case FlagOp::sub: r = a - b; break;
  case FlagOp::sbb: r = a - b - c; break;
  case FlagOp::logic: r = a; break;
  case FlagOp::inc: r = a + 1; break;
  case FlagOp::dec: r = a - 1; break;
  case FlagOp::neg: r = zero - a; break;
  case FlagOp::shl: r = b.uge(w) ? zero : a.shl(b); break;
  case FlagOp::shr: r = b.uge(w) ? zero : a.lshr(b); break;
  case FlagOp::sar: r = a.ashr(b.uge(w) ? w - 1 : b.getZExtValue()); break;
  case FlagOp::rol: r = a.rotl(b.urem(w)); break;
  case FlagOp::ror: r = a.rotr(b.urem(w)); break;
  case FlagOp::umul: {
    bool ov;
    r = a.umul_ov(b, ov);
    if (flag == FlagKind::cf || flag == FlagKind::of)
      return ov;
    llvm_unreachable("undefined flag");
  }
  case FlagOp::smul: {
    bool ov;
    r = a.smul_ov(b, ov);
    if (flag == FlagKind::cf || flag == FlagKind::of)
      return ov;
    llvm_unreachable("undefined flag");
  }
  }
  // Shift CF/OF use (count - 1) masked to the width, matching the arith form.
  APInt cm1 = (b - 1) & APInt(w, w - 1);

  switch (flag) {
  case FlagKind::zf:
    return r.isZero();
  case FlagKind::sf:
    return r.isNegative();
  case FlagKind::pf:
    return parityEven(r);
  case FlagKind::af:
    switch (kind) {
    case FlagOp::inc: return r.getLoBits(4).isZero();
    case FlagOp::dec: return a.getLoBits(4).isZero();
    case FlagOp::neg: return !a.getLoBits(4).isZero();
    default: return (a ^ b ^ r)[4];
    }
  case FlagKind::cf:
    switch (kind) {
    case FlagOp::add: return r.ult(a);
    case FlagOp::adc: {
      APInt s = a + b;
      return s.ult(a) || r.ult(s);
    }
    case FlagOp::sub: return a.ult(b);
    case FlagOp::sbb: return a.ult(b) || (!c.isZero() && a == b);
    case FlagOp::logic: return false;
    case FlagOp::neg: return !a.isZero();
    // Counts beyond the width (8/16-bit operands) shift everything out.
    case FlagOp::shl: return b.ule(w) && a.shl(cm1).isNegative();
    case FlagOp::shr: return b.ule(w) && a.lshr(cm1)[0];
    case FlagOp::sar: return b.ugt(w) ? a.isNegative() : a.ashr(cm1)[0];
    case FlagOp::rol: return r[0];
    case FlagOp::ror: return r.isNegative();
    default: llvm_unreachable("undefined flag");
    }
  case FlagKind::of:
    switch (kind) {
    case FlagOp::add:
    case FlagOp::adc: return ((a ^ r) & (b ^ r)).isNegative();
    case FlagOp::sub:
    case FlagOp::sbb: return ((a ^ b) & (a ^ r)).isNegative();
    case FlagOp::logic: return false;
    case FlagOp::inc: return r.isMinSignedValue();
    case FlagOp::dec: return a.isMinSignedValue();
    case FlagOp::neg: return a.isMinSignedValue();
    case FlagOp::shl: return r.isNegative() != a.shl(cm1).isNegative();
    case FlagOp::shr: return a.isNegative();
    case FlagOp::sar: return false;
    case FlagOp::rol: return r.isNegative() != r[0];
    case FlagOp::ror: return r.isNegative() != r[w - 2];
    default: llvm_unreachable("handled above");
    }
  }
  llvm_unreachable("unknown flag");
}

//===----------------------------------------------------------------------===//
// arith expansion
//===----------------------------------------------------------------------===//

namespace {
struct FlagBuilder {
  OpBuilder &b;
  Location loc;
  Type ty;

  Value cst(const APInt &v) {
    return arith::ConstantOp::create(b, loc, ty, b.getIntegerAttr(ty, v));
  }
  Value cst(int64_t v) {
    return arith::ConstantOp::create(b, loc, ty, b.getIntegerAttr(ty, v));
  }
  Value i1(bool v) {
    return arith::ConstantOp::create(b, loc, b.getI1Type(),
                                     b.getBoolAttr(v));
  }
  Value add(Value x, Value y) { return arith::AddIOp::create(b, loc, x, y); }
  Value sub(Value x, Value y) { return arith::SubIOp::create(b, loc, x, y); }
  Value andi(Value x, Value y) { return arith::AndIOp::create(b, loc, x, y); }
  Value ori(Value x, Value y) { return arith::OrIOp::create(b, loc, x, y); }
  Value xori(Value x, Value y) { return arith::XOrIOp::create(b, loc, x, y); }
  Value cmp(arith::CmpIPredicate p, Value x, Value y) {
    return arith::CmpIOp::create(b, loc, p, x, y);
  }
  Value isZero(Value x) { return cmp(arith::CmpIPredicate::eq, x, cst(0)); }
  Value notZero(Value x) { return cmp(arith::CmpIPredicate::ne, x, cst(0)); }
  Value msb(Value x) { return cmp(arith::CmpIPredicate::slt, x, cst(0)); }
  Value bit(Value x, unsigned i) {
    return notZero(andi(x, cst(APInt::getOneBitSet(width(), i))));
  }
  unsigned width() { return cast<IntegerType>(ty).getWidth(); }
  Value shl(Value x, Value y) { return arith::ShLIOp::create(b, loc, x, y); }
  Value shru(Value x, Value y) { return arith::ShRUIOp::create(b, loc, x, y); }
  Value shrs(Value x, Value y) { return arith::ShRSIOp::create(b, loc, x, y); }
  Value select(Value c, Value x, Value y) {
    return arith::SelectOp::create(b, loc, c, x, y);
  }
  Value xorb(Value x, Value y) { return arith::XOrIOp::create(b, loc, x, y); }
  Value low4(Value x) { return andi(x, cst(0xf)); }
  Value isMin(Value x) {
    unsigned w = cast<IntegerType>(ty).getWidth();
    return cmp(arith::CmpIPredicate::eq, x, cst(APInt::getSignedMinValue(w)));
  }
  Value parityEven(Value r) {
    Type i8 = b.getI8Type();
    Value t = arith::TruncIOp::create(b, loc, i8, r);
    auto c8 = [&](int64_t v) {
      return arith::ConstantOp::create(b, loc, i8, b.getIntegerAttr(i8, v));
    };
    for (int s : {4, 2, 1})
      t = xori(t, arith::ShRUIOp::create(b, loc, t, c8(s)));
    Value bit = andi(t, c8(1));
    return cmp(arith::CmpIPredicate::eq, bit, c8(0));
  }
};
} // namespace

Value buildFlag(OpBuilder &b, Location loc, FlagKind flag, FlagOp kind,
                ValueRange args) {
  assert(args.size() == flagOpArity(kind) && "bad arity");
  assert(isFlagDefined(flag, kind) && "undefined flag");
  Value a = args[0];
  FlagBuilder fb{b, loc, a.getType()};
  Value bv = args.size() > 1 ? args[1] : Value();
  Value c1 = args.size() > 2 ? args[2] : Value();
  Value c = c1 ? Value(arith::ExtUIOp::create(b, loc, fb.ty, c1)) : Value();

  Value r;
  switch (kind) {
  case FlagOp::add: r = fb.add(a, bv); break;
  case FlagOp::adc: r = fb.add(fb.add(a, bv), c); break;
  case FlagOp::sub: r = fb.sub(a, bv); break;
  case FlagOp::sbb: r = fb.sub(fb.sub(a, bv), c); break;
  case FlagOp::logic: r = a; break;
  case FlagOp::inc: r = fb.add(a, fb.cst(1)); break;
  case FlagOp::dec: r = fb.sub(a, fb.cst(1)); break;
  case FlagOp::neg: r = fb.sub(fb.cst(0), a); break;
  case FlagOp::shl:
  case FlagOp::shr:
  case FlagOp::sar: {
    // arith shifts by >= width are poison; clamp explicitly.
    unsigned w = fb.width();
    Value big = fb.cmp(arith::CmpIPredicate::uge, bv, fb.cst(w));
    Value safe = fb.select(big, fb.cst(w - 1), bv);
    if (kind == FlagOp::sar) {
      r = fb.shrs(a, safe);
    } else {
      Value s = kind == FlagOp::shl ? fb.shl(a, safe) : fb.shru(a, safe);
      r = fb.select(big, fb.cst(0), s);
    }
    break;
  }
  case FlagOp::rol:
  case FlagOp::ror: {
    unsigned w = fb.width();
    Value n = arith::RemUIOp::create(b, loc, bv, fb.cst(w));
    Value inv = arith::RemUIOp::create(b, loc, fb.sub(fb.cst(w), n),
                                       fb.cst(w));
    Value l = kind == FlagOp::rol ? n : inv;
    Value rr = kind == FlagOp::rol ? inv : n;
    r = fb.ori(fb.shl(a, l), fb.shru(a, rr));
    break;
  }
  case FlagOp::umul:
  case FlagOp::smul: {
    if (kind == FlagOp::umul) {
      auto m = arith::MulUIExtendedOp::create(b, loc, a, bv);
      return fb.notZero(m.getHigh());
    }
    auto m = arith::MulSIExtendedOp::create(b, loc, a, bv);
    Value signFill = fb.shrs(m.getLow(), fb.cst(fb.width() - 1));
    return fb.cmp(arith::CmpIPredicate::ne, m.getHigh(), signFill);
  }
  }

  // Shift CF/OF use (count - 1) masked to the width.
  auto cm1 = [&] {
    return fb.andi(fb.sub(bv, fb.cst(1)), fb.cst(fb.width() - 1));
  };

  using P = arith::CmpIPredicate;
  switch (flag) {
  case FlagKind::zf:
    return fb.isZero(r);
  case FlagKind::sf:
    return fb.msb(r);
  case FlagKind::pf:
    return fb.parityEven(r);
  case FlagKind::af:
    switch (kind) {
    case FlagOp::inc: return fb.isZero(fb.low4(r));
    case FlagOp::dec: return fb.isZero(fb.low4(a));
    case FlagOp::neg: return fb.notZero(fb.low4(a));
    default:
      return fb.notZero(fb.andi(fb.xori(fb.xori(a, bv), r), fb.cst(0x10)));
    }
  case FlagKind::cf:
    switch (kind) {
    case FlagOp::add: return fb.cmp(P::ult, r, a);
    case FlagOp::adc: {
      Value s = fb.add(a, bv);
      return fb.ori(fb.cmp(P::ult, s, a), fb.cmp(P::ult, r, s));
    }
    case FlagOp::sub: return fb.cmp(P::ult, a, bv);
    case FlagOp::sbb:
      return fb.ori(fb.cmp(P::ult, a, bv),
                    fb.andi(c1, fb.cmp(P::eq, a, bv)));
    case FlagOp::logic: return fb.i1(false);
    case FlagOp::neg: return fb.notZero(a);
    // Counts beyond the width (8/16-bit operands) shift everything out.
    case FlagOp::shl:
    case FlagOp::shr:
    case FlagOp::sar: {
      Value beyond = fb.cmp(P::ugt, bv, fb.cst(fb.width()));
      Value in = kind == FlagOp::shl   ? fb.msb(fb.shl(a, cm1()))
                 : kind == FlagOp::shr ? fb.bit(fb.shru(a, cm1()), 0)
                                       : fb.bit(fb.shrs(a, cm1()), 0);
      Value out = kind == FlagOp::sar ? fb.msb(a) : fb.i1(false);
      return fb.select(beyond, out, in);
    }
    case FlagOp::rol: return fb.bit(r, 0);
    case FlagOp::ror: return fb.msb(r);
    default: llvm_unreachable("undefined flag");
    }
  case FlagKind::of:
    switch (kind) {
    case FlagOp::add:
    case FlagOp::adc: return fb.msb(fb.andi(fb.xori(a, r), fb.xori(bv, r)));
    case FlagOp::sub:
    case FlagOp::sbb: return fb.msb(fb.andi(fb.xori(a, bv), fb.xori(a, r)));
    case FlagOp::logic: return fb.i1(false);
    case FlagOp::inc: return fb.isMin(r);
    case FlagOp::dec:
    case FlagOp::neg: return fb.isMin(a);
    case FlagOp::shl: return fb.xorb(fb.msb(r), fb.msb(fb.shl(a, cm1())));
    case FlagOp::shr: return fb.msb(a);
    case FlagOp::sar: return fb.i1(false);
    case FlagOp::rol: return fb.xorb(fb.msb(r), fb.bit(r, 0));
    case FlagOp::ror: return fb.xorb(fb.msb(r), fb.bit(r, fb.width() - 2));
    default: llvm_unreachable("handled above");
    }
  }
  llvm_unreachable("unknown flag");
}

} // namespace kraftwerk::mach
