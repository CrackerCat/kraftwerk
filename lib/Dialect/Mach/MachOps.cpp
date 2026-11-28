#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Dialect/Mach/FlagSemantics.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"

using namespace mlir;
using namespace kraftwerk::mach;

#include "kraftwerk/Dialect/Mach/MachEnums.cpp.inc"

#define GET_OP_CLASSES
#include "kraftwerk/Dialect/Mach/MachOps.cpp.inc"

static unsigned widthOf(Type t) { return cast<IntegerType>(t).getWidth(); }

//===----------------------------------------------------------------------===//
// SliceOp
//===----------------------------------------------------------------------===//

LogicalResult SliceOp::verify() {
  uint64_t in = widthOf(getInput().getType());
  uint64_t out = widthOf(getType());
  if (uint64_t(getOffset()) + out > in)
    return emitOpError("bit range [")
           << getOffset() << ", " << getOffset() + out
           << ") exceeds input width " << in;
  return success();
}

OpFoldResult SliceOp::fold(FoldAdaptor adaptor) {
  unsigned off = getOffset();
  unsigned width = widthOf(getType());
  Value input = getInput();

  // Full-width slice is the input itself.
  if (input.getType() == getType())
    return input;

  if (auto c = dyn_cast_if_present<IntegerAttr>(adaptor.getInput()))
    return IntegerAttr::get(getType(), c.getValue().extractBits(width, off));

  // slice(slice(x, o1), o2) -> slice(x, o1 + o2)
  if (auto inner = input.getDefiningOp<SliceOp>()) {
    getInputMutable().assign(inner.getInput());
    setOffset(off + inner.getOffset());
    return getResult();
  }

  // Slices of an insert: read the inserted value or the untouched base.
  if (auto ins = input.getDefiningOp<InsertOp>()) {
    unsigned io = ins.getOffset();
    unsigned iw = widthOf(ins.getValue().getType());
    if (off >= io && off + width <= io + iw) {
      if (off == io && width == iw)
        return ins.getValue();
      getInputMutable().assign(ins.getValue());
      setOffset(off - io);
      return getResult();
    }
    if (off + width <= io || off >= io + iw) {
      getInputMutable().assign(ins.getDest());
      return getResult();
    }
  }

  // Slices of a concat: read the part that holds the range.
  if (auto cat = input.getDefiningOp<ConcatOp>()) {
    unsigned po = 0;
    for (Value part : cat.getParts()) {
      unsigned pw = widthOf(part.getType());
      if (off >= po && off + width <= po + pw) {
        if (off == po && width == pw)
          return part;
        getInputMutable().assign(part);
        setOffset(off - po);
        return getResult();
      }
      po += pw;
    }
  }

  // Slices of an extension or truncation.
  if (auto ext = input.getDefiningOp<arith::ExtUIOp>()) {
    unsigned sw = widthOf(ext.getIn().getType());
    if (off + width <= sw) {
      if (off == 0 && width == sw)
        return ext.getIn();
      getInputMutable().assign(ext.getIn());
      return getResult();
    }
    if (off >= sw)
      return IntegerAttr::get(getType(), 0);
  }
  // The low bits of a sign extension are the input's.
  if (auto ext = input.getDefiningOp<arith::ExtSIOp>()) {
    unsigned sw = widthOf(ext.getIn().getType());
    if (off + width <= sw) {
      if (off == 0 && width == sw)
        return ext.getIn();
      getInputMutable().assign(ext.getIn());
      return getResult();
    }
  }
  if (auto tr = input.getDefiningOp<arith::TruncIOp>()) {
    getInputMutable().assign(tr.getIn());
    return getResult();
  }
  return {};
}

//===----------------------------------------------------------------------===//
// ConcatOp
//===----------------------------------------------------------------------===//

LogicalResult ConcatOp::verify() {
  uint64_t sum = 0;
  for (Value p : getParts())
    sum += widthOf(p.getType());
  if (getParts().empty() || sum != widthOf(getType()))
    return emitOpError("parts are ")
           << sum << " bits wide, the result " << widthOf(getType());
  return success();
}

OpFoldResult ConcatOp::fold(FoldAdaptor adaptor) {
  if (getParts().size() == 1)
    return getParts()[0];
  // All constant: one constant.
  if (llvm::all_of(adaptor.getParts(), [](Attribute a) {
        return isa_and_present<IntegerAttr>(a);
      })) {
    APInt r(widthOf(getType()), 0);
    unsigned off = 0;
    for (Attribute a : adaptor.getParts()) {
      APInt v = cast<IntegerAttr>(a).getValue();
      r.insertBits(v, off);
      off += v.getBitWidth();
    }
    return IntegerAttr::get(getType(), r);
  }
  // Consecutive slices of one value covering it: the value.
  Value src;
  unsigned off = 0;
  for (Value p : getParts()) {
    auto s = p.getDefiningOp<SliceOp>();
    if (!s || s.getOffset() != off || (src && s.getInput() != src))
      return {};
    src = s.getInput();
    off += widthOf(p.getType());
  }
  if (src && src.getType() == getType())
    return src;
  return {};
}

//===----------------------------------------------------------------------===//
// BitcastOp
//===----------------------------------------------------------------------===//

static uint64_t totalBits(Type t) {
  if (auto v = dyn_cast<VectorType>(t))
    return v.getNumElements() * v.getElementTypeBitWidth();
  if (auto i = dyn_cast<IntegerType>(t))
    return i.getWidth();
  return 0;
}

LogicalResult BitcastOp::verify() {
  uint64_t in = totalBits(getInput().getType());
  uint64_t out = totalBits(getType());
  if (!in || in != out)
    return emitOpError("needs integer or integer-vector types of equal width");
  return success();
}

OpFoldResult BitcastOp::fold(FoldAdaptor) {
  if (getInput().getType() == getType())
    return getInput();
  if (auto inner = getInput().getDefiningOp<BitcastOp>()) {
    if (inner.getInput().getType() == getType())
      return inner.getInput();
    getInputMutable().assign(inner.getInput());
    return getResult();
  }
  return {};
}

//===----------------------------------------------------------------------===//
// InsertOp
//===----------------------------------------------------------------------===//

LogicalResult InsertOp::verify() {
  uint64_t dst = widthOf(getDest().getType());
  uint64_t val = widthOf(getValue().getType());
  if (uint64_t(getOffset()) + val > dst)
    return emitOpError("bit range [")
           << getOffset() << ", " << getOffset() + val
           << ") exceeds destination width " << dst;
  return success();
}

OpFoldResult InsertOp::fold(FoldAdaptor adaptor) {
  unsigned off = getOffset();
  Value value = getValue();
  Value dest = getDest();

  // Full-width insert replaces the destination.
  if (value.getType() == dest.getType())
    return value;

  auto cv = dyn_cast_if_present<IntegerAttr>(adaptor.getValue());
  auto cd = dyn_cast_if_present<IntegerAttr>(adaptor.getDest());
  if (cv && cd) {
    APInt r = cd.getValue();
    r.insertBits(cv.getValue(), off);
    return IntegerAttr::get(getType(), r);
  }

  // insert(slice(x, o) into x[o]) -> x
  if (auto s = value.getDefiningOp<SliceOp>())
    if (s.getInput() == dest && s.getOffset() == off)
      return dest;

  // insert(v into insert(w into x[o])[o]), same width -> insert(v into x[o])
  if (auto inner = dest.getDefiningOp<InsertOp>())
    if (inner.getOffset() == off &&
        inner.getValue().getType() == value.getType()) {
      getDestMutable().assign(inner.getDest());
      return getResult();
    }
  return {};
}

//===----------------------------------------------------------------------===//
// FlagOpOp
//===----------------------------------------------------------------------===//

LogicalResult FlagOpOp::verify() {
  FlagOp kind = getKind();
  auto args = getArgs();
  if (args.size() != flagOpArity(kind))
    return emitOpError("'") << stringifyFlagOp(kind) << "' takes "
                            << flagOpArity(kind) << " operands, got "
                            << args.size();
  if (!isFlagDefined(getFlag(), kind))
    return emitOpError("'") << stringifyFlagOp(kind) << "' does not define "
                            << stringifyFlagKind(getFlag());
  Type ty = args[0].getType();
  if (widthOf(ty) < 8)
    return emitOpError("operands must be at least 8 bits wide");
  if (args.size() > 1 && args[1].getType() != ty)
    return emitOpError("operand types must match");
  if (args.size() > 2 && !args[2].getType().isInteger(1))
    return emitOpError("carry operand must be i1");
  return success();
}

OpFoldResult FlagOpOp::fold(FoldAdaptor adaptor) {
  // CF and OF of a bitwise operation are always clear.
  if (getKind() == FlagOp::logic &&
      (getFlag() == FlagKind::cf || getFlag() == FlagKind::of))
    return IntegerAttr::get(getType(), 0);
  SmallVector<APInt, 3> vals;
  for (Attribute a : adaptor.getArgs()) {
    auto c = dyn_cast_if_present<IntegerAttr>(a);
    if (!c)
      return {};
    vals.push_back(c.getValue());
  }
  bool v = evalFlag(getFlag(), getKind(), vals);
  return IntegerAttr::get(getType(), APInt(1, v));
}

//===----------------------------------------------------------------------===//
// Memory
//===----------------------------------------------------------------------===//

static LogicalResult verifyAccessWidth(Operation *op, Type t) {
  if (widthOf(t) % 8 != 0)
    return op->emitOpError("access width must be a multiple of 8 bits");
  return success();
}

LogicalResult LoadOp::verify() { return verifyAccessWidth(*this, getType()); }

LogicalResult StoreOp::verify() {
  return verifyAccessWidth(*this, getValue().getType());
}

//===----------------------------------------------------------------------===//
// Flag-condition canonicalization
//
// Rewrites flags (and the condition-code combinations of them) whose
// meaning is a plain integer comparison into arith.cmpi. Each rewrite is a
// standard identity of the flag definitions in FlagSemantics.cpp, which
// kraftwerk-flagcheck validates against hardware.
//===----------------------------------------------------------------------===//

namespace {

using arith::CmpIPredicate;

/// Matches `mach.flag <f>, <kind>(...)` and returns it.
FlagOpOp matchFlag(Value v, FlagKind f, FlagOp kind) {
  auto op = v.getDefiningOp<FlagOpOp>();
  if (op && op.getFlag() == f && op.getKind() == kind)
    return op;
  return {};
}

/// zf/cf of sub, zf of inc/dec, zf/sf of logic -> cmpi.
struct FlagToCmp : OpRewritePattern<FlagOpOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(FlagOpOp op,
                                PatternRewriter &rewriter) const override {
    auto args = op.getArgs();
    std::optional<CmpIPredicate> pred;
    Value lhs, rhs;
    if (op.getKind() == FlagOp::sub) {
      lhs = args[0];
      rhs = args[1];
      if (op.getFlag() == FlagKind::zf)
        pred = CmpIPredicate::eq;
      else if (op.getFlag() == FlagKind::cf)
        pred = CmpIPredicate::ult;
    } else if ((op.getKind() == FlagOp::dec || op.getKind() == FlagOp::inc) &&
               op.getFlag() == FlagKind::zf) {
      // dec a sets ZF iff a == 1; inc a iff a == -1.
      lhs = args[0];
      pred = CmpIPredicate::eq;
      rhs = arith::ConstantOp::create(
          rewriter, op.getLoc(), lhs.getType(),
          rewriter.getIntegerAttr(lhs.getType(),
                                  op.getKind() == FlagOp::dec ? 1 : -1));
    } else if (op.getKind() == FlagOp::logic) {
      lhs = args[0];
      if (op.getFlag() == FlagKind::zf)
        pred = CmpIPredicate::eq;
      else if (op.getFlag() == FlagKind::sf)
        pred = CmpIPredicate::slt;
      if (pred)
        rhs = arith::ConstantOp::create(
            rewriter, op.getLoc(), lhs.getType(),
            rewriter.getIntegerAttr(lhs.getType(), 0));
    }
    if (!pred)
      return failure();
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, *pred, lhs, rhs);
    return success();
  }
};

/// sf(sub a,b) ^ of(sub a,b) -> a <s b   (the L condition)
struct SignedLessFromFlags : OpRewritePattern<arith::XOrIOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::XOrIOp op,
                                PatternRewriter &rewriter) const override {
    if (!op.getType().isInteger(1))
      return failure();
    for (auto [x, y] : {std::pair(op.getLhs(), op.getRhs()),
                        std::pair(op.getRhs(), op.getLhs())}) {
      auto sf = matchFlag(x, FlagKind::sf, FlagOp::sub);
      auto of = matchFlag(y, FlagKind::of, FlagOp::sub);
      if (sf && of && sf.getArgs() == of.getArgs()) {
        rewriter.replaceOpWithNewOp<arith::CmpIOp>(
            op, CmpIPredicate::slt, sf.getArgs()[0], sf.getArgs()[1]);
        return success();
      }
    }
    return failure();
  }
};

/// (a <u b) | (a == b) -> a <=u b; same for signed (the BE / LE conditions).
struct OrEqualCmp : OpRewritePattern<arith::OrIOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(arith::OrIOp op,
                                PatternRewriter &rewriter) const override {
    auto l = op.getLhs().getDefiningOp<arith::CmpIOp>();
    auto r = op.getRhs().getDefiningOp<arith::CmpIOp>();
    if (!l || !r || l.getLhs() != r.getLhs() || l.getRhs() != r.getRhs())
      return failure();
    if (r.getPredicate() != CmpIPredicate::eq)
      std::swap(l, r);
    if (r.getPredicate() != CmpIPredicate::eq)
      return failure();
    CmpIPredicate p;
    switch (l.getPredicate()) {
    case CmpIPredicate::ult: p = CmpIPredicate::ule; break;
    case CmpIPredicate::slt: p = CmpIPredicate::sle; break;
    case CmpIPredicate::ugt: p = CmpIPredicate::uge; break;
    case CmpIPredicate::sgt: p = CmpIPredicate::sge; break;
    default: return failure();
    }
    rewriter.replaceOpWithNewOp<arith::CmpIOp>(op, p, l.getLhs(),
                                               l.getRhs());
    return success();
  }
};

} // namespace

void FlagOpOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                           MLIRContext *context) {
  // SignedLessFromFlags must see sf/of before FlagToCmp touches them; it
  // only consumes sf/of, which FlagToCmp never rewrites for sub.
  results.add<FlagToCmp, SignedLessFromFlags, OrEqualCmp>(context);
}
