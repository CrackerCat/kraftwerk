#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Dialect/Mach/FlagSemantics.h"
#include "kraftwerk/Dialect/Mach/MachOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace kraftwerk {
#define GEN_PASS_DEF_MACHEXPAND
#include "kraftwerk/Conversion/Passes.h.inc"
} // namespace kraftwerk

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::mach;

namespace {

Value intConst(OpBuilder &b, Location loc, Type t, const APInt &v) {
  return arith::ConstantOp::create(b, loc, t, b.getIntegerAttr(t, v));
}

struct ExpandSlice : OpRewritePattern<SliceOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(SliceOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value v = op.getInput();
    Type inTy = v.getType();
    unsigned w = cast<IntegerType>(inTy).getWidth();
    if (op.getOffset() != 0)
      v = arith::ShRUIOp::create(rewriter, loc, v,
                                 intConst(rewriter, loc, inTy,
                                          APInt(w, op.getOffset())));
    if (v.getType() != op.getType())
      v = arith::TruncIOp::create(rewriter, loc, op.getType(), v);
    rewriter.replaceOp(op, v);
    return success();
  }
};

struct ExpandInsert : OpRewritePattern<InsertOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(InsertOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type ty = op.getType();
    unsigned w = cast<IntegerType>(ty).getWidth();
    unsigned vw = cast<IntegerType>(op.getValue().getType()).getWidth();
    unsigned off = op.getOffset();
    if (vw == w) {
      rewriter.replaceOp(op, op.getValue());
      return success();
    }
    // dest & ~(ones(vw) << off) | (zext(value) << off)
    APInt keep = ~APInt::getBitsSet(w, off, off + vw);
    Value kept = arith::AndIOp::create(rewriter, loc, op.getDest(),
                                       intConst(rewriter, loc, ty, keep));
    Value v = arith::ExtUIOp::create(rewriter, loc, ty, op.getValue());
    if (off != 0)
      v = arith::ShLIOp::create(rewriter, loc, v,
                                intConst(rewriter, loc, ty, APInt(w, off)));
    rewriter.replaceOpWithNewOp<arith::OrIOp>(op, kept, v);
    return success();
  }
};

struct ExpandConcat : OpRewritePattern<ConcatOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(ConcatOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type ty = op.getType();
    unsigned w = cast<IntegerType>(ty).getWidth();
    Value r;
    unsigned off = 0;
    for (Value part : op.getParts()) {
      Value v = part.getType() == ty
                    ? part
                    : arith::ExtUIOp::create(rewriter, loc, ty, part).getResult();
      if (off != 0)
        v = arith::ShLIOp::create(rewriter, loc, v,
                                  intConst(rewriter, loc, ty, APInt(w, off)));
      r = r ? arith::OrIOp::create(rewriter, loc, r, v).getResult() : v;
      off += cast<IntegerType>(part.getType()).getWidth();
    }
    rewriter.replaceOp(op, r);
    return success();
  }
};

struct ExpandFlag : OpRewritePattern<FlagOpOp> {
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(FlagOpOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOp(op, buildFlag(rewriter, op.getLoc(), op.getFlag(),
                                     op.getKind(), op.getArgs()));
    return success();
  }
};

struct MachExpandPass : kraftwerk::impl::MachExpandBase<MachExpandPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    populateMachExpandPatterns(patterns);
    // Expansion only; folding would re-run the mach folders we are removing.
    GreedyRewriteConfig config;
    config.enableFolding(false);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config)))
      signalPassFailure();
  }
};

} // namespace

void kraftwerk::populateMachExpandPatterns(RewritePatternSet &patterns) {
  patterns.add<ExpandSlice, ExpandInsert, ExpandConcat, ExpandFlag>(patterns.getContext());
}
