//===- MachVectorize.cpp - Lane-wise mach.concat to vector ops ------------===//
//
// mach-vectorize rewrites a mach.concat whose parts compute the same
// expression per lane into that expression on vectors (SLP on the lane
// trees the x86 front end builds for SSE instructions):
//
//   %a0 = mach.slice %x[0] : i128 -> i32     %v = mach.bitcast %x : ... to
//   %b0 = mach.slice %y[0] : i128 -> i32          vector<4xi32>
//   %s0 = arith.addi %a0, %b0 : i32      =>  %w = mach.bitcast %y ...
//   ...                                      %s = arith.addi %v, %w
//   %r = mach.concat %s0, ..., %s3           %r = mach.bitcast %s : ... to i128
//
// Lane k of every tree node must be the same operation (same name,
// attributes and result type) as lane 0. Leaves are:
//   - slices of at most two values at lane-aligned offsets: a vector view of
//     the value, or a vector.shuffle of one or two views;
//   - constants: a constant vector;
//   - one value shared by all lanes: vector.broadcast;
//   - mach.undef in every lane.
// Supported operations: arith (except constant, which is a leaf) and the
// elementwise math ops the front end uses. Anything else leaves the concat
// alone; mach-expand turns it into scalar code.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Dialect/Mach/MachOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"

#include <map>

namespace kraftwerk {
#define GEN_PASS_DEF_MACHVECTORIZE
#include "kraftwerk/Conversion/Passes.h.inc"
} // namespace kraftwerk

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::mach;

namespace {

class LaneVectorizer {
public:
  explicit LaneVectorizer(OpBuilder &b) : b(b) {}

  /// The vector whose lane k is `lanes[k]`, or null.
  Value build(ArrayRef<Value> lanes, unsigned depth = 0) {
    std::vector<void *> key;
    for (Value v : lanes)
      key.push_back(v.getAsOpaquePointer());
    auto it = memo.find(key);
    if (it != memo.end())
      return it->second;
    Value r = depth > 64 ? Value() : buildImpl(lanes, depth);
    memo[key] = r;
    return r;
  }

private:
  OpBuilder &b;
  std::map<std::vector<void *>, Value> memo;

  static bool isSupported(Operation *op) {
    if (isa<arith::ConstantOp>(op))
      return false;
    if (op->getDialect() &&
        op->getDialect()->getNamespace() == arith::ArithDialect::getDialectNamespace())
      return true;
    return isa<math::CountLeadingZerosOp, math::CountTrailingZerosOp,
               math::CtPopOp, math::SqrtOp, math::RoundEvenOp>(op);
  }

  Value buildImpl(ArrayRef<Value> lanes, unsigned depth) {
    unsigned n = lanes.size();
    Type t = lanes[0].getType();
    if (!t.isIntOrFloat() ||
        llvm::any_of(lanes, [&](Value v) { return v.getType() != t; }))
      return {};
    auto vecTy = VectorType::get({int64_t(n)}, t);
    Location loc = lanes[0].getLoc();

    // One value in every lane.
    if (llvm::all_equal(lanes))
      return vector::BroadcastOp::create(b, loc, vecTy, lanes[0]);

    // Constants.
    SmallVector<Attribute> consts;
    for (Value v : lanes) {
      Attribute a;
      if (!matchPattern(v, m_Constant(&a)) || !isa<IntegerAttr, FloatAttr>(a))
        break;
      consts.push_back(a);
    }
    if (consts.size() == n)
      return arith::ConstantOp::create(
          b, loc, vecTy, DenseElementsAttr::get(vecTy, consts));

    if (llvm::all_of(lanes, [](Value v) {
          return v.getDefiningOp<UndefOp>() != nullptr;
        }))
      return UndefOp::create(b, loc, vecTy);

    if (Value s = buildShuffle(lanes, vecTy))
      return s;

    // The same operation in every lane.
    Operation *op0 = lanes[0].getDefiningOp();
    if (!op0 || op0->getNumResults() != 1 || op0->getNumRegions() != 0 ||
        !isSupported(op0))
      return {};
    for (Value v : lanes) {
      Operation *op = v.getDefiningOp();
      if (!op || op->getName() != op0->getName() ||
          op->getNumOperands() != op0->getNumOperands() ||
          op->getAttrDictionary() != op0->getAttrDictionary())
        return {};
    }
    SmallVector<Value> operands;
    for (unsigned j = 0; j < op0->getNumOperands(); ++j) {
      SmallVector<Value> col;
      for (Value v : lanes)
        col.push_back(v.getDefiningOp()->getOperand(j));
      Value vj = build(col, depth + 1);
      if (!vj)
        return {};
      operands.push_back(vj);
    }
    OperationState st(loc, op0->getName());
    st.addOperands(operands);
    st.addTypes(vecTy);
    st.addAttributes(op0->getAttrs());
    return b.create(st)->getResult(0);
  }

  /// Lanes that are slices of one or two values at lane-aligned offsets.
  Value buildShuffle(ArrayRef<Value> lanes, VectorType vecTy) {
    auto lt = dyn_cast<IntegerType>(vecTy.getElementType());
    if (!lt)
      return {};
    unsigned w = lt.getWidth();
    SmallVector<Value, 2> srcs;
    SmallVector<int64_t> mask;
    unsigned srcLanes = 0;
    for (Value v : lanes) {
      auto s = v.getDefiningOp<SliceOp>();
      if (!s || s.getOffset() % w)
        return {};
      unsigned sw = cast<IntegerType>(s.getInput().getType()).getWidth();
      if (sw % w || (srcLanes && sw / w != srcLanes))
        return {};
      srcLanes = sw / w;
      auto pos = llvm::find(srcs, s.getInput());
      if (pos == srcs.end()) {
        if (srcs.size() == 2)
          return {};
        srcs.push_back(s.getInput());
        pos = std::prev(srcs.end());
      }
      mask.push_back((pos - srcs.begin()) * srcLanes + s.getOffset() / w);
    }
    Location loc = lanes[0].getLoc();
    auto srcTy = VectorType::get({int64_t(srcLanes)}, lt);
    Value a = BitcastOp::create(b, loc, srcTy, srcs[0]);
    bool identity = srcs.size() == 1 && srcLanes == lanes.size() &&
                    llvm::all_of(llvm::enumerate(mask), [](auto e) {
                      return e.value() == int64_t(e.index());
                    });
    if (identity)
      return a;
    Value c = srcs.size() == 2 ? BitcastOp::create(b, loc, srcTy, srcs[1])
                               : a;
    return vector::ShuffleOp::create(b, loc, a, c, mask);
  }
};

struct MachVectorizePass
    : kraftwerk::impl::MachVectorizeBase<MachVectorizePass> {
  void runOnOperation() override {
    SmallVector<ConcatOp> concats;
    getOperation()->walk([&](ConcatOp c) { concats.push_back(c); });
    for (ConcatOp cat : concats) {
      auto parts = cat.getParts();
      if (parts.size() < 2 ||
          llvm::any_of(parts, [&](Value p) {
            return p.getType() != parts[0].getType();
          }))
        continue;
      OpBuilder b(cat);
      LaneVectorizer vec(b);
      Value v = vec.build(SmallVector<Value>(parts.begin(), parts.end()));
      if (!v)
        continue;
      Value r = BitcastOp::create(b, cat.getLoc(), cat.getType(), v);
      cat.getResult().replaceAllUsesWith(r);
      cat.erase();
    }
  }
};

} // namespace
