// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

#include "tilelangir/Dialect/TL/TLOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::tl;

#define GET_OP_CLASSES
#include "tilelangir/Dialect/TL/TLOps.cpp.inc"

LogicalResult AllocOp::verify() {
  if (!llvm::isa<MemRefType>(getResult().getType()))
    return emitOpError("result must be a memref");
  return success();
}

LogicalResult CopyOp::verify() {
  auto src = llvm::cast<MemRefType>(getSource().getType());
  auto dst = llvm::cast<MemRefType>(getDestination().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("source and destination element types must match");
  if (src.getShape() != dst.getShape())
    return emitOpError("source and destination shapes must match");
  return success();
}

LogicalResult VBitcastOp::verify() {
  auto src = llvm::cast<MemRefType>(getSource().getType());
  auto res = llvm::cast<MemRefType>(getResult().getType());
  if (src.getShape() != res.getShape())
    return emitOpError("source and result shapes must match");
  if (src.getElementType().getIntOrFloatBitWidth() !=
      res.getElementType().getIntOrFloatBitWidth())
    return emitOpError(
        "source and result element types must have the same bit width");
  return success();
}

LogicalResult AddOp::verify() {
  auto lhs = llvm::cast<MemRefType>(getLhs().getType());
  auto rhs = llvm::cast<MemRefType>(getRhs().getType());
  auto out = llvm::cast<MemRefType>(getOut().getType());
  if (lhs.getElementType() != rhs.getElementType() ||
      lhs.getElementType() != out.getElementType())
    return emitOpError("operand element types must match");
  if (lhs.getShape() != rhs.getShape() || lhs.getShape() != out.getShape())
    return emitOpError("operand shapes must match");
  return success();
}

LogicalResult TransposeOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto dst = llvm::cast<MemRefType>(getDst().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("source and destination element types must match");
  if (static_cast<int64_t>(getPermutation().size()) != src.getRank())
    return emitOpError("permutation size must match operand rank");
  return success();
}

LogicalResult GatherOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto indices = llvm::cast<MemRefType>(getIndices().getType());
  auto dst = llvm::cast<MemRefType>(getDst().getType());
  if (!llvm::isa<IntegerType>(indices.getElementType()))
    return emitOpError("indices element type must be an integer type");
  if (src.getElementType() != dst.getElementType())
    return emitOpError("source and destination element types must match");
  if (indices.getShape() != dst.getShape())
    return emitOpError("indices and destination shapes must match");
  return success();
}
LogicalResult SortOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto dstValue = llvm::cast<MemRefType>(getDstValue().getType());
  auto dstIndex = llvm::cast<MemRefType>(getDstIndex().getType());

  if (src.getElementType() != dstValue.getElementType())
    return emitOpError("src and dst_value element types must match");
  if (src.getShape() != dstValue.getShape())
    return emitOpError("src and dst_value shapes must match");
  if (src.getShape() != dstIndex.getShape())
    return emitOpError("src and dst_index shapes must match");
  if (!dstIndex.getElementType().isSignlessInteger() &&
      !dstIndex.getElementType().isSignedInteger() &&
      !dstIndex.getElementType().isUnsignedInteger())
    return emitOpError("dst_index must have an integer element type");

  // HIVM's vsort restricts src/dst_value to f16 or f32 (see
  // OperElemTypeConstraints on hivm::VSortOp). Enforce the same restriction
  // here so invalid element types are rejected at the tl.sort level with a
  // clear message, rather than surfacing later as a confusing error on the
  // lowered hivm.hir.vsort op.
  if (!src.getElementType().isF16() && !src.getElementType().isF32())
    return emitOpError("src and dst_value element type must be f16 or f32");

  // HIVM's vsort currently only supports tail-axis sorting: sort_axis must
  // be exactly rank - 1, or -1 (which also means tail axis). See
  // VSortOp::verify() in HIVMVectorOps.cpp. Any other axis value verifies
  // fine here but would be rejected downstream by HIVM with a less legible
  // error, so reject it at this level instead.
  int64_t rank = src.getRank();
  int64_t axis = getSortAxis();
  if (axis != -1 && axis != rank - 1)
    return emitOpError("sort_axis must be the tail axis (rank - 1) or -1; "
                       "only tail-axis sorting is currently supported")
           << ", got " << axis << " for rank " << rank;
      return success();
   }

LogicalResult CastOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto dst = llvm::cast<MemRefType>(getDst().getType());
  if (src.getShape() != dst.getShape())
    return emitOpError("src/dst shapes must match");
  // Element types are intentionally allowed to differ: that is the point
  // of a cast. Legal src/dst dtype pairs are constrained by the HIVM vcast
  // hardware op, not here.
  llvm::StringRef mode = getRoundMode();
  static constexpr llvm::StringRef kValidModes[] = {"round", "rint",  "floor",
                                                    "ceil",  "trunc", "odd"};
  if (!llvm::is_contained(kValidModes, mode))
    return emitOpError("round_mode must be one of round/rint/floor/ceil/"
                       "trunc/odd, got '")
           << mode << "'";
  return success();
}
LogicalResult ShrOp::verify() {
  auto lhs = llvm::cast<MemRefType>(getLhs().getType());
  auto rhs = llvm::cast<MemRefType>(getRhs().getType());
  auto out = llvm::cast<MemRefType>(getOut().getType());

  // AllTypesMatch<["lhs", "rhs", "out"]> already guarantees identical
  // shape and element type across all three operands, so only the
  // element-type restriction needs checking here.
  Type elemTy = lhs.getElementType();
  unsigned width = elemTy.isInteger() ? elemTy.getIntOrFloatBitWidth() : 0;
  if (!elemTy.isSignlessInteger() || (width != 16 && width != 32 && width != 64))
    return emitOpError("operand element type must be i16, i32, or i64, "
                       "matching HIVM vshr's integer-only constraint");

  // rhs is modeled as a tensor operand here, not scalar — a known mismatch
  // with HIVM vshr's ScalarOnlyHWTrait<1>. Conversion to HIVM is only
  // hardware-correct when rhs is, in practice, a single-element buffer;
  // that is not checked here and is tracked as follow-up work.
  (void)rhs;
  (void)out;

  return success();
}

LogicalResult ShlOp::verify() {
  auto lhs = llvm::cast<MemRefType>(getLhs().getType());
  auto out = llvm::cast<MemRefType>(getOut().getType());
  if (lhs.getElementType() != out.getElementType())
    return emitOpError("lhs/out element types must match");
  if (lhs.getShape() != out.getShape())
    return emitOpError("lhs/out shapes must match");
  // rhs is intentionally unconstrained here (scalar shift amount).
  return success();
}
LogicalResult PrintOp::verify() {
  Type ty = getSrc().getType();
  if (auto memrefTy = llvm::dyn_cast<MemRefType>(ty)) {
    if (!memrefTy.getElementType().isIntOrFloat())
      return emitOpError(
          "buffer operand element type must be integer or float");
    return success();
  }
  if (!ty.isIntOrFloat())
    return emitOpError("scalar operand must be integer or float");
  return success();
}
LogicalResult SubOp::verify() {
  auto lhs = llvm::cast<MemRefType>(getLhs().getType());
  auto rhs = llvm::cast<MemRefType>(getRhs().getType());
  auto out = llvm::cast<MemRefType>(getOut().getType());
  if (lhs.getElementType() != rhs.getElementType() ||
      lhs.getElementType() != out.getElementType())
    return emitOpError("operand element types must match");
  if (lhs.getShape() != rhs.getShape() || lhs.getShape() != out.getShape())
    return emitOpError("operand shapes must match");
  return success();
}

static LogicalResult verifyElementwiseBinary(Operation *op, Value lhsV,
                                             Value rhsV, Value outV) {
  auto lhs = llvm::cast<MemRefType>(lhsV.getType());
  auto rhs = llvm::cast<MemRefType>(rhsV.getType());
  auto out = llvm::cast<MemRefType>(outV.getType());
  if (lhs.getElementType() != rhs.getElementType() ||
      lhs.getElementType() != out.getElementType())
    return op->emitOpError("operand element types must match");
  if (lhs.getShape() != rhs.getShape() || lhs.getShape() != out.getShape())
    return op->emitOpError("operand shapes must match");
  return success();
}

static LogicalResult verifyElementwiseUnary(Operation *op, Value srcV,
                                            Value dstV) {
  auto src = llvm::cast<MemRefType>(srcV.getType());
  auto dst = llvm::cast<MemRefType>(dstV.getType());
  if (src.getElementType() != dst.getElementType())
    return op->emitOpError("src and dst element types must match");
  if (src.getShape() != dst.getShape())
    return op->emitOpError("src and dst shapes must match");
  return success();
}

LogicalResult MulOp::verify() {
  return verifyElementwiseBinary(getOperation(), getLhs(), getRhs(), getOut());
}
LogicalResult DivOp::verify() {
  return verifyElementwiseBinary(getOperation(), getLhs(), getRhs(), getOut());
}
LogicalResult MaxOp::verify() {
  return verifyElementwiseBinary(getOperation(), getLhs(), getRhs(), getOut());
}
LogicalResult MinOp::verify() {
  return verifyElementwiseBinary(getOperation(), getLhs(), getRhs(), getOut());
} 

static LogicalResult verifyElementwiseUnary(Operation *op, Value srcV,
                                            Value outV) {
  auto src = llvm::cast<MemRefType>(srcV.getType());
  auto out = llvm::cast<MemRefType>(outV.getType());
  if (src.getElementType() != out.getElementType())
    return op->emitOpError("operand element types must match");
  if (src.getShape() != out.getShape())
    return op->emitOpError("operand shapes must match");
  return success();
}

LogicalResult AbsOp::verify() {
  return verifyElementwiseUnary(getOperation(), getSrc(), getOut());
}

LogicalResult VSigmoidOp::verify() {
  return verifyElementwiseUnary(getOperation(), getSrc(), getDst());
}

LogicalResult NotOp::verify() {
  return verifyElementwiseUnary(getOperation(), getSrc(), getOut());
}

LogicalResult FlipOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto dst = llvm::cast<MemRefType>(getDst().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("src and dst element types must match");
  if (src.getShape() != dst.getShape())
    return emitOpError("src and dst shapes must match");
  if (static_cast<int64_t>(getAxis()) >= src.getRank())
    return emitOpError("axis out of range for operand rank");
  return success();
}

LogicalResult ConcatOp::verify() {
  auto dstTy = llvm::cast<MemRefType>(getDst().getType());
  int64_t axis = getAxis();
  int64_t rank = dstTy.getRank();

  if (axis < 0 || axis >= rank)
    return emitOpError("axis (") << axis << ") out of bounds for rank " << rank;

  if (getSrcs().empty())
    return emitOpError("expected at least one source operand");
  int64_t axisSum = 0;
  for (auto src : getSrcs()) {
    auto srcTy = llvm::cast<MemRefType>(src.getType());
    if (srcTy.getRank() != rank)
      return emitOpError("all operands must have the same rank as dst");
    if (srcTy.getElementType() != dstTy.getElementType())
      return emitOpError("all operands must have the same element type as dst");
    for (int64_t d = 0; d < rank; ++d) {
      if (d == axis)
        continue;
      if (srcTy.getDimSize(d) != dstTy.getDimSize(d))
        return emitOpError("dimension ")
               << d << " must match dst outside the concat axis";
    }
    axisSum += srcTy.getDimSize(axis);
  }
  if (axisSum != dstTy.getDimSize(axis))
    return emitOpError("sum of source sizes along axis (")
           << axisSum << ") does not match dst axis size ("
           << dstTy.getDimSize(axis) << ")";

  return success();
}

LogicalResult ArangeOp::verify() {
  auto dst = llvm::cast<MemRefType>(getDst().getType());
  if (static_cast<int64_t>(getStrides().size()) != dst.getRank())
    return emitOpError("number of strides (")
           << getStrides().size() << ") must match destination rank ("
           << dst.getRank() << ")";
  return success();
}

LogicalResult ReshapeOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto result = llvm::cast<MemRefType>(getResult().getType());
  if (src.getElementType() != result.getElementType())
    return emitOpError("src/result element types must match");
  if (!src.hasStaticShape() || !result.hasStaticShape())
    return emitOpError("reshape requires statically shaped src/result");
  if (src.getNumElements() != result.getNumElements())
    return emitOpError("src/result must have the same number of elements");
  return success();
}
LogicalResult PowOp::verify() {
  return verifyElementwiseBinary(getOperation(), getLhs(), getRhs(), getOut());
}

LogicalResult XorOp::verify() {
  return verifyElementwiseBinary(getOperation(), getLhs(), getRhs(), getOut());
}
LogicalResult OrOp::verify() {
  return verifyElementwiseBinary(getOperation(), getLhs(), getRhs(), getOut());
}

static LogicalResult verifyElementwiseUnary(Operation *op, Value srcV,
                                            Value dstV) {
  auto src = llvm::cast<MemRefType>(srcV.getType());
  auto dst = llvm::cast<MemRefType>(dstV.getType());
  if (src.getElementType() != dst.getElementType())
    return op->emitOpError("src and dst element types must match");
  if (src.getShape() != dst.getShape())
    return op->emitOpError("src and dst shapes must match");
  return success();
}

LogicalResult VReluOp::verify() {
  return verifyElementwiseUnary(getOperation(), getSrc(), getDst());
}
LogicalResult AndOp::verify() {
  return verifyElementwiseBinary(getOperation(), getLhs(), getRhs(), getOut());
}

static LogicalResult verifyElementwiseUnary(Operation *op, Value srcV,
                                            Value outV) {
  auto src = llvm::cast<MemRefType>(srcV.getType());
  auto out = llvm::cast<MemRefType>(outV.getType());
  if (src.getElementType() != out.getElementType())
    return op->emitOpError("operand element types must match");
  if (src.getShape() != out.getShape())
    return op->emitOpError("operand shapes must match");
  return success();
}

LogicalResult SqrtOp::verify() {
  return verifyElementwiseUnary(getOperation(), getSrc(), getOut());
}

static LogicalResult verifyElementwiseUnary(Operation *op, Value srcV,
                                            Value outV) {
  auto src = llvm::cast<MemRefType>(srcV.getType());
  auto out = llvm::cast<MemRefType>(outV.getType());
  if (src.getElementType() != out.getElementType())
    return op->emitOpError("operand element types must match");
  if (src.getShape() != out.getShape())
    return op->emitOpError("operand shapes must match");
  return success();
}

LogicalResult RsqrtOp::verify() {
  return verifyElementwiseUnary(getOperation(), getSrc(), getOut());
}

LogicalResult PadOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto dst = llvm::cast<MemRefType>(getDst().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("source and destination element types must match");
  if (src.getRank() != dst.getRank())
    return emitOpError("source and destination ranks must match");
  if (static_cast<int64_t>(getPermutation().size()) != src.getRank())
    return emitOpError("permutation size must match operand rank");
  return success();
}

  int64_t rank = src.getRank();
  llvm::ArrayRef<int64_t> staticLow = getStaticLow();
  llvm::ArrayRef<int64_t> staticHigh = getStaticHigh();
  if (static_cast<int64_t>(staticLow.size()) != rank)
    return emitOpError("static_low must have one entry per source rank");
  if (static_cast<int64_t>(staticHigh.size()) != rank)
    return emitOpError("static_high must have one entry per source rank");

  int64_t numDynamicLow = llvm::count(staticLow, ShapedType::kDynamic);
  int64_t numDynamicHigh = llvm::count(staticHigh, ShapedType::kDynamic);
  if (static_cast<int64_t>(getLow().size()) != numDynamicLow)
    return emitOpError("number of dynamic low operands must match the "
                       "number of dynamic entries in static_low");
  if (static_cast<int64_t>(getHigh().size()) != numDynamicHigh)
    return emitOpError("number of dynamic high operands must match the "
                       "number of dynamic entries in static_high");
  return success();
}

LogicalResult VErfOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto dst = llvm::cast<MemRefType>(getDst().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("src and dst element types must match");
  if (src.getShape() != dst.getShape())
    return emitOpError("src and dst shapes must match");
  return success();
}

LogicalResult AtomicAddOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto dst = llvm::cast<MemRefType>(getDst().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("source and destination element types must match");
  if (src.getShape() != dst.getShape())
    return emitOpError("source and destination shapes must match");
  return success();
}

static LogicalResult verifyElementwiseUnary(Operation *op, Value srcV,
                                            Value outV) {
  auto src = llvm::cast<MemRefType>(srcV.getType());
  auto out = llvm::cast<MemRefType>(outV.getType());
  if (src.getElementType() != out.getElementType())
    return op->emitOpError("operand element types must match");
  if (src.getShape() != out.getShape())
    return op->emitOpError("operand shapes must match");
  return success();
}

LogicalResult RecOp::verify() {
  return verifyElementwiseUnary(getOperation(), getSrc(), getOut());
}

static LogicalResult verifyElementwiseUnary(Operation *op, Value srcV,
                                            Value outV) {
  auto src = llvm::cast<MemRefType>(srcV.getType());
  auto out = llvm::cast<MemRefType>(outV.getType());
  if (src.getElementType() != out.getElementType())
    return op->emitOpError("operand element types must match");
  if (src.getShape() != out.getShape())
    return op->emitOpError("operand shapes must match");
  return success();
}

LogicalResult ExpOp::verify() {
  return verifyElementwiseUnary(getOperation(), getSrc(), getOut());
}

static LogicalResult verifyElementwiseUnary(Operation *op, Value srcV,
                                            Value outV) {
  auto src = llvm::cast<MemRefType>(srcV.getType());
  auto out = llvm::cast<MemRefType>(outV.getType());
  if (src.getElementType() != out.getElementType())
    return op->emitOpError("operand element types must match");
  if (src.getShape() != out.getShape())
    return op->emitOpError("operand shapes must match");
  return success();
}

LogicalResult LnOp::verify() {
  return verifyElementwiseUnary(getOperation(), getSrc(), getOut());
}

LogicalResult ReduceOp::verify() {
  auto src = llvm::cast<MemRefType>(getSrc().getType());
  auto dst = llvm::cast<MemRefType>(getDst().getType());
  if (src.getElementType() != dst.getElementType())
    return emitOpError("src and dst element types must match");
  if (src.getRank() != dst.getRank())
    return emitOpError("src and dst must have the same rank (keepdims)");
  int64_t rank = src.getRank();
  if (getReduceDims().empty())
    return emitOpError("reduce_dims must not be empty");
  if (static_cast<int64_t>(getReduceDims().size()) > rank)
    return emitOpError("reduce_dims has more entries than src rank");
  for (int64_t dim : getReduceDims()) {
    if (dim < 0 || dim >= rank)
      return emitOpError("reduce_dims entry ")
             << dim << " is out of range for src of rank " << rank;
    if (dst.getDimSize(dim) != 1)
      return emitOpError("dst dim ")
             << dim << " must be 1 for a reduced dimension (keepdims)";
  }
  return success();
}

static LogicalResult verifyElementwiseUnary(Operation *op, Value srcV,
                                            Value outV) {
  auto src = llvm::cast<MemRefType>(srcV.getType());
  auto out = llvm::cast<MemRefType>(outV.getType());
  if (src.getElementType() != out.getElementType())
    return op->emitOpError("operand element types must match");
  if (src.getShape() != out.getShape())
    return op->emitOpError("operand shapes must match");
  return success();
}

LogicalResult CosOp::verify() {
  return verifyElementwiseUnary(getOperation(), getSrc(), getOut());
}

LogicalResult DotOp::verify() {
  auto a = llvm::cast<MemRefType>(getA().getType());
  auto b = llvm::cast<MemRefType>(getB().getType());
  auto c = llvm::cast<MemRefType>(getC().getType());
  if (a.getRank() != 2 || b.getRank() != 2 || c.getRank() != 2)
    return emitOpError("a, b and c must be rank-2 memrefs");
  if (a.getElementType() != b.getElementType() ||
      a.getElementType() != c.getElementType())
    return emitOpError("operand element types must match");

  bool aTranspose = (*this)->hasAttr("a_transpose");
  bool bTranspose = (*this)->hasAttr("b_transpose");
  int64_t mIdx = aTranspose ? 1 : 0;
  int64_t kAIdx = aTranspose ? 0 : 1;
  int64_t kBIdx = bTranspose ? 1 : 0;
  int64_t nIdx = bTranspose ? 0 : 1;

  int64_t aK = a.getShape()[kAIdx];
  int64_t bK = b.getShape()[kBIdx];
  if (!ShapedType::isDynamic(aK) && !ShapedType::isDynamic(bK) && aK != bK)
    return emitOpError("inner matmul dimension mismatch: a")
           << (aTranspose ? ".T" : "") << " K=" << aK << ", b"
           << (bTranspose ? ".T" : "") << " K=" << bK;

  int64_t cM = c.getShape()[0];
  int64_t cN = c.getShape()[1];
  int64_t aM = a.getShape()[mIdx];
  int64_t bN = b.getShape()[nIdx];
  if (!ShapedType::isDynamic(cM) && !ShapedType::isDynamic(aM) && cM != aM)
    return emitOpError("c's M dimension does not match a");
  if (!ShapedType::isDynamic(cN) && !ShapedType::isDynamic(bN) && cN != bN)
    return emitOpError("c's N dimension does not match b");
  return success();
}
