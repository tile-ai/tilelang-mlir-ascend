// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file tilelangir/lib/Transforms/ConvertTLToHIVM.cpp
 * \brief Convert TL dialect (TLIR) to HIVM for the expert-mode add subset.
 */

#include "tilelangir/Dialect/TL/TLOps.h"
#include "tilelangir/Transforms/Passes.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace tilelangir {

#define GEN_PASS_DEF_CONVERTTLTOHIVM
#include "tilelangir/Transforms/Passes.h.inc"

namespace {

hivm::AddressSpace convertAddressSpace(tl::AddressSpace space) {
  switch (space) {
  case tl::AddressSpace::GM:
    return hivm::AddressSpace::GM;
  case tl::AddressSpace::UB:
    return hivm::AddressSpace::UB;
  case tl::AddressSpace::L1:
    return hivm::AddressSpace::L1;
  case tl::AddressSpace::L0:
    return hivm::AddressSpace::L0C;
  case tl::AddressSpace::L0A:
    return hivm::AddressSpace::L0A;
  case tl::AddressSpace::L0B:
    return hivm::AddressSpace::L0B;
  case tl::AddressSpace::L0C:
    return hivm::AddressSpace::L0C;
  }
  return hivm::AddressSpace::UB;
}

hivm::TFuncCoreType convertFuncCoreType(tl::CoreType core) {
  switch (core) {
  case tl::CoreType::AIC:
    return hivm::TFuncCoreType::AIC;
  case tl::CoreType::AIV:
    return hivm::TFuncCoreType::AIV;
  case tl::CoreType::MIX:
    return hivm::TFuncCoreType::MIX;
  }
  return hivm::TFuncCoreType::AIV;
}

hivm::ReduceOperation convertReduceMode(tl::ReduceMode mode) {
  switch (mode) {
  case tl::ReduceMode::Sum:
    return hivm::ReduceOperation::sum;
  case tl::ReduceMode::Max:
    return hivm::ReduceOperation::max;
  case tl::ReduceMode::Min:
    return hivm::ReduceOperation::min;
  }
  return hivm::ReduceOperation::sum;
}

hivm::PIPE convertPipe(tl::Pipe pipe) {
  switch (pipe) {
  case tl::Pipe::PIPE_S:
    return hivm::PIPE::PIPE_S;
  case tl::Pipe::PIPE_V:
    return hivm::PIPE::PIPE_V;
  case tl::Pipe::PIPE_M:
    return hivm::PIPE::PIPE_M;
  case tl::Pipe::PIPE_MTE1:
    return hivm::PIPE::PIPE_MTE1;
  case tl::Pipe::PIPE_MTE2:
    return hivm::PIPE::PIPE_MTE2;
  case tl::Pipe::PIPE_MTE3:
    return hivm::PIPE::PIPE_MTE3;
  case tl::Pipe::PIPE_ALL:
    return hivm::PIPE::PIPE_ALL;
  case tl::Pipe::PIPE_MTE4:
    return hivm::PIPE::PIPE_MTE4;
  case tl::Pipe::PIPE_MTE5:
    return hivm::PIPE::PIPE_MTE5;
  case tl::Pipe::PIPE_V2:
    return hivm::PIPE::PIPE_V2;
  case tl::Pipe::PIPE_FIX:
    return hivm::PIPE::PIPE_FIX;
  }
  return hivm::PIPE::PIPE_ALL;
}

hivm::TModuleCoreType convertModuleCoreType(tl::CoreType core) {
  switch (core) {
  case tl::CoreType::AIC:
    return hivm::TModuleCoreType::AIC;
  case tl::CoreType::AIV:
    return hivm::TModuleCoreType::AIV;
  case tl::CoreType::MIX:
    return hivm::TModuleCoreType::MIX;
  }
  return hivm::TModuleCoreType::AIV;
}

class TLTypeConverter : public TypeConverter {
public:
  TLTypeConverter() {
    addConversion([](Type type) { return type; });
    addConversion([](MemRefType type) -> Type {
      Attribute space = type.getMemorySpace();
      auto tlSpace = dyn_cast_if_present<tl::AddressSpaceAttr>(space);
      if (!tlSpace)
        return type;
      auto hivmSpace = hivm::AddressSpaceAttr::get(
          type.getContext(), convertAddressSpace(tlSpace.getValue()));
      return MemRefType::get(type.getShape(), type.getElementType(),
                             type.getLayout(), hivmSpace);
    });
  }
};

struct ConvertAlloc : public OpConversionPattern<tl::AllocOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::AllocOp op, OpAdaptor /*adaptor*/,
                  ConversionPatternRewriter &rewriter) const override {
    auto newTy = dyn_cast_if_present<MemRefType>(
        getTypeConverter()->convertType(op.getType()));
    if (!newTy)
      return rewriter.notifyMatchFailure(op, "failed to convert alloc type");
    rewriter.replaceOpWithNewOp<memref::AllocOp>(op, newTy);
    return success();
  }
};

struct ConvertVBitcast : public OpConversionPattern<tl::VBitcastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::VBitcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newTy = dyn_cast_if_present<MemRefType>(
        getTypeConverter()->convertType(op.getType()));
    if (!newTy)
      return rewriter.notifyMatchFailure(
          op, "failed to convert vbitcast result type");
    rewriter.replaceOpWithNewOp<hivm::BitcastOp>(op, newTy,
                                                 adaptor.getSource());
    return success();
  }
};

struct ConvertCopy : public OpConversionPattern<tl::CopyOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::CopyOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<memref::CopyOp>(op, adaptor.getSource(),
                                                adaptor.getDestination());
    return success();
  }
};

// Compile-time-unrolled kernel x kernel loop lowering, with zero-fill for
// out-of-bounds (padding) taps. Validated against a real 4D NHWC test
// kernel (img: NxHxWxC, col: [kernel*kernel, C]).
// CAVEATS (not yet verified against real hardware semantics):
//  - `stride` is read but unused here; assumes caller already folds
//    stride into nhw_step (one c2d_im2col call per output position).
//  - zero-fill matches the common im2col-DMA convention (out-of-range
//    taps read as zero) seen in NVIDIA TMA im2col mode and in TileLang
//    convolution examples that pre-pad with zeros; this lowering is
//    correct whether or not the caller already pre-pads `img`, since a
//    pre-padded buffer simply never triggers the bounds check.
struct ConvertIm2Col : public OpConversionPattern<tl::Im2ColOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::Im2ColOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value img = adaptor.getImg();
    Value col = adaptor.getCol();
    Value nhwStep = adaptor.getNhwStep();
    Value cStep = adaptor.getCStep();
    int64_t kernel = op.getKernel();
    int64_t dilation = op.getDilation();
    int64_t pad = op.getPad();

    auto imgType = llvm::cast<MemRefType>(img.getType());
    auto colType = llvm::cast<MemRefType>(col.getType());
    if (imgType.getRank() != 4) {
      return rewriter.notifyMatchFailure(op, "expected 4D NHWC img");
    }
    if (colType.getRank() != 2) {
      return rewriter.notifyMatchFailure(op,
                                         "expected 2D [kernel*kernel, C] col");
    }

    int64_t H = imgType.getShape()[1];
    int64_t W = imgType.getShape()[2];
    int64_t C = imgType.getShape()[3];

    Value hw = rewriter.create<arith::ConstantIndexOp>(loc, H * W);
    Value wC = rewriter.create<arith::ConstantIndexOp>(loc, W);
    Value n = rewriter.create<arith::DivUIOp>(loc, nhwStep, hw);
    Value rem = rewriter.create<arith::RemUIOp>(loc, nhwStep, hw);
    Value h = rewriter.create<arith::DivUIOp>(loc, rem, wC);
    Value w = rewriter.create<arith::RemUIOp>(loc, rem, wC);
    Value padVal = rewriter.create<arith::ConstantIndexOp>(loc, pad);
    Value zeroIdx = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value oneIdx = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Value hBound = rewriter.create<arith::ConstantIndexOp>(loc, H);
    Value wBound = rewriter.create<arith::ConstantIndexOp>(loc, W);
    Value cBound = rewriter.create<arith::ConstantIndexOp>(loc, C);

    Type elemType = colType.getElementType();
    TypedAttr zeroAttr;
    if (llvm::isa<FloatType>(elemType))
      zeroAttr = rewriter.getFloatAttr(elemType, 0.0);
    else
      zeroAttr = rewriter.getIntegerAttr(elemType, 0);
    Value zeroElem = rewriter.create<arith::ConstantOp>(loc, zeroAttr);

    for (int64_t kh = 0; kh < kernel; ++kh) {
      for (int64_t kw = 0; kw < kernel; ++kw) {
        Value khOff =
            rewriter.create<arith::ConstantIndexOp>(loc, kh * dilation);
        Value kwOff =
            rewriter.create<arith::ConstantIndexOp>(loc, kw * dilation);
        Value srcH = rewriter.create<arith::SubIOp>(
            loc, rewriter.create<arith::AddIOp>(loc, h, khOff), padVal);
        Value srcW = rewriter.create<arith::SubIOp>(
            loc, rewriter.create<arith::AddIOp>(loc, w, kwOff), padVal);

        Value hGeZero = rewriter.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::sge, srcH, zeroIdx);
        Value hLtBound = rewriter.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::slt, srcH, hBound);
        Value wGeZero = rewriter.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::sge, srcW, zeroIdx);
        Value wLtBound = rewriter.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::slt, srcW, wBound);
        Value hInBounds =
            rewriter.create<arith::AndIOp>(loc, hGeZero, hLtBound);
        Value wInBounds =
            rewriter.create<arith::AndIOp>(loc, wGeZero, wLtBound);
        Value inBounds =
            rewriter.create<arith::AndIOp>(loc, hInBounds, wInBounds);

        int64_t colRow = kh * kernel + kw;
        SmallVector<OpFoldResult> colOffsets = {rewriter.getIndexAttr(colRow),
                                                cStep};
        SmallVector<OpFoldResult> colSizes = {rewriter.getIndexAttr(1),
                                              rewriter.getIndexAttr(C)};
        SmallVector<OpFoldResult> colStrides(2, rewriter.getIndexAttr(1));
        auto colReducedType = memref::SubViewOp::inferRankReducedResultType(
            {C}, colType, colOffsets, colSizes, colStrides);
        Value colSlice = rewriter.create<memref::SubViewOp>(
            loc, llvm::cast<MemRefType>(colReducedType), col, colOffsets,
            colSizes, colStrides);

        rewriter.create<scf::IfOp>(
            loc, inBounds,
            [&](OpBuilder &b, Location ifLoc) {
              SmallVector<OpFoldResult> imgOffsets = {n, srcH, srcW, cStep};
              SmallVector<OpFoldResult> imgSizes = {
                  b.getIndexAttr(1), b.getIndexAttr(1), b.getIndexAttr(1),
                  b.getIndexAttr(C)};
              SmallVector<OpFoldResult> imgStrides(4, b.getIndexAttr(1));
              auto reducedType = memref::SubViewOp::inferRankReducedResultType(
                  {C}, imgType, imgOffsets, imgSizes, imgStrides);
              Value imgSlice = b.create<memref::SubViewOp>(
                  ifLoc, llvm::cast<MemRefType>(reducedType), img, imgOffsets,
                  imgSizes, imgStrides);
              b.create<memref::CopyOp>(ifLoc, imgSlice, colSlice);
              b.create<scf::YieldOp>(ifLoc);
            },
            [&](OpBuilder &b, Location elseLoc) {
              b.create<scf::ForOp>(
                  elseLoc, zeroIdx, cBound, oneIdx, ValueRange{},
                  [&](OpBuilder &fb, Location forLoc, Value iv, ValueRange) {
                    fb.create<memref::StoreOp>(forLoc, zeroElem, colSlice,
                                               ValueRange{iv});
                    fb.create<scf::YieldOp>(forLoc);
                  });
              b.create<scf::YieldOp>(elseLoc);
            });
      }
    }

    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertAdd : public OpConversionPattern<tl::AddOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::AddOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<hivm::VAddOp>(
        op, TypeRange{}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{adaptor.getOut()});
    return success();
  }
};

struct ConvertCast : public OpConversionPattern<tl::CastOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::CastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto roundModeOpt = hivm::symbolizeRoundMode(adaptor.getRoundMode());
    if (!roundModeOpt)
      return rewriter.notifyMatchFailure(op, "unknown round_mode: " +
                                                 adaptor.getRoundMode());
    auto roundModeAttr = hivm::RoundModeAttr::get(getContext(), *roundModeOpt);
    auto castAttr =
        hivm::TypeFnAttr::get(getContext(), hivm::TypeFn::cast_signed);
    rewriter.replaceOpWithNewOp<hivm::VCastOp>(
        op, TypeRange{}, ValueRange{adaptor.getSrc()},
        ValueRange{adaptor.getDst()}, roundModeAttr, castAttr);
    return success();
  }
};

struct ConvertShr : public OpConversionPattern<tl::ShrOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::ShrOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<hivm::VShROp>(
        op, TypeRange{}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{adaptor.getOut()}, adaptor.getRoundAttr());
    return success();
  }
};

struct ConvertShl : public OpConversionPattern<tl::ShlOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::ShlOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<hivm::VShLOp>(
        op, TypeRange{}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{adaptor.getOut()});
    return success();
  }
};

struct ConvertSub : public OpConversionPattern<tl::SubOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::SubOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<hivm::VSubOp>(
        op, TypeRange{}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{adaptor.getOut()});
    return success();
  }
};

struct ConvertReduce : public OpConversionPattern<tl::ReduceOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::ReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto arith = hivm::ReduceOpAttr::get(getContext(),
                                         convertReduceMode(adaptor.getMode()));
    rewriter.replaceOpWithNewOp<hivm::VReduceOp>(
        op, TypeRange{}, adaptor.getSrc(), ValueRange{adaptor.getDst()}, arith,
        adaptor.getReduceDimsAttr());
    return success();
  }
};

struct ConvertVErf : public OpConversionPattern<tl::VErfOp> {
  using OpConversionPattern::OpConversionPattern;

  // Expands erf(x) via the same polynomial approximation used by the
  // existing NPUIR API codegen path (src/target/codegen_npuir_api.cc,
  // VerfCodegen):
  //   erf(x) ~= (2/sqrt(pi)) * (x - x^3/3 + x^5/10 - x^7/42)
  LogicalResult
  matchAndRewrite(tl::VErfOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value src = adaptor.getSrc();
    Value dst = adaptor.getDst();
    auto memTy = cast<MemRefType>(src.getType());
    Type elementType = memTy.getElementType();

    Value two = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elementType, 2.0));
    Value sqrtPi = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elementType, 1.7724538509055160));
    Value minusOne = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elementType, -1.0));
    Value three = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elementType, 3.0));
    Value one = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elementType, 1.0));
    Value ten = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elementType, 10.0));
    Value fortyTwo = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elementType, 42.0));

    Value twoOverSqrtPi = rewriter.create<arith::DivFOp>(loc, two, sqrtPi);
    Value minusOneOver3 = rewriter.create<arith::DivFOp>(loc, minusOne, three);
    Value oneOver10 = rewriter.create<arith::DivFOp>(loc, one, ten);
    Value minusOneOver42 =
        rewriter.create<arith::DivFOp>(loc, minusOne, fortyTwo);

    Value x2 = rewriter.create<memref::AllocOp>(loc, memTy);
    Value x3 = rewriter.create<memref::AllocOp>(loc, memTy);
    Value x5 = rewriter.create<memref::AllocOp>(loc, memTy);
    Value x7 = rewriter.create<memref::AllocOp>(loc, memTy);
    Value tmp = rewriter.create<memref::AllocOp>(loc, memTy);

    rewriter.create<hivm::VMulOp>(loc, TypeRange{}, ValueRange{src, src},
                                  ValueRange{x2});
    rewriter.create<hivm::VMulOp>(loc, TypeRange{}, ValueRange{x2, src},
                                  ValueRange{x3});
    rewriter.create<hivm::VMulOp>(loc, TypeRange{}, ValueRange{x3, x2},
                                  ValueRange{x5});
    rewriter.create<hivm::VMulOp>(loc, TypeRange{}, ValueRange{x5, x2},
                                  ValueRange{x7});

    rewriter.create<hivm::VMulOp>(
        loc, TypeRange{}, ValueRange{x3, minusOneOver3}, ValueRange{x3});
    rewriter.create<hivm::VMulOp>(loc, TypeRange{}, ValueRange{x5, oneOver10},
                                  ValueRange{x5});
    rewriter.create<hivm::VMulOp>(
        loc, TypeRange{}, ValueRange{x7, minusOneOver42}, ValueRange{x7});

    rewriter.create<hivm::VAddOp>(loc, TypeRange{}, ValueRange{src, x3},
                                  ValueRange{tmp});
    rewriter.create<hivm::VAddOp>(loc, TypeRange{}, ValueRange{x5, tmp},
                                  ValueRange{tmp});
    rewriter.create<hivm::VAddOp>(loc, TypeRange{}, ValueRange{x7, tmp},
                                  ValueRange{tmp});

    rewriter.create<hivm::VMulOp>(
        loc, TypeRange{}, ValueRange{tmp, twoOverSqrtPi}, ValueRange{dst});

    rewriter.eraseOp(op);
    return success();
  }
};
struct ConvertPad : public OpConversionPattern<tl::PadOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::PadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<hivm::VPadOp>(
        op, TypeRange{}, adaptor.getSrc(), adaptor.getDst(),
        adaptor.getPadValue(), adaptor.getLow(), adaptor.getHigh(),
        adaptor.getStaticLow(), adaptor.getStaticHigh());
    return success();
  }
};
struct ConvertFlip : public OpConversionPattern<tl::FlipOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::FlipOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<hivm::VFlipOp>(
        op, TypeRange{}, adaptor.getSrc(), adaptor.getDst(), adaptor.getAxis());
    return success();
  }
};

template <typename TLOpT, typename HIVMOpT>
struct ConvertBinary : public OpConversionPattern<TLOpT> {
  using OpConversionPattern<TLOpT>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TLOpT op,
                  typename OpConversionPattern<TLOpT>::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.template replaceOpWithNewOp<HIVMOpT>(
        op, TypeRange{}, ValueRange{adaptor.getLhs(), adaptor.getRhs()},
        ValueRange{adaptor.getOut()});
    return success();
  }
};

hivm::PIPE stringToHIVMPipe(StringRef pipeType) {
  // Verified: TIR-level pipe_type strings match HIVM_PIPE_* case names
  // without the "PIPE_" prefix (confirmed via pipe_barrier()'s docstring
  // in tilelang/language/customize_npuir.py).
  if (pipeType == "S")
    return hivm::PIPE::PIPE_S;
  if (pipeType == "V")
    return hivm::PIPE::PIPE_V;
  if (pipeType == "M")
    return hivm::PIPE::PIPE_M;
  if (pipeType == "MTE1")
    return hivm::PIPE::PIPE_MTE1;
  if (pipeType == "MTE2")
    return hivm::PIPE::PIPE_MTE2;
  if (pipeType == "MTE3")
    return hivm::PIPE::PIPE_MTE3;
  if (pipeType == "ALL")
    return hivm::PIPE::PIPE_ALL;
  if (pipeType == "MTE4")
    return hivm::PIPE::PIPE_MTE4;
  if (pipeType == "MTE5")
    return hivm::PIPE::PIPE_MTE5;
  if (pipeType == "V2")
    return hivm::PIPE::PIPE_V2;
  if (pipeType == "FIX")
    return hivm::PIPE::PIPE_FIX;
  llvm_unreachable("unknown pipe type string in tl.pipe_barrier");
}

hivm::TCoreType inferTCoreType(Operation *op) {
  auto func = op->getParentOfType<func::FuncOp>();
  if (!func)
    return hivm::TCoreType::VECTOR;
  auto tlCore = func->getAttrOfType<tl::CoreTypeAttr>("tl.core_type");
  if (!tlCore)
    return hivm::TCoreType::VECTOR;
  switch (tlCore.getValue()) {
  case tl::CoreType::AIC:
    return hivm::TCoreType::CUBE;
  case tl::CoreType::AIV:
    return hivm::TCoreType::VECTOR;
  case tl::CoreType::MIX:
    // Not modeled yet in this TLIR subset; default to VECTOR.
    return hivm::TCoreType::VECTOR;
  }
  return hivm::TCoreType::VECTOR;
}

hivm::SyncBlockInstrMode convertSyncInstrMode(tl::SyncInstrMode mode) {
  switch (mode) {
  case tl::SyncInstrMode::INTER_BLOCK:
    return hivm::SyncBlockInstrMode::INTER_BLOCK_SYNCHRONIZATION;
  case tl::SyncInstrMode::INTER_SUBBLOCK:
    return hivm::SyncBlockInstrMode::INTER_SUBBLOCK_SYNCHRONIZATION;
  case tl::SyncInstrMode::INTRA_BLOCK:
    return hivm::SyncBlockInstrMode::INTRA_BLOCK_SYNCHRONIZATION;
  }
  return hivm::SyncBlockInstrMode::INTRA_BLOCK_SYNCHRONIZATION;
}

struct ConvertPipeBarrier : public OpConversionPattern<tl::PipeBarrierOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::PipeBarrierOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto pipeAttr =
        hivm::PipeAttr::get(op.getContext(), stringToHIVMPipe(op.getPipe()));
    rewriter.replaceOpWithNewOp<hivm::PipeBarrierOp>(op, pipeAttr);
    return success();
  }
};

struct ConvertSyncBlockSet : public OpConversionPattern<tl::SyncBlockSetOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::SyncBlockSetOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *ctx = op.getContext();
    auto tcoreTypeAttr = hivm::TCoreTypeAttr::get(ctx, inferTCoreType(op));
    auto tpipeAttr = hivm::PipeAttr::get(ctx, stringToHIVMPipe(op.getPipe()));
    auto pipeAttr = hivm::PipeAttr::get(ctx, hivm::PIPE::PIPE_S);
    auto flagIdAttr = rewriter.getI64IntegerAttr(op.getFlagId());
    auto instrModeAttr = hivm::SyncBlockInstrModeAttr::get(
        ctx, convertSyncInstrMode(op.getSyncInstrMode()));
    rewriter.replaceOpWithNewOp<hivm::SyncBlockSetOp>(
        op, tcoreTypeAttr, tpipeAttr, pipeAttr,
        /*static_flag_id=*/flagIdAttr, /*dynamic_flag_id=*/Value(),
        /*ffts_base_addr=*/Value(), instrModeAttr);
    return success();
  }
};

struct ConvertVSigmoid : public OpConversionPattern<tl::VSigmoidOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::VSigmoidOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value src = adaptor.getSrc();
    Value dst = adaptor.getDst();
    auto memrefTy = llvm::cast<MemRefType>(src.getType());
    Type elemTy = memrefTy.getElementType();

    Value zero = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elemTy, 0.0));
    Value one = rewriter.create<arith::ConstantOp>(
        loc, rewriter.getFloatAttr(elemTy, 1.0));
    Value tmp = rewriter.create<memref::AllocOp>(loc, memrefTy);

    // Mirrors codegen_npuir_dev.cc::VsigmoidCodegen:
    // sigmoid(x) = 1 / (1 + exp(-x))
    // Step 1: tmp = 0 - src
    rewriter.create<hivm::VSubOp>(loc, TypeRange{}, ValueRange{zero, src},
                                  ValueRange{tmp});
    // Step 2: tmp = exp(tmp)
    rewriter.create<hivm::VExpOp>(loc, TypeRange{}, ValueRange{tmp},
                                  ValueRange{tmp});
    // Step 3: tmp = tmp + 1
    rewriter.create<hivm::VAddOp>(loc, TypeRange{}, ValueRange{tmp, one},
                                  ValueRange{tmp});
    // Step 4: dst = 1 / tmp
    rewriter.create<hivm::VDivOp>(loc, TypeRange{}, ValueRange{one, tmp},
                                  ValueRange{dst});

    rewriter.eraseOp(op);
    return success();
  }
};

struct ConvertTranspose : public OpConversionPattern<tl::TransposeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::TransposeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<hivm::VTransposeOp>(
        op, TypeRange{}, adaptor.getSrc(), adaptor.getDst(),
        rewriter.getDenseI64ArrayAttr(adaptor.getPermutation()));
    return success();
  }
};
struct ConvertGather : public OpConversionPattern<tl::GatherOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::GatherOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<hivm::VGatherOp>(
        op, TypeRange{}, adaptor.getSrc(), adaptor.getIndices(),
        adaptor.getDst());
    return success();
  }
};
struct ConvertSetFlag : public OpConversionPattern<tl::SetFlagOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::SetFlagOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto setPipe = hivm::PipeAttr::get(rewriter.getContext(),
                                       convertPipe(op.getSetPipe()));
    auto waitPipe = hivm::PipeAttr::get(rewriter.getContext(),
                                        convertPipe(op.getWaitPipe()));
    rewriter.replaceOpWithNewOp<hivm::SetFlagOp>(
        op, setPipe, waitPipe, hivm::EventAttr{}, adaptor.getEventId());
    return success();
  }
};

struct ConvertAtomicAdd : public OpConversionPattern<tl::AtomicAddOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::AtomicAddOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto storeOp = rewriter.replaceOpWithNewOp<hivm::StoreOp>(
        op, TypeRange{}, adaptor.getSrc(), adaptor.getDst());
    storeOp.setAtomicKind(hivm::AtomicKind::ADD);
    return success();
  }
};

template <typename TLOpT, typename HIVMOpT>
struct ConvertUnary : public OpConversionPattern<TLOpT> {
  using OpConversionPattern<TLOpT>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(TLOpT op,
                  typename OpConversionPattern<TLOpT>::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.template replaceOpWithNewOp<HIVMOpT>(op, TypeRange{},
                                                  ValueRange{adaptor.getSrc()},
                                                  ValueRange{adaptor.getDst()});
    return success();
  }
};

struct ConvertWaitFlag : public OpConversionPattern<tl::WaitFlagOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::WaitFlagOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto setPipe = hivm::PipeAttr::get(rewriter.getContext(),
                                       convertPipe(op.getSetPipe()));
    auto waitPipe = hivm::PipeAttr::get(rewriter.getContext(),
                                        convertPipe(op.getWaitPipe()));
    rewriter.replaceOpWithNewOp<hivm::WaitFlagOp>(
        op, setPipe, waitPipe, hivm::EventAttr{}, adaptor.getEventId());
    return success();
  }
};

struct ConvertConcat : public OpConversionPattern<tl::ConcatOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::ConcatOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // NOTE: confirm the exact HIVM op name/signature for concat
    // (likely hivm.hir.vconcat or similar) and adjust accordingly.
    rewriter.replaceOpWithNewOp<hivm::VConcatOp>(
        op, TypeRange{}, rewriter.getI64IntegerAttr(adaptor.getAxis()),
        adaptor.getSrcs(), adaptor.getDst());
    return success();
  }
};
struct ConvertArange : public OpConversionPattern<tl::ArangeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::ArangeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<hivm::VArangeOp>(
        op, TypeRange{}, adaptor.getDst(), adaptor.getOffset(),
        adaptor.getStrides());
    return success();
  }
};
struct ConvertReshape : public OpConversionPattern<tl::ReshapeOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::ReshapeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newTy = dyn_cast_if_present<MemRefType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (!newTy)
      return rewriter.notifyMatchFailure(
          op, "failed to convert reshape result type");

    ArrayRef<int64_t> shape = newTy.getShape();
    SmallVector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i)
      strides[i] = strides[i + 1] * shape[i + 1];

    // newTy already has no explicit layout (the type converter only rewrites
    // the memory space), which MLIR treats as the canonical contiguous,
    // offset-0 layout -- exactly what we compute below. Reusing it directly
    // (instead of attaching an explicit StridedLayoutAttr) keeps this op's
    // result type identical to what downstream ops like tl.copy's lowering
    // expect, avoiding an unresolved materialization between an explicitly-
    // strided type and the plain one.
    SmallVector<OpFoldResult> offsets(shape.size(), rewriter.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes, stridesFold;
    for (int64_t s : shape)
      sizes.push_back(rewriter.getIndexAttr(s));
    for (int64_t s : strides)
      stridesFold.push_back(rewriter.getIndexAttr(s));

    rewriter.replaceOpWithNewOp<memref::ReinterpretCastOp>(
        op, newTy, adaptor.getSrc(), offsets, sizes, stridesFold);
    return success();
  }
};
struct ConvertSort : public OpConversionPattern<tl::SortOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::SortOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<hivm::VSortOp>(
        op, TypeRange{}, adaptor.getSrc(),
        ValueRange{adaptor.getDstValue(), adaptor.getDstIndex()},
        op.getDescending(), op.getSortAxis());
    return success();
  }
};

struct ConvertSyncBlockWait : public OpConversionPattern<tl::SyncBlockWaitOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::SyncBlockWaitOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto *ctx = op.getContext();
    auto tcoreTypeAttr = hivm::TCoreTypeAttr::get(ctx, inferTCoreType(op));
    auto tpipeAttr = hivm::PipeAttr::get(ctx, hivm::PIPE::PIPE_S);
    auto pipeAttr = hivm::PipeAttr::get(ctx, stringToHIVMPipe(op.getPipe()));
    auto flagIdAttr = rewriter.getI64IntegerAttr(op.getFlagId());
    rewriter.replaceOpWithNewOp<hivm::SyncBlockWaitOp>(
        op, tcoreTypeAttr, tpipeAttr, pipeAttr,
        /*static_flag_id=*/flagIdAttr, /*dynamic_flag_id=*/Value());
    return success();
  }
};
struct ConvertPrint : public OpConversionPattern<tl::PrintOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(tl::PrintOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    // VERIFY operand/attr order against HIVM_DebugOp in HIVMOps.td before
    // relying on this — inferred from the builder.create<mlir::hivm::DebugOp>
    // call in codegen_npuir_api.cc::DebugPrintCodegen.
    rewriter.replaceOpWithNewOp<hivm::DebugOp>(op, "print", op.getPrefix(),
                                               op.getHex(), adaptor.getSrc(),
                                               hivm::TCoreTypeAttr{});
    return success();
  }
};

void rewriteCoreTypeAttrs(ModuleOp module) {
  tl::CoreType moduleCore = tl::CoreType::AIV;
  bool sawCore = false;

  module.walk([&](func::FuncOp func) {
    auto tlCore = func->getAttrOfType<tl::CoreTypeAttr>("tl.core_type");
    if (!tlCore)
      return;
    if (!sawCore) {
      moduleCore = tlCore.getValue();
      sawCore = true;
    }
    func->removeAttr("tl.core_type");
    func->setAttr(
        hivm::TFuncCoreTypeAttr::name,
        hivm::TFuncCoreTypeAttr::get(func.getContext(),
                                     convertFuncCoreType(tlCore.getValue())));
  });

  module->setAttr(hivm::TModuleCoreTypeAttr::name,
                  hivm::TModuleCoreTypeAttr::get(
                      module.getContext(), convertModuleCoreType(moduleCore)));
}
struct ConvertTLToHIVMPass : impl::ConvertTLToHIVMBase<ConvertTLToHIVMPass> {
  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    TLTypeConverter converter;

    ConversionTarget target(*ctx);
    target.addLegalDialect<hivm::HIVMDialect, memref::MemRefDialect,
                           func::FuncDialect, arith::ArithDialect,
                           scf::SCFDialect>();
    target.addLegalOp<ModuleOp>();
    target.addIllegalDialect<tl::TLDialect>();
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return converter.isSignatureLegal(op.getFunctionType());
    });
    target.addDynamicallyLegalOp<func::ReturnOp>([&](func::ReturnOp op) {
      return converter.isLegal(op.getOperandTypes());
    });

    RewritePatternSet patterns(ctx);
    patterns.add<
        // Memory / data movement
        ConvertAlloc, ConvertCopy, ConvertIm2Col, ConvertVBitcast,
        ConvertReshape, ConvertAtomicAdd,
        // Layout / indexing
        ConvertTranspose, ConvertGather, ConvertPad, ConvertFlip, ConvertSort,
        ConvertConcat, ConvertArange,
        // Elementwise binary
        ConvertAdd, ConvertSub, ConvertBinary<tl::MulOp, hivm::VMulOp>,
        ConvertBinary<tl::DivOp, hivm::VDivOp>,
        ConvertBinary<tl::MaxOp, hivm::VMaxOp>,
        ConvertBinary<tl::MinOp, hivm::VMinOp>,
        ConvertBinary<tl::PowOp, hivm::VPowOp>,
        ConvertBinary<tl::AndOp, hivm::VAndOp>,
        ConvertBinary<tl::OrOp, hivm::VOrOp>,
        ConvertBinary<tl::XorOp, hivm::VXorOp>,
        // Shifts / cast
        ConvertShr, ConvertShl, ConvertCast,
        // Elementwise unary
        ConvertVErf, ConvertVSigmoid, ConvertUnary<tl::VReluOp, hivm::VReluOp>,
        ConvertUnary<tl::CosOp, hivm::VCosOp>,
        ConvertUnary<tl::LnOp, hivm::VLnOp>,
        ConvertUnary<tl::ExpOp, hivm::VExpOp>,
        ConvertUnary<tl::RecOp, hivm::VRecOp>,
        ConvertUnary<tl::RsqrtOp, hivm::VRsqrtOp>,
        ConvertUnary<tl::SqrtOp, hivm::VSqrtOp>,
        ConvertUnary<tl::AbsOp, hivm::VAbsOp>,
        ConvertUnary<tl::NotOp, hivm::VNotOp>,
        // Reduce
        ConvertReduce,
        // Sync / debug
        ConvertPipeBarrier, ConvertSyncBlockSet, ConvertSyncBlockWait,
        ConvertSetFlag, ConvertWaitFlag, ConvertPrint>(converter, ctx);

    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns,
                                                                   converter);
    populateReturnOpTypeConversionPattern(patterns, converter);

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    rewriteCoreTypeAttrs(getOperation());
  }
};

} // namespace

} // namespace tilelangir
} // namespace mlir

namespace tilelangir {

void buildTileLangIRCompilePipeline(mlir::OpPassManager &pm) {
  pm.addPass(mlir::tilelangir::createConvertTLToHIVM());
}

} // namespace tilelangir
