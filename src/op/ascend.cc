// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file tl/op/ascend.cc
 *
 * Define ascend-related operators.
 */

#include "ascend.h"

#include <tvm/tir/builtin.h>
#include <tvm/tir/op.h>
#include <tvm/tir/op_attr_types.h>

#include "builtin.h"
#include "tvm/ir/expr.h"

namespace tvm {
namespace tl {

TVM_REGISTER_PASS_CONFIG_OPTION(kEnableAutoMultiBuffer, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kDisableHivmAutoInjectSync, Bool);
TVM_REGISTER_PASS_CONFIG_OPTION(kEnablePlanAndUpdateBufferAllocation, Bool);

using namespace tir;

namespace {

constexpr const char *kA5IndirectLoadFeature = "A5 SIMT indirect load phase 1";

bool IsSharedScope(const Buffer &buffer) {
  return buffer.scope() == "shared" || buffer.scope() == "shared.dyn";
}

void CheckRank1Region(const Array<Range> &range, const char *name) {
  ICHECK_EQ(range.size(), 1U)
      << kA5IndirectLoadFeature << ": expected " << name
      << " to be a 1D region, got rank " << range.size();
}

void CheckRank1Or2Region(const Array<Range> &range, const char *name) {
  ICHECK(range.size() == 1U || range.size() == 2U)
      << kA5IndirectLoadFeature << ": expected " << name
      << " to be a 1D or 2D region, got rank " << range.size();
}

bool IsGlobalOrSharedScope(const Buffer &buffer) {
  return buffer.scope() == "global" || IsSharedScope(buffer);
}

} // namespace

NpuirOperand NpuirOperand::FromExpr(const PrimExpr &expr,
                                    const BufferMap &vmap) {
  if (const auto *call = expr.as<CallNode>()) {
    // CallNode should be a tensor
    auto region = RegionOp(call->args, vmap);
    return NpuirOperand::Tensor(region.GetBuffer(), region.GetRanges());
  }
  if (expr.as<IntImm>() || expr.as<FloatImm>() || expr.as<tir::VarNode>() ||
      expr.as<tir::AddNode>() || expr.as<tir::SubNode>() ||
      expr.as<tir::MulNode>() || expr.as<tir::DivNode>() ||
      expr.as<tir::ModNode>() || expr.as<tir::MinNode>() ||
      expr.as<tir::MaxNode>()) {
    // If there are other types of nodes that need to be treated as scalars,
    // please add them here.
    return NpuirOperand::Scalar(expr);
  }
  LOG(FATAL) << "NpuirOperand::FromExpr cannot handle the expr with type of \""
             << expr->GetTypeKey() << '\"';
  __builtin_unreachable();
}

AscendCopy::AscendCopy(Array<PrimExpr> args, BufferMap vmap) : args_(args) {
  ICHECK(args.size() == 2 || args.size() == 3 || args.size() == 5)
      << "T.copy expects 2/3 legacy operands or 5 jump operands";
  if (args.size() == 5) {
    const auto *tag = args[2].as<StringImmNode>();
    ICHECK(tag && tag->value == "jump_v1") << "Unknown T.copy extension";
    ICHECK(args[3].dtype() == DataType::Int(64) &&
           args[4].dtype() == DataType::Int(64))
        << "T.copy jump requires int64 offset and pitch";
    has_jump = true;
    src_linear_offset = args[3];
    jump = args[4];
  }
  Array<Range> rgs[2];
  Buffer bf[2];
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);
}

NpuirBinaryOperator::NpuirBinaryOperator(Array<PrimExpr> args, BufferMap vmap) {
  ICHECK_GE(args.size(), 3U) << "Binary operator expects at least 3 inputs";
  src0_ = NpuirOperand::FromExpr(args[0], vmap);
  src1_ = NpuirOperand::FromExpr(args[1], vmap);
  dst_ = NpuirOperand::FromExpr(args[2], vmap);
}

#define NPUIR_BINARY_OP_REGISTER(OPNAME, opname)                               \
  TIR_REGISTER_TL_OP(Npuir##OPNAME, npuir_##opname)                            \
      .set_num_inputs(3)                                                       \
      .set_attr<TCallEffectKind>("TCallEffectKind",                            \
                                 Integer(CallEffectKind::kOpaque));

NPUIR_BINARY_OP_REGISTER(Add, add)
NPUIR_BINARY_OP_REGISTER(Sub, sub)
NPUIR_BINARY_OP_REGISTER(Mul, mul)
NPUIR_BINARY_OP_REGISTER(Div, div)
NPUIR_BINARY_OP_REGISTER(Max, max)
NPUIR_BINARY_OP_REGISTER(Min, min)
NPUIR_BINARY_OP_REGISTER(Or, or)
NPUIR_BINARY_OP_REGISTER(And, and)
NPUIR_BINARY_OP_REGISTER(Xor, xor)
NPUIR_BINARY_OP_REGISTER(Pow, pow)
NPUIR_BINARY_OP_REGISTER(Shl, shl)
NPUIR_BINARY_OP_REGISTER(FloorDiv, floordiv)

#define NPUIR_UNARY_OP_CTOR(OPNAME, opname)                                    \
  Npuir##OPNAME::Npuir##OPNAME(Array<PrimExpr> args, BufferMap vmap) {         \
    Array<Range> rgs[2];                                                       \
    Buffer bf[2];                                                              \
    for (int i = 0; i < 2; i++) {                                              \
      auto expr = args[i];                                                     \
      auto call = expr.as<CallNode>();                                         \
      ICHECK(call);                                                            \
      auto region = RegionOp(call->args, vmap);                                \
      rgs[i] = region.GetRanges();                                             \
      bf[i] = region.GetBuffer();                                              \
    }                                                                          \
    std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);                   \
    std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);     \
    op_name = "hivm.hir.v" #opname;                                            \
  }                                                                            \
  TIR_REGISTER_TL_OP(Npuir##OPNAME, npuir_##opname)                            \
      .set_num_inputs(2)                                                       \
      .set_attr<TCallEffectKind>("TCallEffectKind",                            \
                                 Integer(CallEffectKind::kOpaque));

NPUIR_UNARY_OP_CTOR(Exp, exp)
NPUIR_UNARY_OP_CTOR(Ln, ln)
NPUIR_UNARY_OP_CTOR(Relu, relu)
NPUIR_UNARY_OP_CTOR(Sigmoid, sigmoid)
NPUIR_UNARY_OP_CTOR(Sqrt, sqrt)
NPUIR_UNARY_OP_CTOR(Rsqrt, rsqrt)
NPUIR_UNARY_OP_CTOR(Abs, abs)
NPUIR_UNARY_OP_CTOR(Rec, rec)
NPUIR_UNARY_OP_CTOR(Not, not)
NPUIR_UNARY_OP_CTOR(Floor, floor)

NpuirBrc::NpuirBrc(Array<PrimExpr> args, BufferMap vmap) {
  in = args[0], out = args[1];
  Array<Range> rgs[2];
  Buffer bf[2];
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    if (!call && i == 0) {
      continue;
    } else {
      ICHECK(call);
    }
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);
}
TIR_REGISTER_TL_OP(NpuirBrc, npuir_brc)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

NpuirNd2nz::NpuirNd2nz(Array<PrimExpr> args, BufferMap vmap) {
  Array<Range> rgs[2];
  Buffer bf[2];
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);

  dst_continuous = args[2].as<Bool>().value();
}

NpuirNz2nd::NpuirNz2nd(Array<PrimExpr> args, BufferMap vmap) {
  Array<Range> rgs[2];
  Buffer bf[2];
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);
}

NpuirFixpipe::NpuirFixpipe(Array<PrimExpr> args, BufferMap vmap) {
  ICHECK(args.size() == 5 || args.size() == 6)
      << "npuir_store_fixpipe expects 5 legacy or 6 extended arguments";
  if (args.size() == 6) {
    const auto *flag = args[5].as<IntImmNode>();
    ICHECK(flag && (flag->value == 0 || flag->value == 2 || flag->value == 3))
        << "Fixpipe unit_flag must be a compile-time constant 0, 2, or 3";
    unit_flag = flag->value;
  }
  Array<Range> rgs[2];
  Buffer bf[2];
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);

  enable_nz2nd = args[2].as<Bool>().value();
  channel_split = args[3].as<Bool>().value();
  pre_relu_mode = args[4].as<IntImm>().value()->value;
}

NpuirDot::NpuirDot(Array<PrimExpr> args, BufferMap vmap) {
  ICHECK(args.size() == 6 || args.size() == 10)
      << "npuir_dot expects 6 legacy or 10 extended arguments";
  if (args.size() == 10) {
    const auto *event0 = args[7].as<IntImmNode>();
    const auto *event1 = args[8].as<IntImmNode>();
    const auto *flag = args[9].as<IntImmNode>();
    ICHECK(event0 && event1 && flag)
        << "GEMM events and unit_flag must be compile-time integers";
    l0_sync_event0 = event0->value;
    l0_sync_event1 = event1->value;
    unit_flag = flag->value;
    ICHECK(unit_flag == -1 || unit_flag == 0 || unit_flag == 2 ||
           unit_flag == 3);
    if (l0_sync_event0 != -1 || l0_sync_event1 != -1) {
      ICHECK(l0_sync_event0 >= 0 && l0_sync_event0 <= 7 &&
             l0_sync_event1 >= 0 && l0_sync_event1 <= 7 &&
             l0_sync_event0 != l0_sync_event1);
      ICHECK(args[6].dtype() == DataType::Int(64));
      kloop_db_cond = args[6];
    }
  }
  Array<Range> rgs[3];
  Buffer bf[3];
  for (int i = 0; i < 3; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src0, this->src1, this->dst) = std::tie(bf[0], bf[1], bf[2]);
  std::tie(this->src0_range, this->src1_range, this->dst_range) =
      std::tie(rgs[0], rgs[1], rgs[2]);
  initC = args[3];
  a_transpose = args[4].as<Bool>().value();
  b_transpose = args[5].as<Bool>().value();
}

NpuirPipeBarrier::NpuirPipeBarrier(Array<PrimExpr> args, BufferMap vmap) {
  pipe_type = args[0].as<StringImm>().value()->value;
}

NpuirSetFlag::NpuirSetFlag(Array<PrimExpr> args, BufferMap vmap) {
  pipe1 = args[0].as<StringImm>().value()->value;
  pipe2 = args[1].as<StringImm>().value()->value;
  event_id = args[2];
}

NpuirWaitFlag::NpuirWaitFlag(Array<PrimExpr> args, BufferMap vmap) {
  pipe1 = args[0].as<StringImm>().value()->value;
  pipe2 = args[1].as<StringImm>().value()->value;
  event_id = args[2];
}

NpuirSyncBlock::NpuirSyncBlock(Array<PrimExpr> args, BufferMap vmap) {
  mode = static_cast<SyncBlockMode>(args[0].as<IntImm>().value()->value);
  pipe_type = args[1].as<StringImm>().value()->value;
  flag_id = args[2];
}

NpuirSyncBlockSet::NpuirSyncBlockSet(Array<PrimExpr> args, BufferMap vmap) {
  mode = static_cast<SyncBlockMode>(args[0].as<IntImm>().value()->value);
  pipe_type = args[1].as<StringImm>().value()->value;
  flag_id = args[2];
}

NpuirSyncBlockWait::NpuirSyncBlockWait(Array<PrimExpr> args, BufferMap vmap) {
  pipe_type = args[0].as<StringImm>().value()->value;
  flag_id = args[1];
}

NpuirCast::NpuirCast(Array<PrimExpr> args, BufferMap vmap) {
  Array<Range> rgs[2];
  Buffer bf[2];
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);

  round_mode = args[2].as<StringImmNode>()->value;
}

NpuirReduce::NpuirReduce(Array<PrimExpr> args, BufferMap vmap) {
  Array<Range> rgs[2];
  Buffer bf[2];
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);

  std::string str_reduce_dims = args[2].as<StringImmNode>()->value;
  std::stringstream ss(str_reduce_dims);
  std::string dim;
  int src_rank = static_cast<int>(src->shape.size());
  while (std::getline(ss, dim, ',')) {
    int axis = std::stoi(dim);
    if (axis < 0) {
      axis += src_rank;
    }
    reduce_dims.push_back(axis);
  }

  reduce_mode = args[3].as<StringImmNode>()->value;
}

NpuirCumsum::NpuirCumsum(Array<PrimExpr> args, BufferMap vmap) {
  Array<Range> rgs[2];
  Buffer bf[2];
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);

  std::string str_cum_dims = args[2].as<StringImmNode>()->value;
  std::stringstream ss(str_cum_dims);
  std::string dim;
  while (std::getline(ss, dim, ',')) {
    cum_dims.push_back(std::stoi(dim));
  }
  reverse = args[3].as<Bool>().value();
}

NpuirSort::NpuirSort(Array<PrimExpr> args, BufferMap vmap) {
  Array<Range> rgs[3];
  Buffer bf[3];
  for (int i = 0; i < 3; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src, this->dst_value, this->dst_index) =
      std::tie(bf[0], bf[1], bf[2]);
  std::tie(this->src_range, this->dst_value_range, this->dst_index_range) =
      std::tie(rgs[0], rgs[1], rgs[2]);

  descending = args[3].as<Bool>().value();
  sort_axis = args[4].as<IntImmNode>()->value;
}

NpuirSetAtomic::NpuirSetAtomic(Array<PrimExpr> args, BufferMap vmap) {
  ICHECK_EQ(args.size(), 2U);
  ICHECK(args[0].as<StringImmNode>() && args[1].as<StringImmNode>())
      << "set_atomic requires constant kind and dtype strings";
  kind = args[0].as<StringImmNode>()->value;
  dtype = args[1].as<StringImmNode>()->value;
  ICHECK(kind == "add" || kind == "max" || kind == "min" || kind == "none")
      << "Unsupported atomic kind: " << kind;
  ICHECK(dtype == "float16" || dtype == "float32" || dtype == "bfloat16" ||
         dtype == "int8" || dtype == "int16" || dtype == "int32")
      << "Unsupported atomic dtype: " << dtype;
}

NpuirMrgSort::NpuirMrgSort(Array<PrimExpr> args, BufferMap vmap) {
  ICHECK_EQ(args.size(), 12);
  for (int i = 0; i < 5; ++i) {
    const auto *call = args[i].as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    buffers[i] = region.GetBuffer();
    ranges[i] = region.GetRanges();
  }
  for (int i = 0; i < 4; ++i) {
    ICHECK(args[i + 5].as<IntImmNode>());
    lengths[i] = args[i + 5].as<IntImmNode>()->value;
  }
  ICHECK(args[9].as<IntImmNode>());
  ICHECK(args[10].as<IntImmNode>());
  valid = args[9].as<IntImmNode>()->value;
  repeats = args[10].as<IntImmNode>()->value;
  suspended = args[11].as<Bool>().value();
}

NpuirSort32::NpuirSort32(Array<PrimExpr> args, BufferMap vmap) {
  ICHECK_EQ(args.size(), 4);
  for (int i = 0; i < 3; ++i) {
    const auto *call = args[i].as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    buffers[i] = region.GetBuffer();
    ranges[i] = region.GetRanges();
  }
  ICHECK(args[3].as<IntImmNode>());
  repeats = args[3].as<IntImmNode>()->value;
}

NpuirExtractPairs::NpuirExtractPairs(Array<PrimExpr> args, BufferMap vmap) {
  ICHECK_EQ(args.size(), 3);
  for (int i = 0; i < 3; ++i) {
    const auto *call = args[i].as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    buffers[i] = region.GetBuffer();
    ranges[i] = region.GetRanges();
  }
}

NpuirAtomicAdd::NpuirAtomicAdd(Array<PrimExpr> args, BufferMap vmap) {
  Array<Range> rgs[2];
  Buffer bf[2];
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->dst, this->src) = std::tie(bf[0], bf[1]);
  std::tie(this->dst_range, this->src_range) = std::tie(rgs[0], rgs[1]);
}

NpuirSelect::NpuirSelect(Array<PrimExpr> args, BufferMap vmap) {
  ICHECK_EQ(args.size(), 4U);
  Array<Range> rgs[4];
  Buffer bf[4];
  for (int i = 0; i < 4; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    if ((i == 1 || i == 2) && (!call || call->op != Op::Get("tl.region"))) {
      ICHECK(expr.dtype().is_float() || expr.dtype().is_bfloat16() ||
             expr.dtype().is_int() || expr.dtype().is_uint())
          << "vselect scalar must have a numeric type";
      if (i == 1)
        src0_scalar = expr;
      else
        src1_scalar = expr;
      continue;
    }
    ICHECK(call) << "vselect condition and output must be tensor regions";
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->cond, this->src0, this->src1, this->dst) =
      std::tie(bf[0], bf[1], bf[2], bf[3]);
  std::tie(this->cond_range, this->src0_range, this->src1_range,
           this->dst_range) = std::tie(rgs[0], rgs[1], rgs[2], rgs[3]);
}

NpuirCmp::NpuirCmp(Array<PrimExpr> args, BufferMap vmap) {
  Array<Range> rgs[4];
  Buffer bf[4];
  for (int i = 0; i < 3; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src0, this->src1, this->dst) = std::tie(bf[0], bf[1], bf[2]);
  std::tie(this->src0_range, this->src1_range, this->dst_range) =
      std::tie(rgs[0], rgs[1], rgs[2]);
  cmp_mod = args[3].as<StringImm>().value()->value;
}

NpuirShr::NpuirShr(Array<PrimExpr> args, BufferMap vmap) {
  Array<Range> rgs[4];
  Buffer bf[4];
  for (int i = 0; i < 3; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
  }
  std::tie(this->src0, this->src1, this->dst) = std::tie(bf[0], bf[1], bf[2]);
  std::tie(this->src0_range, this->src1_range, this->dst_range) =
      std::tie(rgs[0], rgs[1], rgs[2]);
  round = args[3].as<Bool>().value();
}

NpuirDevicePrintVar::NpuirDevicePrintVar(Array<PrimExpr> args, BufferMap vmap) {
  src = args[0];
  prefix = args[1].as<StringImmNode>()->value;
  hex = args[2].as<Bool>().value();
}

NpuirDevicePrintBuf::NpuirDevicePrintBuf(Array<PrimExpr> args, BufferMap vmap) {
  Array<Range> rg;
  Buffer bf;
  auto expr = args[0];
  auto call = expr.as<CallNode>();
  ICHECK(call);
  auto region = RegionOp(call->args, vmap);
  rg = region.GetRanges();
  bf = region.GetBuffer();
  this->src = bf;
  this->src_range = rg;

  prefix = args[1].as<StringImmNode>()->value;
  hex = args[2].as<Bool>().value();
}

#define NPUIR_GEN_BUF(arg)                                                     \
  Array<Range> rg;                                                             \
  Buffer bf;                                                                   \
  auto expr = arg;                                                             \
  auto call = expr.as<CallNode>();                                             \
  ICHECK(call);                                                                \
  auto region = RegionOp(call->args, vmap);                                    \
  rg = region.GetRanges();                                                     \
  bf = region.GetBuffer();

#define NPUIR_SRC_DST_BUF                                                      \
  Array<Range> rgs[2];                                                         \
  Buffer bf[2];                                                                \
  for (int i = 0; i < 2; i++) {                                                \
    auto expr = args[i];                                                       \
    auto call = expr.as<CallNode>();                                           \
    ICHECK(call);                                                              \
    auto region = RegionOp(call->args, vmap);                                  \
    rgs[i] = region.GetRanges();                                               \
    bf[i] = region.GetBuffer();                                                \
  }                                                                            \
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);                     \
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);

#define NPUIR_LIST_PARAM(list_param, arg_pos)                                  \
  std::string str_##list_param = args[arg_pos].as<StringImmNode>()->value;     \
  std::stringstream ss_##list_param(str_##list_param);                         \
  std::string num_##list_param;                                                \
  while (std::getline(ss_##list_param, num_##list_param, ',')) {               \
    list_param.push_back(std::stoi(num_##list_param));                         \
  }

NpuirGather::NpuirGather(Array<PrimExpr> args, BufferMap vmap) {
  NPUIR_SRC_DST_BUF

  Array<Range> range;
  Buffer buffer;
  auto expr = args[2];
  auto call = expr.as<CallNode>();
  ICHECK(call);
  auto region = RegionOp(call->args, vmap);
  range = region.GetRanges();
  buffer = region.GetBuffer();
  this->indices = buffer;
  this->indices_range = range;
}

NpuirIndirectLoad::NpuirIndirectLoad(Array<PrimExpr> args, BufferMap vmap) {
  ICHECK_EQ(args.size(), 4U)
      << kA5IndirectLoadFeature
      << ": expected 4 arguments "
         "(src_gm_region, indices_ub_region, dst_ub_region, valid_extent), got "
      << args.size();

  Array<Range> rgs[3];
  Buffer bf[3];
  constexpr const char *kArgNames[3] = {"src_gm_region", "indices_ub_region",
                                        "dst_ub_region"};
  for (int i = 0; i < 3; ++i) {
    auto call = args[i].as<CallNode>();
    ICHECK(call) << kA5IndirectLoadFeature << ": expected " << kArgNames[i]
                 << " to be a tl.region call";
    auto region = RegionOp(call->args, vmap);
    rgs[i] = region.GetRanges();
    bf[i] = region.GetBuffer();
    if (i == 2) {
      CheckRank1Region(rgs[i], kArgNames[i]);
    } else {
      CheckRank1Or2Region(rgs[i], kArgNames[i]);
    }
  }

  std::tie(this->src, this->indices_ub, this->dst_ub) =
      std::tie(bf[0], bf[1], bf[2]);
  std::tie(this->src_range, this->indices_ub_range, this->dst_ub_range) =
      std::tie(rgs[0], rgs[1], rgs[2]);
  this->valid_extent = args[3];

  ICHECK(this->valid_extent.defined())
      << kA5IndirectLoadFeature << ": valid_extent must be defined";
  ICHECK(IsGlobalOrSharedScope(this->src))
      << kA5IndirectLoadFeature
      << ": expected src buffer in global/shared/shared.dyn scope, got "
      << this->src.scope();
  ICHECK(IsGlobalOrSharedScope(this->indices_ub))
      << kA5IndirectLoadFeature
      << ": expected indices buffer in global/shared/shared.dyn scope, got "
      << this->indices_ub.scope();
  ICHECK(IsSharedScope(this->dst_ub))
      << kA5IndirectLoadFeature
      << ": expected dst buffer in shared/shared.dyn scope, got "
      << this->dst_ub.scope()
      << ". Materialize indirect-load results into alloc_shared before T.copy "
         "writes back to GM.";
  ICHECK(this->src->dtype == DataType::Float(32))
      << kA5IndirectLoadFeature << ": expected src dtype float32, got "
      << this->src->dtype;
  ICHECK(this->indices_ub->dtype == DataType::Int(32))
      << kA5IndirectLoadFeature << ": expected IDX_UB dtype int32, got "
      << this->indices_ub->dtype;
  ICHECK(this->dst_ub->dtype == this->src->dtype)
      << kA5IndirectLoadFeature << ": expected O_UB dtype to match src dtype "
      << this->src->dtype << ", got " << this->dst_ub->dtype;
}

NpuirArange::NpuirArange(Array<PrimExpr> args, BufferMap vmap) {
  NPUIR_GEN_BUF(args[0])
  this->dst = bf;
  this->dst_range = rg;

  int stride_num = args.size() - 2;
  strides.reserve(stride_num);

  for (int i = 0; i < stride_num; ++i) {
    strides.push_back(args[1 + i]);
  }

  this->offset = args.back();
}

NpuirConcat::NpuirConcat(Array<PrimExpr> args, BufferMap vmap) {
  this->dim = args[0].as<IntImm>().value()->value;

  NPUIR_GEN_BUF(args[1])
  this->dst = bf;
  this->dst_range = rg;

  size_t n_srcs = args.size() - 2;
  for (size_t i = 0; i < n_srcs; i++) {
    NPUIR_GEN_BUF(args[2 + i])
    this->srcs.push_back(bf);
    this->srcs_range.push_back(rg);
  }
}

NpuirPad::NpuirPad(Array<PrimExpr> args, BufferMap vmap) {
  NPUIR_SRC_DST_BUF

  this->pad_value = args[2];

  this->pad_dim = args[3].as<IntImm>().value()->value;

  NPUIR_LIST_PARAM(s_low, 4)
  NPUIR_LIST_PARAM(s_high, 5)

  int num_dynamic_low = args[6].as<IntImm>().value()->value;
  int num_dynamic = args.size() - 7;
  for (int i = 0; i < num_dynamic; i++) {
    if (i < num_dynamic_low) {
      this->low.push_back(args[7 + i]);
    } else {
      this->high.push_back(args[7 + i]);
    }
  }
}

NpuirFlip::NpuirFlip(Array<PrimExpr> args, BufferMap vmap) {
  NPUIR_SRC_DST_BUF

  this->axis = args[2].as<IntImm>().value()->value;
}

NpuirBitcast::NpuirBitcast(Array<PrimExpr> args, BufferMap vmap) {
  NPUIR_GEN_BUF(args[0])
  this->src = bf;
  this->src_range = rg;
  this->dtype = args[1].as<StringImmNode>()->value;
  ;
}

NpuirReshape::NpuirReshape(Array<PrimExpr> args, BufferMap vmap) {
  Buffer bf[2];
  Array<Range> rgs[2];
  for (int i = 0; i < 2; i++) {
    auto expr = args[i];
    auto call = expr.as<CallNode>();
    ICHECK(call);
    auto region = RegionOp(call->args, vmap);
    bf[i] = region.GetBuffer();
    rgs[i] = region.GetRanges();
  }
  std::tie(this->src, this->dst) = std::tie(bf[0], bf[1]);
  std::tie(this->src_range, this->dst_range) = std::tie(rgs[0], rgs[1]);

  for (const auto &r : this->src_range) {
    src_shape.push_back(r->extent);
  }
  for (const auto &r : this->dst_range) {
    dst_shape.push_back(r->extent);
  }
}

NpuirTranspose::NpuirTranspose(Array<PrimExpr> args, BufferMap vmap){
    NPUIR_SRC_DST_BUF NPUIR_LIST_PARAM(permutation, 2)}

NpuirInterleave::NpuirInterleave(Array<PrimExpr> args, BufferMap vmap) {
  this->channel_nums = args[0].as<IntImm>().value()->value;

  NPUIR_GEN_BUF(args[1])
  this->dst = bf;
  this->dst_range = rg;

  size_t n_srcs = args.size() - 2;
  for (size_t i = 0; i < n_srcs; i++) {
    NPUIR_GEN_BUF(args[2 + i])
    this->srcs.push_back(bf);
    this->srcs_range.push_back(rg);
  }
}

NpuirDeinterleave::NpuirDeinterleave(Array<PrimExpr> args, BufferMap vmap) {
  this->channel_nums = args[0].as<IntImm>().value()->value;
  this->index_mode = args[1].as<StringImmNode>()->value;

  NPUIR_GEN_BUF(args[2])
  this->src = bf;
  this->src_range = rg;

  size_t n_dsts = args.size() - 3;
  for (size_t i = 0; i < n_dsts; i++) {
    NPUIR_GEN_BUF(args[3 + i])
    this->dsts.push_back(bf);
    this->dsts_range.push_back(rg);
  }
}

NpuirVCos::NpuirVCos(Array<PrimExpr> args, BufferMap vmap) {
  NPUIR_GEN_BUF(args[0])
  this->dst = bf;
  this->dst_range = rg;

  size_t n_srcs = args.size() - 1;
  for (size_t i = 0; i < n_srcs; i++) {
    NPUIR_GEN_BUF(args[i + 1])
    this->srcs.push_back(bf);
    this->srcs_range.push_back(rg);
  }
}

NpuirVSin::NpuirVSin(Array<PrimExpr> args, BufferMap vmap) {
  NPUIR_GEN_BUF(args[0])
  this->dst = bf;
  this->dst_range = rg;

  size_t n_srcs = args.size() - 1;
  for (size_t i = 0; i < n_srcs; i++) {
    NPUIR_GEN_BUF(args[i + 1])
    this->srcs.push_back(bf);
    this->srcs_range.push_back(rg);
  }
}

NpuirVErf::NpuirVErf(Array<PrimExpr> args, BufferMap vmap) {
  NPUIR_GEN_BUF(args[0])
  this->dst = bf;
  this->dst_range = rg;

  size_t n_srcs = args.size() - 1;
  for (size_t i = 0; i < n_srcs; i++) {
    NPUIR_GEN_BUF(args[i + 1])
    this->srcs.push_back(bf);
    this->srcs_range.push_back(rg);
  }
}

NpuirVTanh::NpuirVTanh(Array<PrimExpr> args, BufferMap vmap) {
  NPUIR_GEN_BUF(args[0])
  this->dst = bf;
  this->dst_range = rg;

  size_t n_srcs = args.size() - 1;
  for (size_t i = 0; i < n_srcs; i++) {
    NPUIR_GEN_BUF(args[i + 1])
    this->srcs.push_back(bf);
    this->srcs_range.push_back(rg);
  }
}

TIR_REGISTER_TL_OP(AscendCopy, ascend_copy)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirDot, npuir_dot)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirNd2nd, npuir_copy_nd2nd)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirNd2nz, npuir_load_nd2nz)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirNz2nd, npuir_store_nz2nd)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirFixpipe, npuir_store_fixpipe)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirSyncBlockSet, npuir_sync_block_set)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirSyncBlockWait, npuir_sync_block_wait)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirSyncBlock, npuir_sync_block)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirPipeBarrier, npuir_pipe_barrier)
    .set_num_inputs(1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirSetFlag, npuir_set_flag)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirWaitFlag, npuir_wait_flag)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirCast, npuir_cast)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirReduce, npuir_reduce)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirCumsum, npuir_cumsum)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirSort, npuir_sort)
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirSetAtomic, npuir_set_atomic)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirMrgSort, vmrgsort)
    .set_num_inputs(12)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirSort32, vsort32)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirExtractPairs, vextract_pairs)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirAtomicAdd, npuir_atomic_add)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirSelect, npuir_select)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirCmp, npuir_cmp)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirShr, npuir_shr)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirDevicePrintVar, npuir_debug_print_var)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirDevicePrintBuf, npuir_debug_print_buffer_value)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirGather, npuir_gather)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirIndirectLoad, npuir_indirect_load)
    .set_num_inputs(4)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirTranspose, npuir_transpose)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirInterleave, npuir_interleave)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirDeinterleave, npuir_deinterleave)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirArange, npuir_arange)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirConcat, npuir_concat)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirPad, npuir_pad)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirFlip, npuir_flip)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirBitcast, npuir_bitcast)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirVCos, npuir_vcos)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirVSin, npuir_vsin)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirVErf, npuir_verf)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirVTanh, npuir_vtanh)
    .set_num_inputs(-1)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_OP(NpuirReshape, npuir_reshape)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));
} // namespace tl
} // namespace tvm
