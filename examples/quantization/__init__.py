"""Standalone NPUIR quantization examples adapted from TileOPs #31."""

from .ops import (
    FP8QuantFwdOp,
    FP8QuantPerBlockFwdOp,
    INT4QuantPerGroupFwdOp,
    INT8DequantPerBlockFwdOp,
    INT8DequantPerChannelFwdOp,
    INT8DequantPerTensorFwdOp,
    INT8QuantPerBlockFwdOp,
    INT8QuantPerChannelFwdOp,
    INT8QuantPerTensorFwdOp,
    SmoothQuantFwdOp,
)

__all__ = [
    "FP8QuantFwdOp",
    "FP8QuantPerBlockFwdOp",
    "INT4QuantPerGroupFwdOp",
    "INT8DequantPerBlockFwdOp",
    "INT8DequantPerChannelFwdOp",
    "INT8DequantPerTensorFwdOp",
    "INT8QuantPerBlockFwdOp",
    "INT8QuantPerChannelFwdOp",
    "INT8QuantPerTensorFwdOp",
    "SmoothQuantFwdOp",
]
