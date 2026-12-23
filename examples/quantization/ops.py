"""Public entry points for the ten Ascend operators from TileOPs #31."""

import torch

from .fp8_quant import quantize_blocks, quantize_tokens
from .int4_quant import quantize_groups, validate_group_size
from .int8_dequant import dequantize
from .int8_quant import Granularity, quantize
from .smooth_quant import smooth_quant

FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate(x: torch.Tensor, *, rank: int = 2, codes: bool = False) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError("input must be a torch.Tensor")
    if x.ndim != rank:
        raise ValueError(f"expected rank {rank}, got {x.ndim}")
    if x.size(-1) == 0:
        raise ValueError("expected positive width")
    if codes:
        if x.dtype != torch.int8:
            raise ValueError("expected INT8 codes")
    elif x.dtype not in FLOAT_DTYPES:
        raise ValueError("expected float16, bfloat16 or float32 input")


def _check_aux(x: torch.Tensor, aux: torch.Tensor) -> None:
    if not isinstance(aux, torch.Tensor):
        raise TypeError("parameter must be a torch.Tensor")
    if aux.device != x.device or aux.dtype != torch.float32:
        raise ValueError("expected FP32 parameters on the input device")


class INT8QuantPerTensorFwdOp:
    """Encode an entire [M,K] matrix with one FP32 scale of shape [1]."""

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _validate(x)
        return quantize(x, Granularity.TENSOR)


class INT8QuantPerChannelFwdOp:
    """Encode each row independently. The output scales have shape [M]."""

    def __call__(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _validate(w)
        return quantize(w, Granularity.CHANNEL)


class INT8QuantPerBlockFwdOp:
    """Quantize row segments of up to 128 elements with no cross-row carry."""

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _validate(x)
        return quantize(x, Granularity.BLOCK)


class _Dequantize:
    granularity: Granularity

    def __init__(self, out_dtype: torch.dtype = torch.float16):
        if out_dtype not in FLOAT_DTYPES:
            raise ValueError("invalid dequantization dtype")
        self.out_dtype = out_dtype

    def __call__(self, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        _validate(q, codes=True)
        _check_aux(q, scale)
        return dequantize(q, scale, self.granularity, self.out_dtype)


class INT8DequantPerTensorFwdOp(_Dequantize):
    """Apply the single scale in a length-one FP32 tensor."""

    granularity = Granularity.TENSOR


class INT8DequantPerChannelFwdOp(_Dequantize):
    """Apply one scale per row. A column vector is not accepted."""

    granularity = Granularity.CHANNEL


class INT8DequantPerBlockFwdOp(_Dequantize):
    """Map scale[m,k//128] to each code in an [M,K] matrix."""

    granularity = Granularity.BLOCK


class INT4QuantPerGroupFwdOp:
    """Return signed packed bytes and FP32 [scale,offset] pairs in row order."""

    def __init__(self, group_size: int = 128):
        validate_group_size(group_size)
        self.group_size = group_size

    def __call__(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _validate(w)
        return quantize_groups(w, self.group_size)


class FP8QuantPerBlockFwdOp:
    """Return E4M3FN codes followed by a two-dimensional grid of tile scales."""

    def __call__(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _validate(w)
        return quantize_blocks(w)


class FP8QuantFwdOp:
    """Return (scale, codes) for [batch, sequence, groups, index_dim] input."""

    def __call__(self, input_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _validate(input_tensor, rank=4)
        return quantize_tokens(input_tensor)


class SmoothQuantFwdOp:
    """Divide each column by its FP32 smoothing factor, then quantize each row."""

    def __call__(
        self, x: torch.Tensor, smooth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate(x)
        _check_aux(x, smooth)
        return smooth_quant(x, smooth)
