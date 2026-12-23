"""Apply the FP32 scale before converting to the requested output dtype."""

import torch

from .common import GroupKernel
from .int8_quant import Granularity, MatrixLayout


def dequantize(
    q: torch.Tensor,
    scale: torch.Tensor,
    granularity: Granularity,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Restore the original K after decoding a possibly padded last block."""
    layout = MatrixLayout(*q.shape, granularity)
    if scale.shape != layout.scale_shape:
        raise ValueError(
            f"expected scale shape {layout.scale_shape}, got {tuple(scale.shape)}"
        )
    if not layout.rows:
        return q.to(out_dtype)
    y = GroupKernel()(layout.groups(q), "decode", scale)
    return layout.restore(y).to(out_dtype)
