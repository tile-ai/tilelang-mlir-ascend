"""SmoothQuant activation preconditioning followed by per-row INT8 encoding."""

import torch

from .int8_quant import Granularity, quantize


def smooth_quant(
    x: torch.Tensor, smooth: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Divide by one factor per column in FP32 before computing row maxima.

    Broadcasting a (1,K) tensor would work numerically but would violate
    the one-dimensional interface of the original operator.
    """
    if smooth.shape != (x.shape[1],):
        raise ValueError("expected one smoothing factor per column")
    return quantize(x.float() / smooth, Granularity.CHANNEL)
