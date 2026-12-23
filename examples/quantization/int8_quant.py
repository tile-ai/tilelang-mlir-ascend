"""Symmetric INT8 quantization with one FP32 scale per logical group."""

from dataclasses import dataclass
from enum import Enum

import torch
import torch.nn.functional as F

from .common import GroupKernel


class Granularity(Enum):
    TENSOR = "tensor"
    CHANNEL = "channel"
    BLOCK = "block"


@dataclass(frozen=True)
class MatrixLayout:
    """Shared layout for encoding and decoding a two-dimensional matrix.

    A block is always contained in one row. Padding cannot introduce a
    larger absolute value, so zero is neutral for this reduction.
    """

    rows: int
    cols: int
    granularity: Granularity

    @property
    def scale_shape(self) -> tuple[int, ...]:
        if self.granularity is Granularity.TENSOR:
            return (1,)
        if self.granularity is Granularity.BLOCK:
            return (self.rows, (self.cols + 127) // 128)
        return (self.rows,)

    def groups(self, data: torch.Tensor) -> torch.Tensor:
        if self.granularity is Granularity.TENSOR:
            return data.reshape(1, -1)
        if self.granularity is Granularity.BLOCK:
            return F.pad(data, (0, -self.cols % 128)).reshape(-1, 128)
        return data

    def restore(self, data: torch.Tensor) -> torch.Tensor:
        return data.reshape(self.rows, -1)[:, : self.cols].contiguous()


def quantize(
    x: torch.Tensor, granularity: Granularity
) -> tuple[torch.Tensor, torch.Tensor]:
    layout = MatrixLayout(*x.shape, granularity)
    data = x.float()
    if not layout.rows:
        if granularity is Granularity.TENSOR:
            raise ValueError("empty tensor has no maximum")
        return x.to(torch.int8), data.new_empty(layout.scale_shape)
    q, scale = GroupKernel()(layout.groups(data), "int8")
    return layout.restore(q), scale.view(layout.scale_shape)
