"""Asymmetric group quantization. The even column occupies the high nibble."""

import torch

from .common import GroupKernel


def validate_group_size(group_size: int) -> None:
    if type(group_size) is not int or group_size <= 0 or group_size % 2:
        raise ValueError("INT4 requires a positive even group_size")


def quantize_groups(
    w: torch.Tensor, group_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = w.shape
    if cols % group_size:
        raise ValueError("group_size must divide K")
    if not rows:
        return w.new_empty((0, cols // 2), dtype=torch.int8), w.new_empty(
            (0, 2), dtype=torch.float32
        )
    packed, params = GroupKernel()(w.float().reshape(-1, group_size), "int4")
    return packed.reshape(rows, cols // 2), params


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack signed bytes into adjacent signed codes for inspection.

    Use explicit int32 bitwise operations on NPU. Sign extend the low
    nibble by translating the unsigned range around its sign bit.
    """
    if packed.dtype != torch.int8 or packed.ndim != 2:
        raise ValueError("expected a rank-two signed INT8 packed matrix")
    words = packed.int()
    high = torch.bitwise_right_shift(words, 4)
    low = torch.bitwise_and(words, 15)
    signed_low = torch.where(low >= 8, low - 16, low)
    return torch.stack((high, signed_low), dim=-1).flatten(1).to(torch.int8)
