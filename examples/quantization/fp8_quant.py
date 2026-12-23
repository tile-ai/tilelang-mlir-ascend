"""FP8 E4M3FN block and token layouts. Encoding ends with a device cast."""

import torch
import torch.nn.functional as F

from .common import GroupKernel

BLOCK = 128


def block_shape(rows: int, cols: int) -> tuple[int, int]:
    return (rows + BLOCK - 1) // BLOCK, (cols + BLOCK - 1) // BLOCK


def split_tiles(w: torch.Tensor) -> torch.Tensor:
    """Flatten a row-major grid of 128x128 tiles, not consecutive 16K strips."""
    m, k = w.shape
    height, width = block_shape(m, k)
    padded = F.pad(w.float(), (0, -k % BLOCK, 0, -m % BLOCK))
    tiles = padded.view(height, BLOCK, width, BLOCK).transpose(1, 2)
    return tiles.reshape(-1, BLOCK * BLOCK)


def merge_tiles(q: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    height, width = block_shape(rows, cols)
    tiles = q.view(height, width, BLOCK, BLOCK).transpose(1, 2)
    y = tiles.reshape(height * BLOCK, width * BLOCK)
    return y[:rows, :cols].contiguous()


def quantize_blocks(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    shape = block_shape(*w.shape)
    if not w.numel():
        return w.to(torch.float8_e4m3fn), w.new_empty(shape, dtype=torch.float32)
    q, scale = GroupKernel()(split_tiles(w), "fp8")
    values = merge_tiles(q, *w.shape)
    return values.to(torch.float8_e4m3fn), scale.view(shape)


def quantize_tokens(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Token mode returns scale first and floors the peak magnitude at 1e-4."""
    if not x.numel():
        return x.new_empty(x.shape[:-1], dtype=torch.float32), x.to(torch.float8_e4m3fn)
    codes, scale = GroupKernel()(x.float().reshape(-1, x.shape[-1]), "token")
    return scale.reshape(x.shape[:-1]), codes.reshape(x.shape).to(torch.float8_e4m3fn)
