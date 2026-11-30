"""Per-K-block boundary extrema used for FlashMask tile pruning (NPU 950).

Aligned with ``flashmask_tilelang_910b/block_metadata.py``: a device-side
torch reduction keeps every bound column's per-key-block ``(max, min)``
extrema ``[B, Hmask, nkb, 2, D]``; ``compute_block_ranges`` derives the
host-facing live-tile spans from the extrema, and the attention kernels
run the whole-block keep test in-kernel (``_block_keep``) on the same
extrema tensor.  The interval values are positions < 2**24, so the fp32
round trip is exact.
"""

from __future__ import annotations

import torch


def get_block_metadata_kernel(
    batch: int,
    mask_heads: int,
    mask_dim: int,
    block_n: int = 64,
):
    """Return a launcher computing per-block bound extrema with torch ops.

    ``batch``/``mask_heads``/``mask_dim`` are unused (kept for call-site
    compatibility with the 910B package): the launcher specializes purely
    on ``bounds_bd``'s shape.
    """

    def launch(bounds_bd: torch.Tensor) -> torch.Tensor:
        """Bound-major ``[B, Hmask, D, Sk]`` -> ``[B, Hmask, nkb, 2, D]``."""
        batch_, mask_heads_, mask_dim_, seq_k = bounds_bd.shape
        if seq_k % block_n:
            raise ValueError("padded key length must be divisible by block_n")
        # Row 0 = per-column max, row 1 = min, fp32.
        blocks = bounds_bd.view(
            batch_, mask_heads_, mask_dim_, seq_k // block_n, block_n
        )
        max_e = blocks.amax(-1).permute(0, 1, 3, 2)
        min_e = blocks.amin(-1).permute(0, 1, 3, 2)
        return torch.stack((max_e, min_e), dim=3).float()

    return launch


def _tile_grid(
    metadata: torch.Tensor,
    seqlen_q: int,
    block_m: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Q-tile row ranges ``[B, Hmask, nqb]`` (min, max) as int64."""
    batch, mask_heads, nkb = metadata.shape[:3]
    device = metadata.device
    nqb = seqlen_q // block_m
    q0 = torch.arange(nqb, device=device, dtype=torch.int64) * block_m
    q_min = q0.view(1, 1, nqb).expand(batch, mask_heads, nqb)
    q_max = (
        torch.minimum(
            q0 + block_m,
            torch.tensor(seqlen_q, device=device, dtype=torch.int64),
        )
        - 1
    ).view(1, 1, nqb).expand(batch, mask_heads, nqb)
    return q_min, q_max, nqb


def compute_block_ranges(
    bounds_bd: torch.Tensor,
    seqlen_q: int,
    block_m: int,
    block_n: int,
    causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Live tile spans from per-block bound extrema.

    Args:
        bounds_bd: Bound-major intervals ``[B, Hmask, D, Sk]`` int32 (the
            external key-major layout transposed; already padded so ``Sk``
            is a whole ``block_n``).
        seqlen_q: (Padded) query length; q tiles follow the kernels'
            ``block_m`` tiling.
        block_m: Query tile size shared with the kernels.
        block_n: Key block size shared with the kernels.
        causal: Must be False (the 950 kernels support the non-causal
            interval layout only).

    Returns:
        ``(k_ranges, q_ranges, metadata)`` where ``k_ranges`` is
        ``[B, Hmask, nqb, 2]`` int32 inclusive ``[first_kb, last_kb]`` per
        q tile, ``q_ranges`` is ``[B, Hmask, nkb, 2]`` int32 inclusive
        ``[first_qb, last_qb]`` per key block — empty spans are
        ``(n, -1)`` (the kernels treat ``hi < 0`` as a dead span) — and
        ``metadata`` is the raw per-block extrema
        ``[B, Hmask, nkb, 2, D]`` float32 (row 0 = per-column max, row 1
        = min) handed to the attention kernels for their in-kernel
        whole-block fast-path test.  Spans are a sound
        over-approximation of the exact live set: a block left live that
        is actually fully dead only runs the mask chain (its pairs are
        masked anyway), never changes the output.
    """
    if bounds_bd.ndim != 4:
        raise ValueError("bounds must be rank-4 [B, Hmask, D, Sk]")
    if causal:
        raise ValueError("the 950 kernels support only non-causal masks")
    device = bounds_bd.device
    batch, mask_heads, mask_dim, seq_k = bounds_bd.shape

    launch = get_block_metadata_kernel(batch, mask_heads, mask_dim, block_n)
    metadata = launch(bounds_bd)

    # D=2 noncausal interval: allowed q per key = [b1, b0).  Per-block
    # aggregates (910b): Lmin = min(b1), Umax = max(b0) - 1.
    bmax = metadata[:, :, :, 0, :].to(torch.int64)
    bmin = metadata[:, :, :, 1, :].to(torch.int64)
    l_min = bmin[..., 1]  # [B, Hm, nkb]
    u_max = bmax[..., 0] - 1

    q_min, q_max, nqb = _tile_grid(metadata, seqlen_q, block_m)
    nkb = metadata.shape[2]

    # live[m, kb] = Lmin <= q_max(m) and Umax >= q_min(m)
    live = (l_min[:, :, None, :] <= q_max[:, :, :, None]) & (
        u_max[:, :, None, :] >= q_min[:, :, :, None]
    )
    kidx = torch.arange(nkb, device=device, dtype=torch.int64).view(
        1, 1, 1, nkb
    )
    qidx = torch.arange(nqb, device=device, dtype=torch.int64).view(
        1, 1, nqb, 1
    )
    k_first = torch.where(live, kidx, nkb).amin(dim=-1)
    k_last = torch.where(live, kidx, -1).amax(dim=-1)
    q_first = torch.where(live, qidx, nqb).amin(dim=-2)
    q_last = torch.where(live, qidx, -1).amax(dim=-2)
    k_ranges = torch.stack((k_first, k_last), dim=-1).to(torch.int32)
    q_ranges = torch.stack((q_first, q_last), dim=-1).to(torch.int32)
    return k_ranges, q_ranges, metadata