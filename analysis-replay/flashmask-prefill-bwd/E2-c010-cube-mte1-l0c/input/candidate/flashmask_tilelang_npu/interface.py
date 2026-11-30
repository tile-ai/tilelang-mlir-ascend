"""Validated PyTorch interface for TileLang FlashMask on Ascend NPU."""

from __future__ import annotations

import math
import os
from typing import Any

import torch

from .block_metadata import compute_block_ranges
from .headsplit import flashmask_bwd_headsplit_kernel
from .balanced import flashmask_balanced_bwd_kernel, flashmask_dynamic_fwd_kernel
from .kernels import (
    flashmask_bwd_kernel,
    flashmask_dkdv_kernel,
    flashmask_dq_kernel,
    flashmask_fwd_kernel,
)

# Backward path selector (910b pattern): the default is the fused
# single-launch kernel (dQ+dK+dV from one walk of the live spans); setting
# FLASHMASK_FUSED_BWD=0 falls back to the deterministic split path (dq
# kernel + dK/dV kernel, two launches) for A/B and debugging.
_FUSED_BWD = os.environ.get("FLASHMASK_FUSED_BWD", "1") == "1"
# Experimental until the persistent backward passes target-toolchain checks.
_BALANCED_PREFILL = os.environ.get("FLASHMASK_BALANCED_PREFILL", "0") == "1"


# Tile clamp shared by every forward and backward kernel, 910b-style. The
# old hivm-bind-sub-block rejection of backward tiles above 64x64 no longer
# reproduces on 950: 64x128 was verified green end to end (fwd SimdVF
# softmax reduce + dq/dkdv) on accuracy and timing probes, so block_m stays
# clamped to 64 while block_n may go to 128.
# (2026-10-20, bn clamp raised to 256): the seq-divisibility constraint is
# already dissolved host-side -- _prepare_kernel_inputs pads Q/K/V/bounds to
# block multiples (910b's seq_qp/seq_kp scheme, padded K slots carry
# start=0 so the keep test vetoes them) and crops the outputs, so the
# kernels never see a partial block and bn need not divide seq. The real
# ceiling is the L0B formula: fwd unsplit needs 4*bn*D <= 65536 (bn <= 128
# at D=128) and the K-half-split path needs 2*bn*D <= 65536 (bn <= 256 at
# D=128, bn <= 170 at D=192); anything past the formula is rejected by Z3
# ("scope shared.l0b capacity insufficient"), which is the intended
# guardrail. bn=160@D=192 / bn=144..256@D=128 are the newly reachable
# probes.
# PROBE (2026-10-20): the reachable set is smaller than the L0B formula --
# the fwd SimdVF softmax requires bn % 64 == 0 (VReg extent, "T.Parallel
# inside SimdVF requires VReg extent divisible by VReg size (64), got
# 160"), so bn in {128, 192, 256} at D=128 and NOTHING beyond 128 at
# D=192 (bn <= 170 has no multiple of 64). Measured D=128 bn=192: fwd
# 11.502 vs 10.657 at bn=128 (+0.85ms, Z3 unsat -> topological sort) --
# larger bn LOSES on fwd; bn=256 sits exactly on the 64KB L0B wall and is
# strictly worse. bn=128 is the fwd optimum; the clamp stays at 256 only
# as a probe enabler, physics (L0B formula + SimdVF %64) does the real
# gating. block_m stays 64 (sids=1 single-AIV kernels, no split_vec
# machinery in this repo -- see DESIGN.md 910b fwd bm=128 AIV halving).
_BWD_BLOCK_M = 64
_BWD_BLOCK_N = 256


def _launch_blocks(block_m: int, block_n: int) -> tuple[int, int]:
    """The single launch tile pair shared by every forward and backward
    kernel: the caller's tile clamped to block_m <= 64, block_n <= 128."""
    bm = block_m if block_m <= _BWD_BLOCK_M else _BWD_BLOCK_M
    bn = block_n if block_n <= _BWD_BLOCK_N else _BWD_BLOCK_N
    return bm, bn


def _blocks_for_dim(head_dim: int) -> tuple[int, int]:
    """Default ``(block_m, block_n)`` by head dim (910b ``_blocks_for_dim``
    pattern: the interface owns the dim->tile policy).  npu-verified table
    under THIS backend's walls -- fused bwd L0B unsplit ``bn*D <= 16384``,
    fwd L0B K-split ``2*bn*D <= 65536`` + SimdVF ``bn % 64 == 0``, bwd L0C
    256KB (the bwd tile auto-downgrades via the heterogeneous ``bn_bwd``
    logic, so one table serves both passes):

        D<=192: (64, 128) -- fwd @bn128 verified (D<=128 unsplit,
                D<=192 K-split); bwd fused, bn_bwd=64 @ D>128 (L0C 176KB,
                verified)
        D<=256: (64, 64)  -- UNVERIFIED on NPU: bwd fused sits exactly on
                the bn_bwd*D=16384 boundary with L0C 224KB on paper; opt
                in explicitly to run it.
    """
    if head_dim <= 192:
        return (64, 128)
    if head_dim <= 256:
        if os.environ.get("FLASHMASK_ALLOW_UNVERIFIED_D", "0") == "1":
            return (64, 64)
        raise ValueError(
            f"head dim {head_dim} in (192, 256] has no NPU-verified block "
            "config; set FLASHMASK_ALLOW_UNVERIFIED_D=1 to run the "
            "unverified (64, 64) config"
        )
    raise ValueError(
        f"head dim {head_dim} has no verified block config on npu "
        "(<= 256 supported)"
    )


# Host-side tile metadata (ranges / extrema) is deterministic in the mask
# but costs real Python+torch bookkeeping per call.  Cache it keyed by the
# mask's identity (data_ptr + autograd version + shape), 910b-style.
# Sound without a content checksum because the cache PINS the mask tensor
# (_metadata_pins): a pinned storage cannot be freed, so the allocator
# cannot reuse its data_ptr for a fresh tensor whose version counter
# restarts at 0; any in-place rewrite bumps the shared _version.  Bounded;
# cleared wholesale on overflow so variable-shape callers cannot grow it
# without limit.
_metadata_cache: dict[tuple, list] = {}
_metadata_pins: dict[tuple, torch.Tensor] = {}
_METADATA_CACHE_MAX = 32


def _cached_block_metadata(
    mask: torch.Tensor,
    seq_q: int,
    block_m: int,
    block_n: int,
    causal: bool,
    key_tensor: torch.Tensor | None = None,
) -> list:
    """``[k_ranges, q_ranges, extrema]`` for ``mask``, memoized.

    (Returned as the cache entry list itself, 910b-style, so the forward
    and backward of one attention call share one entry: ``key_tensor``
    overrides the identity used for the cache key -- the caller's stable
    ``startend_row_indices`` instead of the derived padded ``mask`` copy,
    whose data_ptr changes every call.)

    ``k_ranges`` is ``[B, Hmask, nqb, 2]`` int32 inclusive ``[first_kb,
    last_kb]`` per q tile; ``q_ranges`` is ``[B, Hmask, nkb, 2]`` per key
    block; empty spans are ``(n, -1)``.  ``extrema`` is the raw per-block
    bound extrema ``[B, Hmask, nkb, 2, D]`` float32 the attention kernels
    consume for their in-kernel whole-block fast-path test.  All tensor
    arguments/results live on the mask's device; this never reads back to
    the host.
    """
    ident = mask if key_tensor is None else key_tensor
    key = (
        ident.data_ptr(),
        tuple(ident.shape),
        ident._version,
        tuple(mask.shape),
        seq_q,
        block_m,
        block_n,
        causal,
    )
    hit = _metadata_cache.get(key)
    if hit is not None:
        return hit
    result = list(
        compute_block_ranges(mask, seq_q, block_m, block_n, causal)
    )
    if len(_metadata_cache) >= _METADATA_CACHE_MAX:
        _metadata_cache.clear()
        _metadata_pins.clear()
    _metadata_cache[key] = result
    # Pin the identity tensor: holds its storage alive so the cached
    # data_ptr stays unrecyclable for as long as the entry exists.
    _metadata_pins[key] = ident
    return result


def _balanced_work_prefix(q_ranges: torch.Tensor, heads_q: int, heads_kv: int) -> torch.Tensor:
    """Exclusive device prefix in (batch, KV tile, KV head) order.

    Work counts executed matrix tiles, including partially masked tiles.
    No device value or task count is copied to the host.
    """
    spans = (q_ranges[..., 1].to(torch.int64) + 1 - q_ranges[..., 0]).clamp_min(0)
    spans = spans.expand(spans.shape[0], heads_kv, spans.shape[2])
    work = spans.permute(0, 2, 1).reshape(-1) * (heads_q // heads_kv)
    return torch.cat((work.new_zeros(1), torch.cumsum(work, dim=0)))


def _use_balanced_prefill(dtype_name: str, head_dim: int, bm: int, bn: int, causal: bool, mask_dim: int) -> bool:
    return (_BALANCED_PREFILL and dtype_name == "bfloat16" and head_dim == 128
            and bm == 64 and bn == 128 and not causal and mask_dim == 2)


def _validate_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    startend_row_indices: torch.Tensor,
    causal: bool,
    softmax_scale: float | None,
) -> float:
    """Validate the fixed-length BSHD contract and return the score scale."""
    tensors = (query, key, value, startend_row_indices)
    if any(tensor.device.type != "npu" for tensor in tensors):
        raise ValueError("query, key, value, and mask must all be NPU tensors")
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("all inputs must be on the same NPU device")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query, key, and value must be rank-4 BSHD tensors")
    if startend_row_indices.ndim != 4:
        raise ValueError("startend_row_indices must have rank 4")
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("query must be float16, bfloat16, or float32")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise TypeError("query, key, and value must have the same dtype")
    if startend_row_indices.dtype != torch.int32:
        raise TypeError("startend_row_indices must have dtype torch.int32")

    batch, seqlen_q, heads_q, dim_q = query.shape
    batch_k, seqlen_k, heads_kv, dim_k = key.shape
    if value.shape != (batch, seqlen_k, heads_kv, dim_k):
        raise ValueError("value must match key exactly")
    if batch_k != batch or dim_k != dim_q:
        raise ValueError("query and key batch/head dimensions must match")
    if min(batch, seqlen_q, seqlen_k, heads_q, heads_kv) <= 0:
        raise ValueError("batch, sequence lengths, and head counts must be positive")
    if heads_q % heads_kv:
        raise ValueError("the number of query heads must be divisible by KV heads")
    if dim_q < 16 or dim_q > 256 or dim_q % 16:
        raise ValueError("head dimension must be a multiple of 16 in [16, 256]")

    mask_batch, mask_heads, mask_seqlen_k, mask_dim = startend_row_indices.shape
    if mask_batch != batch or mask_seqlen_k != seqlen_k:
        raise ValueError("mask batch and key sequence dimensions must match inputs")
    if mask_heads not in (1, heads_kv):
        raise ValueError("mask heads must be either 1 or the number of KV heads")
    if causal or mask_dim != 2:
        # Aligned with flashmask_tilelang_910b: only the conjunctive D=2
        # non-causal interval layout is supported (a disjunctive whole-block
        # keep is not block-extrema testable).
        raise ValueError(
            "flashmask_tilelang_npu supports only causal=False with a D=2 "
            f"interval mask, got causal={causal} mask_dim={mask_dim}"
        )

    scale = dim_q**-0.5 if softmax_scale is None else float(softmax_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("softmax_scale must be finite and positive")
    return scale


def _pad_sequence(tensor: torch.Tensor, padding: int) -> torch.Tensor:
    """Right-pad BSHD sequence dimension without invoking NPU ConcatD."""
    tensor = tensor.contiguous()
    if not padding:
        return tensor
    padded = tensor.new_zeros(
        tensor.shape[0],
        tensor.shape[1] + padding,
        tensor.shape[2],
        tensor.shape[3],
    )
    padded[:, : tensor.shape[1], :, :] = tensor
    return padded


def _prepare_kernel_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    startend_row_indices: torch.Tensor,
    causal: bool,
    block_m: int,
    block_n: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    int,
    int,
    int,
]:
    """Pad to block alignment, permute BSHD to BHSD, and make bounds bound-major.

    Padded key slots get ``start=0`` (and ``end=Sq`` when a second boundary
    exists), which every FlashMask layout reads as fully masked. Bounds stay
    ``O(Sk * D)`` and are not expanded into a dense ``[Sq, Sk]`` mask.
    """
    q, k, v = query, key, value
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    pad_q = (block_m - seqlen_q % block_m) % block_m
    pad_k = (block_n - seqlen_k % block_n) % block_n
    # Preserve the original causal offset after Sq and Sk are rounded to
    # different block sizes:
    #   (j + key_start) <= (i + query_start) + (padded_k - padded_q)
    # must be equivalent to j <= i + (seqlen_k - seqlen_q).
    query_start = max(pad_q - pad_k, 0) if causal else 0
    key_start = max(pad_k - pad_q, 0) if causal else 0
    if query_start:
        padded_q = q.new_zeros(
            q.shape[0], seqlen_q + pad_q, q.shape[2], q.shape[3]
        )
        padded_q[:, query_start : query_start + seqlen_q, :, :] = q
        q = padded_q
    else:
        q = _pad_sequence(q, pad_q)
    if key_start:
        padded_k = k.new_zeros(
            k.shape[0], seqlen_k + pad_k, k.shape[2], k.shape[3]
        )
        padded_v = v.new_zeros(
            v.shape[0], seqlen_k + pad_k, v.shape[2], v.shape[3]
        )
        padded_k[:, key_start : key_start + seqlen_k, :, :] = k
        padded_v[:, key_start : key_start + seqlen_k, :, :] = v
        k, v = padded_k, padded_v
    else:
        k = _pad_sequence(k, pad_k)
        v = _pad_sequence(v, pad_k)

    bounds = startend_row_indices.contiguous()
    if pad_k or query_start:
        # CANN 9.1's int32 ConcatD kernel can raise an AICore exception on
        # Ascend 950 for this rank-4 shape. Preallocate and copy instead.
        padded_bounds = bounds.new_zeros(
            (
                bounds.shape[0],
                bounds.shape[1],
                bounds.shape[2] + pad_k,
                bounds.shape[3],
            )
        )
        if bounds.shape[3] >= 2:
            padded_bounds[..., 1] = seqlen_q + pad_q
        padded_bounds[
            :, :, key_start : key_start + bounds.shape[2], :
        ] = bounds + query_start
        bounds = padded_bounds

    q_bhsd = q.permute(0, 2, 1, 3).contiguous()
    k_bhsd = k.permute(0, 2, 1, 3).contiguous()
    v_bhsd = v.permute(0, 2, 1, 3).contiguous()
    bounds_bd = bounds.permute(0, 1, 3, 2).contiguous()
    return (
        q_bhsd,
        k_bhsd,
        v_bhsd,
        bounds_bd,
        seqlen_q,
        seqlen_k,
        query_start,
        key_start,
    )


class _FlashMaskAttention(torch.autograd.Function):
    """Autograd bridge around shape-specialized NPU TileLang kernels."""

    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        startend_row_indices: torch.Tensor,
        causal: bool,
        softmax_scale: float,
        block_m: int,
        block_n: int,
    ) -> torch.Tensor:
        q, k, v, bounds, seqlen_q, seqlen_k, query_start, key_start = (
            _prepare_kernel_inputs(
                query,
                key,
                value,
                startend_row_indices,
                causal,
                block_m,
                block_n,
            )
        )
        batch, heads_q, seq_q, head_dim = q.shape
        heads_kv = k.shape[1]
        mask_heads, mask_dim = bounds.shape[1], bounds.shape[2]
        dtype_name = q.dtype.__str__().removeprefix("torch.")
        seq_k = k.shape[2]
        # One metadata entry (910b-style `_cached_block_metadata`): the
        # ranges/extrema are derived once from the padded bounds and
        # memoized on the caller's stable mask identity; the backward of
        # the same call hits the same entry.  The metadata tiling MUST
        # match the launch tiles (bm, bn), not the raw caller block pair.
        (bm, bn) = _launch_blocks(block_m, block_n)
        k_ranges, q_ranges, extrema = _cached_block_metadata(
            bounds, seq_q, bm, bn, causal,
            key_tensor=startend_row_indices,
        )[:3]
        common = (
            batch,
            heads_q,
            heads_kv,
            seq_q,
            k.shape[2],
            head_dim,
            mask_heads,
            mask_dim,
            dtype_name,
            softmax_scale,
            causal,
        )
        # Single launch (910b): the kernel walks the whole live span and decides
        # fast vs mask chain per K block from the extrema. Nothing is read
        # back to the host.
        use_balanced = _use_balanced_prefill(dtype_name, head_dim, bm, bn, causal, mask_dim)
        fwd_factory = flashmask_dynamic_fwd_kernel if use_balanced else flashmask_fwd_kernel
        fwd_common = common[:3] + common[5:] if use_balanced else common
        output, lse = fwd_factory(
            *fwd_common, block_m=bm, block_n=bn,
        )(
            q, k, v, bounds, k_ranges, extrema,
        )
        ctx.save_for_backward(q, k, v, bounds, output, lse)
        ctx.startend = startend_row_indices
        ctx.causal = causal
        ctx.softmax_scale = softmax_scale
        # Clamped launch tiles: the backward reuses them verbatim for the
        # cache identity, metadata, and its own launches.
        ctx.block_m = bm
        ctx.block_n = bn
        ctx.seqlen_q = seqlen_q
        ctx.seqlen_k = seqlen_k
        ctx.query_start = query_start
        ctx.key_start = key_start
        return output.permute(0, 2, 1, 3)[
            :, query_start : query_start + seqlen_q, :, :
        ].contiguous()

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        q, k, v, bounds, output, lse = ctx.saved_tensors
        seqlen_q, seqlen_k = ctx.seqlen_q, ctx.seqlen_k
        query_start, key_start = ctx.query_start, ctx.key_start
        batch, heads_q, seq_q, head_dim = q.shape
        heads_kv = k.shape[1]
        dtype_name = q.dtype.__str__().removeprefix("torch.")
        # Same metadata entry as the forward; the mask identity and the
        # geometry are unchanged, so this is a cache hit.
        k_ranges, q_ranges, extrema = _cached_block_metadata(
            bounds, seq_q, ctx.block_m, ctx.block_n, ctx.causal,
            key_tensor=ctx.startend,
        )[:3]
        (bm, bn) = _launch_blocks(ctx.block_m, ctx.block_n)

        do = grad_output.contiguous()
        if do.shape[1] != seq_q:
            padded_do = do.new_zeros(
                do.shape[0], seq_q, do.shape[2], do.shape[3]
            )
            padded_do[:, query_start : query_start + seqlen_q, :, :] = do
            do = padded_do
        do = do.permute(0, 2, 1, 3).contiguous()

        # vecdot probe (2026-10-20, msprof fwd->bwd gap 1.71ms): the fp32
        # cast+mul+sum chain was 1.19ms; linalg.vecdot (one fused aclnn
        # kernel, bf16 in / bf16 accum) is 0.33ms with max_abs delta error
        # 5.9e-4 = 2.8% of the typical |delta| (~2e-2) -- ds error <= 6e-4,
        # far below the 5e-2 gate. (The earlier in-kernel delta probe was
        # REVERTED: per-pair O/dO GM->UB loads + extra qi-pipeline regions
        # cost more than the torch chain they replace -- 34.410 vs 33.95.)
        # The standalone TileLang reduction kernel alternative generates a
        # Bisheng binary that fails to load on Ascend 950.
        delta = torch.linalg.vecdot(output, do).float()
        # Padded or fully masked queries have LSE <= -1e30 and may have NaN
        # delta. exp(score - (-inf)) is inf and (dp - NaN) * 0 stays NaN, so
        # zero both here (NaN compares false) instead of in every K block.
        delta = torch.where(delta > -1.0e20, delta, 0.0)
        lse_safe = torch.where(lse > -1.0e20, lse, 0.0)

        dq = torch.zeros_like(q, dtype=torch.float32)
        dk = torch.zeros_like(k, dtype=torch.float32)
        dv = torch.zeros_like(v, dtype=torch.float32)
        bwd_common = (
            batch,
            heads_q,
            heads_kv,
            seq_q,
            k.shape[2],
            head_dim,
            bounds.shape[1],
            bounds.shape[2],
            dtype_name,
            ctx.softmax_scale,
            ctx.causal,
        )
        # Fused path (default): a single merged launch (triton 910b
        # pattern) -- dK/dV accumulate in L0C across the live Q span and
        # store once; dQ comes from the same per-pair S/P/dS images via
        # one extra dS @ K gemm per pair, hardware-accumulated into the
        # pre-zeroed fp32 dQ. Split path (FLASHMASK_FUSED_BWD=0): the
        # deterministic two-launch reference (dK/dV kernel + dQ kernel).
        # GUARD (2026-10-20): beyond the L0B K-split threshold
        # (bn*head_dim > 16384, e.g. D=192 @ bn=128) the fused kernel
        # COMPILES (its L0B split satisfies Z3) but TRAPS at runtime
        # with 507015: its L0C accumulators (qk_c 2x32KB + dk_c 96KB +
        # dv_c 96KB + dq_c 48KB = 304KB) exceed the 256KB L0C
        # (auto_schedule.cc GetL0CMemoryLimit). The split-path kernels
        # fit (dkdv exactly 256KB, dq 112KB) and were validated at
        # D=192 (fwd 14.1ms / fwd+bwd 57.6ms, accuracy OK), so fall
        # back to them there.
        # Heterogeneous bwd block (2026-10-20, D=192 A/B at S=8192): the
        # fwd prefers bn=128 (14.17ms vs bn=64's 17.93, -21%) but the
        # split-path bwd at bn=128 is 2x SLOWER (fwd+bwd 55.7-58.0ms vs
        # bn=64's 41.29) -- the dkdv L0C sits at/near the 256KB cap
        # (dk_c+dv_c 96KB each at D=192) and the qi pipeline starves;
        # the qk_c version 2->1 probe only bought 2.2ms. bn=64 keeps
        # dkdv L0B unsplit (48KB) and L0C at 176KB. bn<=64 callers and
        # the D<=128 fused path are unchanged (bn_bwd == bn).
        bn_bwd = 64 if bn * head_dim > 16384 else bn
        # The block-granular metadata must be re-derived at bn_bwd: ALL
        # of k_ranges/q_ranges/extrema are per-block_n-tile (k_ranges'
        # first_kb/last_kb VALUES are block_n indices, not just the
        # shapes). Reusing the bn=128 k_ranges at block_k=64 measured
        # dQ max_err 1.79 (bad 4.06%) before this fix.
        if bn_bwd != bn:
            k_ranges, q_ranges, extrema = _cached_block_metadata(
                bounds, seq_q, ctx.block_m, bn_bwd, ctx.causal,
                key_tensor=ctx.startend,
            )[:3]
        # Fused-fit re-check at bn_bwd (2026-10-20): the fused kernel
        # needs L0B bn*D<=16384 unsplit; at bn_bwd=64 that holds up to
        # D=256 with L0C to spare (176KB at D=192, 224KB at D=256 vs
        # the 256KB cap), so D=192 runs FUSED at bn=64 instead of the
        # split kernels (whose dkdv sat at the 256KB L0C boundary and
        # measured 2x slower). Only when even bn_bwd=64 overflows L0B
        # (D>256) do we fall back to the split path.
        use_fused = _FUSED_BWD and bn_bwd * head_dim <= 16384
        if use_fused:
            use_balanced = _use_balanced_prefill(
                dtype_name, head_dim, bm, bn_bwd, ctx.causal, bounds.shape[2]
            )
            use_headsplit = not use_balanced and (
                dtype_name == "bfloat16" and head_dim == 128
                and bm == 64 and bn_bwd == 128
                and (heads_q // heads_kv) % 4 == 0 and seq_q >= 512
                and batch * heads_kv * (k.shape[2] // bn_bwd) <= 32
            )
            bwd_factory = (flashmask_balanced_bwd_kernel if use_balanced else
                           flashmask_bwd_headsplit_kernel if use_headsplit else flashmask_bwd_kernel)
            factory_common = bwd_common[:3] + bwd_common[5:] if use_balanced else bwd_common
            # Reuse the metadata entry's lifetime/version checks. Head geometry
            # is a separate key: a shared mask may serve different GQA groups.
            extra_args = ()
            if use_balanced:
                metadata_entry = _cached_block_metadata(
                    bounds, seq_q, ctx.block_m, bn_bwd, ctx.causal,
                    key_tensor=ctx.startend,
                )
                if len(metadata_entry) == 3:
                    metadata_entry.append({})
                prefix_cache = metadata_entry[3]
                prefix_key = (heads_q, heads_kv)
                if prefix_key not in prefix_cache:
                    prefix_cache[prefix_key] = _balanced_work_prefix(q_ranges, heads_q, heads_kv)
                extra_args = (prefix_cache[prefix_key],)
            bwd_factory(
                *factory_common, block_k=bn_bwd, block_q=bm,
            )(
                q, k, v, do, lse_safe, delta, bounds, q_ranges, extrema,
                dq, dk, dv, *extra_args,
            )
        else:
            flashmask_dkdv_kernel(
                *bwd_common, block_k=bn_bwd, block_q=bm,
            )(
                q, k, v, do, lse_safe, delta, bounds, q_ranges, extrema,
                dk, dv,
            )
            flashmask_dq_kernel(
                *bwd_common, block_k=bn_bwd, block_q=bm,
            )(
                q, k, v, do, lse_safe, delta, bounds, k_ranges, extrema,
                dq,
            )

        dq_out = (
            dq.permute(0, 2, 1, 3)[
                :, query_start : query_start + seqlen_q, :, :
            ]
            .to(q.dtype)
            .contiguous()
        )
        dk_out = (
            dk.permute(0, 2, 1, 3)[
                :, key_start : key_start + seqlen_k, :, :
            ]
            .to(k.dtype)
            .contiguous()
        )
        dv_out = (
            dv.permute(0, 2, 1, 3)[
                :, key_start : key_start + seqlen_k, :, :
            ]
            .to(v.dtype)
            .contiguous()
        )
        return dq_out, dk_out, dv_out, None, None, None, None, None


def flashmask_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    startend_row_indices: torch.Tensor,
    *,
    causal: bool = False,
    softmax_scale: float | None = None,
    block_m: int | None = None,
    block_n: int | None = None,
) -> torch.Tensor:
    """Fixed-length FlashMask attention on Ascend NPU.

    Inputs follow the GPU TileLang package: BSHD ``query`` / ``key`` / ``value``
    and key-major ``startend_row_indices`` of shape ``[B, Hmask, Sk, D]``.

    ``block_m``/``block_n`` default to the per-head-dim table
    (``_blocks_for_dim``) and must be given together when overridden.
    """
    scale = _validate_inputs(
        query, key, value, startend_row_indices, causal, softmax_scale
    )
    if (block_m is None) != (block_n is None):
        raise ValueError("block_m and block_n must be given together")
    if block_m is None:
        block_m, block_n = _blocks_for_dim(query.shape[-1])
    return _FlashMaskAttention.apply(
        query,
        key,
        value,
        startend_row_indices,
        causal,
        scale,
        block_m,
        block_n,
    )
