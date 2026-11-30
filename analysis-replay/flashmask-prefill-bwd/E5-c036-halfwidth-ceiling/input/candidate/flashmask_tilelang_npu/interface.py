"""Validated PyTorch interface for TileLang FlashMask on Ascend NPU."""

from __future__ import annotations

import math
import os
from typing import Any

import torch

from .block_metadata import compute_block_ranges
from .prefill_bwd import flashmask_prefill_bwd
from .kernel_config import SUPPORTED_HEAD_DIMS, launch_config
from .prefill_fwd import flashmask_fwd_kernel, flashmask_dynamic_fwd_kernel

# Forward-only selector retained to preserve the existing forward behavior.
# Backward has exactly one implementation: flashmask_prefill_bwd.
_BALANCED_PREFILL = os.environ.get("FLASHMASK_BALANCED_PREFILL", "0") == "1"


def _launch_blocks(block_m: int, block_n: int) -> tuple[int, int]:
    """Reject unsupported tiles instead of silently selecting a legacy kernel."""
    if (block_m, block_n) not in ((64, 128), (64, 64), (32, 64)):
        raise ValueError("flashmask_prefill_bwd requires a supported 64x128, 64x64 or 32x64 tile")
    return block_m, block_n


def _blocks_for_dim(head_dim: int, dtype_name: str = "bfloat16") -> tuple[int, int]:
    return launch_config(dtype_name, head_dim)[:2]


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
    """Exclusive device prefix in (batch, KV head, KV tile) order.

    Work counts executed matrix tiles, including partially masked tiles.
    No device value or task count is copied to the host.
    """
    spans = (q_ranges[..., 1].to(torch.int64) + 1 - q_ranges[..., 0]).clamp_min(0)
    spans = spans.expand(spans.shape[0], heads_kv, spans.shape[2])
    work = spans.reshape(-1) * (heads_q // heads_kv)
    global_prefix = torch.cat((work.new_zeros(1), torch.cumsum(work, dim=0)))
    # One prefix per (batch, KV head), reused by its GQA query heads.
    # Values stay on device; shape-derived allocation adds no host readback.
    sections = torch.cat((spans.new_zeros((*spans.shape[:2], 1)),
                          torch.cumsum(spans, dim=2)), dim=2)
    return torch.cat((global_prefix, sections.reshape(-1)))


def _supports_balanced_prefill(dtype_name: str, head_dim: int, bm: int, bn: int, causal: bool, mask_dim: int) -> bool:
    return (dtype_name == "bfloat16" and head_dim == 128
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
    if query.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("flashmask_prefill_bwd supports bfloat16, float16 and float32")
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
    if dim_q not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {SUPPORTED_HEAD_DIMS}")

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
    """Autograd bridge for the BF16/D128 prefill backward delivery."""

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
        use_balanced = _BALANCED_PREFILL and _supports_balanced_prefill(
            dtype_name, head_dim, bm, bn, causal, mask_dim
        )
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
        if (dtype_name, head_dim, bm, bn) == ("bfloat16", 128, 64, 128):
            delta = torch.linalg.vecdot(output, do).float()
        else:
            delta = (output.float() * do.float()).sum(dim=-1)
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
        # Runtime sequence lengths are inferred from tensors by the JIT factory.
        factory_common = bwd_common[:3] + bwd_common[5:]
        # Keep metadata lifetime/version checks and the head-geometry cache key.
        metadata_entry = _cached_block_metadata(
            bounds, seq_q, ctx.block_m, bn, ctx.causal,
            key_tensor=ctx.startend,
        )
        if len(metadata_entry) == 3:
            metadata_entry.append({})
        prefix_cache = metadata_entry[3]
        prefix_key = (heads_q, heads_kv)
        if prefix_key not in prefix_cache:
            prefix_cache[prefix_key] = _balanced_work_prefix(q_ranges, heads_q, heads_kv)
        flashmask_prefill_bwd(
            *factory_common, block_k=bn, block_q=bm,
        )(
            q, k, v, do, lse_safe, delta, bounds, q_ranges, extrema,
            dq, dk, dv, prefix_cache[prefix_key],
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
    """Typed prefill attention with dynamic-length flashmask_prefill_bwd.

    Inputs follow the GPU TileLang package: BSHD ``query`` / ``key`` / ``value``
    and key-major ``startend_row_indices`` of shape ``[B, Hmask, Sk, D]``.

    Only noncausal two-boundary masks are supported; tiles follow dtype/D.
    ``block_m``/``block_n`` must be given together when specified.
    """
    scale = _validate_inputs(
        query, key, value, startend_row_indices, causal, softmax_scale
    )
    if (block_m is None) != (block_n is None):
        raise ValueError("block_m and block_n must be given together")
    if block_m is None:
        block_m, block_n = _blocks_for_dim(query.shape[-1], str(query.dtype).removeprefix("torch."))
    block_m, block_n = _launch_blocks(block_m, block_n)
    expected = _blocks_for_dim(query.shape[-1], str(query.dtype).removeprefix("torch."))
    if (block_m, block_n) != expected:
        raise ValueError(f"dtype/head_dim requires block_m, block_n={expected}")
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
