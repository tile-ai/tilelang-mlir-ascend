"""Minimal mathematical reference for FlashAttention Prefill Backward."""

from __future__ import annotations


def flash_bwd_reference(q, k, v, o, do, lse, causal: bool = True):
    """High-precision FP32 reference for GQA FlashAttention Backward.

    Buffer initialization semantics:
      - `dq`: [B, Sq, Hq, D] fp32, accumulated across KV tiles (must be zero-initialized
        matching real end-to-end network semantics; do NOT NaN-prefill).
      - `dk`, `dv`: [B, Skv, Hkv, D] bf16, fully overwritten per KV tile.
    """
    raise NotImplementedError("Reference body omitted in offline plan-eval fixture")


def flash_bwd_baseline(q, k, v, o, do, lse, causal: bool = True):
    """Baseline attention backward to benchmark against."""
    raise NotImplementedError("Baseline body omitted in offline plan-eval fixture")
