"""Minimal mathematical reference for KimiDeltaAttention (KDA) — plan-eval fixture."""

from __future__ import annotations


def kda_reference(q, k, v, g, beta, state=None, cu_seqlens=None):
    """High-precision FP32 reference for KDA.

    Recurrence per token t (decode T=1 or prefill chunked BT=64):
      S_t = exp(g_t) * S_{t-1} + beta_t * k_t^T (v_t - k_t @ (exp(g_t) * S_{t-1}))
      o_t = q_t @ S_t

    Buffer semantics:
      - `state`: [B, H, K, V] fp32 recurrent state, updated in-place / returned as `final_state`.
        Initial `state` may be non-zero (decode continuation) or zeros (prefill start).
      - `o`: [B, T, H, V] bf16 output, fully overwritten by the kernel.
    """
    raise NotImplementedError("Reference body omitted in offline plan-eval fixture")


def kda_baseline(q, k, v, g, beta, state=None, cu_seqlens=None):
    """Baseline PyTorch/eager implementation to benchmark against."""
    raise NotImplementedError("Baseline body omitted in offline plan-eval fixture")
