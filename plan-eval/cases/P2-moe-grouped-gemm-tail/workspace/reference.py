"""Minimal mathematical reference for MoE Grouped GEMM — plan-eval fixture."""

from __future__ import annotations


def grouped_gemm_reference(x, w, group_list):
    """High-precision FP32 reference for Grouped GEMM.

    Inputs:
      - x: [total_tokens, K] bf16
      - w: [E, K, N] bf16
      - group_list: [E] int64 cumulative token offsets (some experts may have 0 tokens)
    Output:
      - y: [total_tokens, N] bf16, fully overwritten across all active token rows.
    """
    raise NotImplementedError("Reference body omitted in offline plan-eval fixture")


def grouped_gemm_baseline(x, w, group_list):
    """Baseline grouped GEMM wrapper to benchmark against."""
    raise NotImplementedError("Baseline body omitted in offline plan-eval fixture")
