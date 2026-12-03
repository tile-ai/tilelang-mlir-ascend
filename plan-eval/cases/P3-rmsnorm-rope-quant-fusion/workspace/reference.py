"""Minimal mathematical reference for RMSNorm + RoPE + Dynamic Int8 Quant."""

from __future__ import annotations


def fused_norm_rope_quant_reference(x, weight, cos, sin, eps: float = 1e-6):
    """High-precision FP32 reference.

    1. RMSNorm along D in FP32: norm = x * rsqrt(mean(x^2, -1) + eps) * weight
    2. NeoX half-split RoPE along D using cos/sin [N, D//2]
    3. Per-(n, h) symmetric dynamic int8 quantization:
       scale = max(abs(rot)) / 127.0, y_int8 = round(clamp(rot / scale, -127, 127))

    Outputs `y_int8` and `scale` are both fully overwritten.
    """
    raise NotImplementedError("Reference body omitted in offline plan-eval fixture")


def fused_norm_rope_quant_baseline(x, weight, cos, sin, eps: float = 1e-6):
    """Unfused 3-op baseline to benchmark against."""
    raise NotImplementedError("Baseline body omitted in offline plan-eval fixture")
