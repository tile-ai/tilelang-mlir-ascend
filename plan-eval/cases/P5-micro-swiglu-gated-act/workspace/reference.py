"""Minimal mathematical reference for Fused SwiGLU — plan-eval fixture."""

from __future__ import annotations


def swiglu_reference(x):
    """High-precision FP32 reference for SwiGLU on packed [M, 2*D] input.

    gate, up = split(x, D, dim=-1)
    y = (gate * sigmoid(gate)) * up   # computed in fp32, cast to bf16
    Output y: [M, D] bf16, fully overwritten.
    """
    raise NotImplementedError("Reference body omitted in offline plan-eval fixture")


def swiglu_baseline(x):
    """Baseline PyTorch/eager SwiGLU to benchmark against."""
    raise NotImplementedError("Baseline body omitted in offline plan-eval fixture")
