"""FP32 mathematical reference for F1: RMSNorm + NeoX RoPE + Dynamic Symmetric Int8 Quant."""


def fused_norm_rope_quant_reference(x, weight, cos, sin, eps: float = 1e-6):
    """x: [N, 32, 128] bf16 -> y_int8: [N, 32, 128] int8, scale: [N, 32] fp32."""
    raise NotImplementedError("Offline fixture")
