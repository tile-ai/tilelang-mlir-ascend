"""FP32 mathematical reference for F3: Packed Fused SwiGLU."""


def swiglu_reference(x):
    """x: [M, 2*D] bf16 -> y = silu(x[:, :D]) * x[:, D:] in fp32, cast to bf16."""
    raise NotImplementedError("Offline fixture")
