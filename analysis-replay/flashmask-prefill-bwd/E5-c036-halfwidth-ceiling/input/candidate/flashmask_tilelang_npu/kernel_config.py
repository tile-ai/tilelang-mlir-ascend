"""Static type/tile policy for the prefill backward implementation."""
SUPPORTED_DTYPES = ("bfloat16", "float16", "float32")
SUPPORTED_HEAD_DIMS = (32, 64, 96, 128, 160, 192, 256)


def launch_config(dtype_name, head_dim):
    if dtype_name not in SUPPORTED_DTYPES:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {SUPPORTED_HEAD_DIMS}")
    if dtype_name in ("bfloat16", "float16"):
        if head_dim <= 128:
            return (64, 128, max(64, head_dim))
        return (64, 64, 64)
    return (32, 64, 32)
