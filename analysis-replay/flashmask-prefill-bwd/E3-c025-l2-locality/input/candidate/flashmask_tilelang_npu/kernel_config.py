"""Static type/tile policy for the prefill backward implementation."""
SUPPORTED_DTYPES = ("bfloat16", "float16", "float32")
SUPPORTED_HEAD_DIMS = (32, 64, 96, 128, 160, 192, 256)


# 返回 (BQ, BK, QK/dP 的 D 归约块大小)。不是按 mask 头数 M2/M4 分派。
# BF16/D128 保留已优化布局；半精度 D192/256 增大归约块，减少同槽串行 MMAD。
# 这只是当前实现选择，不表示通用路径已经达到高 MFU。
def launch_config(dtype_name, head_dim):
    if dtype_name not in SUPPORTED_DTYPES:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"head_dim must be one of {SUPPORTED_HEAD_DIMS}")
    if (dtype_name, head_dim) == ("bfloat16", 128):
        return (64, 128, 128)
    # P22: keep BQ/BK and all schedules unchanged. Both D values divide 64;
    # two physical L0B slots use 48/64 KiB for D192/256 (64 KiB capacity).
    # D160 retains Kc32: increasing it would need new reduction-tail handling.
    if dtype_name in ("bfloat16", "float16") and head_dim in (192, 256):
        return (32, 64, 64)
    return (32, 64, 32)
