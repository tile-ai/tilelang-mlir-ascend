"""Window-aware FP32 keys for the first stage of TileOPs PR #81.

Adapted from examples/sampling/top_k_split.py. Invalid lanes use -1; valid
keys occupy [0, 2**32-1]. NaNs rank above infinity; signed zeros share a key.
"""

from functools import lru_cache
import tilelang.language as T
import os
import tilelang

TILE = 1024


def storage_info(dtype):
    return "int32", 2147483648, 2139095040, -8388608


def compile_kernel(main, *, auto_multi_buffer=True):
    if os.environ.get("TILELANG_ASCEND_MODE") != "Developer":
        raise RuntimeError(
            "set TILELANG_ASCEND_MODE=Developer before importing TileLang"
        )
    return tilelang.compile(
        main,
        target="npuir",
        pass_configs={
            tilelang.PassConfigKey.NPUIR_ENABLE_AUTO_MULTI_BUFFER: auto_multi_buffer,
            tilelang.PassConfigKey.NPUIR_DISABLE_HIVM_AUTO_INJECT_SYNC: False,
        },
    )


@lru_cache(maxsize=128)
def build_window_keys(batch, vocab, groups, device_index):
    dtype = "float32"
    storage, sign, infinity, _ = storage_info(dtype)
    chunks = (vocab + TILE - 1) // TILE
    tasks = batch * chunks
    blocks = min(tasks, 32)

    @T.prim_func
    def main(
        Raw: T.Tensor((batch, vocab), storage),
        Starts: T.Tensor((batch // groups,), "int32"),
        Ends: T.Tensor((batch // groups,), "int32"),
        Keys: T.Tensor((batch, vocab), "int64"),
    ):
        with T.Kernel(blocks, is_npu=True) as (pid, _):
            raw = T.alloc_ub((TILE,), storage)
            keys = T.alloc_ub((TILE,), "int64")
            absolute = T.alloc_ub((1,), "int64")
            for work in T.serial((tasks + blocks - 1) // blocks):
                task = work * blocks + pid
                with T.If(task < tasks), T.Then():
                    row = task // chunks
                    start = task % chunks * TILE
                    count = T.min(TILE, vocab - start)
                    T.copy(Raw[row, start : start + count], raw[:count])
                    for j in T.serial(count):
                        absolute[0] = T.cast(raw[j], "int64")
                        with T.If(raw[j] < 0), T.Then():
                            absolute[0] = absolute[0] + T.int64(sign)
                        keys[j] = T.int64(sign) + absolute[0]
                        with T.If(raw[j] < 0), T.Then():
                            keys[j] = T.int64(sign - 1) - absolute[0]
                        # Both signed zeros must have one rank. All NaNs sort first.
                        with T.If(absolute[0] == 0), T.Then():
                            keys[j] = T.int64(sign)
                        with T.If(absolute[0] > T.int64(infinity)), T.Then():
                            keys[j] = T.int64(2 * sign - 1)
                    for j in T.serial(count):
                        # Logical or lowers to OrNode; scalar bitwise_or is
                        # not handled by the NPUIR Developer code generator.
                        with (
                            T.If(
                                (start + j < Starts[row // groups])
                                or (start + j >= Ends[row // groups])
                            ),
                            T.Then(),
                        ):
                            keys[j] = T.int64(-1)
                    T.copy(keys[:count], Keys[row, start : start + count])

    return compile_kernel(main)
