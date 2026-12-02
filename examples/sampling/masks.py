"""Float32 softmax and nucleus selection; TopKTopP composes the two filters."""

from functools import lru_cache

import tilelang.language as T

from .min_p import MAXIMUM_LANES
from .radix_reduce import CUTOFF_LANES, TILE, compile_kernel, storage_info


@lru_cache(maxsize=128)
def build_probabilities(batch, vocab, dtype):
    blocks = min(batch, 32)
    chunks = (vocab + TILE - 1) // TILE

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        Maximum: T.Tensor((batch, MAXIMUM_LANES), "float32"),
        Probabilities: T.Tensor((batch, vocab), "float32"),
    ):
        with T.Kernel(blocks, is_npu=True) as (pid, _):
            raw = T.alloc_ub((TILE,), dtype)
            values = T.alloc_ub((TILE,), "float32")
            largest = T.alloc_ub((TILE,), "float32")
            denominator = T.alloc_ub((TILE,), "float32")
            lanes = T.alloc_ub((TILE,), "float32")
            valid = T.alloc_ub((TILE,), "bool")
            reduced = T.alloc_ub((1,), "float32")
            mass = T.alloc_ub((1,), "float32")
            maximum = T.alloc_ub((MAXIMUM_LANES,), "float32")
            T.arange(lanes, [1], 0)
            for work in T.serial((batch + blocks - 1) // blocks):
                row = work * blocks + pid
                with T.If(row < batch), T.Then():
                    mass[0] = T.float32(0)
                    T.copy(Maximum[row, :], maximum)
                    T.vbrc(maximum[0], largest)
                    for chunk in T.serial(chunks):
                        start = chunk * TILE
                        count = T.min(TILE, vocab - start)
                        T.vbrc(T.cast(-T.infinity("float32"), dtype), raw)
                        T.copy(X[row, start : start + count], raw[:count])
                        if dtype == "float32":
                            T.copy(raw, values)
                        else:
                            T.vcast(raw, values, round_mode="rint")
                        T.vsub(values, largest, values)
                        T.vexp(values, values)
                        # Exclude load padding from the softmax denominator.
                        T.vbrc(T.cast(count, "float32"), denominator)
                        T.vcmp(lanes, denominator, valid, "lt")
                        T.vbrc(T.float32(0.0), denominator)
                        T.vselect(valid, values, denominator, values)
                        T.reduce(
                            values, reduced, dims=[0], reduce_mode="sum", clear=True
                        )
                        mass[0] = mass[0] + reduced[0]
                        T.copy(
                            values[:count], Probabilities[row, start : start + count]
                        )
                    T.vbrc(mass[0], denominator)
                    for chunk in T.serial(chunks):
                        start = chunk * TILE
                        count = T.min(TILE, vocab - start)
                        T.vbrc(T.float32(0.0), values)
                        T.copy(
                            Probabilities[row, start : start + count], values[:count]
                        )
                        T.vdiv(values, denominator, values)
                        T.copy(
                            values[:count], Probabilities[row, start : start + count]
                        )
                    # Lane zero remains the maximum; lane one carries the sum
                    # for the subsequent subnormal repair kernel.
                    maximum[1] = mass[0]
                    T.copy(maximum, Maximum[row, :])

    return compile_kernel(main)


@lru_cache(maxsize=128)
def build_repair_subnormal_probabilities(batch, vocab, dtype):
    """Recover tiny probabilities using normal FP32 arithmetic and integer stores."""
    chunks = (vocab + TILE - 1) // TILE
    tasks = batch * chunks
    blocks = min(tasks, 32)

    @T.prim_func
    def main(
        X: T.Tensor((batch, vocab), dtype),
        RowStats: T.Tensor((batch, MAXIMUM_LANES), "float32"),
        ProbabilityBits: T.Tensor((batch, vocab), "int32"),
    ):
        with T.Kernel(blocks, is_npu=True) as (pid, _):
            raw = T.alloc_ub((TILE,), dtype)
            scaled = T.alloc_ub((TILE,), "float32")
            row_stats = T.alloc_ub((MAXIMUM_LANES,), "float32")
            largest = T.alloc_ub((TILE,), "float32")
            denominator = T.alloc_ub((TILE,), "float32")
            bits = T.alloc_ub((TILE,), "int32")
            repaired = T.alloc_ub((TILE,), "int32")
            normal_min = T.alloc_ub((TILE,), "int32")
            zero_bits = T.alloc_ub((TILE,), "int32")
            tiny = T.alloc_ub((TILE,), "bool")
            nonnegative = T.alloc_ub((TILE,), "bool")
            T.vbrc(T.int32(8388608), normal_min)
            T.vbrc(T.int32(0), zero_bits)
            for work in T.serial((tasks + blocks - 1) // blocks):
                task = work * blocks + pid
                with T.If(task < tasks), T.Then():
                    row = task // chunks
                    start = task % chunks * TILE
                    count = T.min(TILE, vocab - start)
                    T.vbrc(T.cast(0, dtype), raw)
                    T.vbrc(T.int32(0), bits)
                    T.copy(X[row, start : start + count], raw[:count])
                    T.copy(ProbabilityBits[row, start : start + count], bits[:count])
                    if dtype == "float32":
                        T.copy(raw, scaled)
                    else:
                        T.vcast(raw, scaled, round_mode="rint")
                    T.copy(RowStats[row, :], row_stats)
                    T.vbrc(row_stats[0], largest)
                    T.vbrc(row_stats[1], denominator)
                    T.vsub(scaled, largest, scaled)
                    # exp(delta/2) remains normal wherever the final FP32
                    # probability can be nonzero. Scaling by exact powers of
                    # two avoids a subnormal intermediate and exponent shifts.
                    T.vmul(scaled, T.float32(0.5), scaled)
                    T.vexp(scaled, scaled)
                    T.vmul(scaled, T.float32(2**63), scaled)
                    T.vmul(scaled, scaled, scaled)
                    T.vdiv(scaled, denominator, scaled)  # probability * 2**126
                    T.vmin(scaled, T.float32(1.0), scaled)
                    T.vmul(scaled, T.float32(2**23), scaled)
                    # Subnormal FP32 bit patterns are round(probability * 2**149).
                    T.vcast(scaled, repaired, round_mode="rint")
                    T.vcmp(bits, normal_min, tiny, "lt")
                    T.vcmp(bits, zero_bits, nonnegative, "ge")
                    T.vand(tiny, nonnegative, tiny)
                    T.vselect(tiny, repaired, bits, bits)
                    T.copy(bits[:count], ProbabilityBits[row, start : start + count])

    return compile_kernel(main)


@lru_cache(maxsize=128)
def build_top_p_write(batch, vocab, dtype):
    storage, _, _, negative_inf = storage_info(dtype)
    chunks = (vocab + TILE - 1) // TILE
    tasks = batch * chunks
    blocks = min(tasks, 32)

    @T.prim_func
    def main(
        Raw: T.Tensor((batch, vocab), storage),
        ProbabilityBits: T.Tensor((batch, vocab), "int32"),
        P: T.Tensor((batch,), "float32"),
        Maximum: T.Tensor((batch, MAXIMUM_LANES), "float32"),
        Cutoff: T.Tensor((batch, CUTOFF_LANES), "int64"),
        Out: T.Tensor((batch, vocab), storage),
    ):
        with T.Kernel(blocks, is_npu=True) as (pid, _):
            raw = T.alloc_ub((TILE,), storage)
            keys = T.alloc_ub((TILE,), "int32")
            threshold = T.alloc_ub((TILE,), "int32")
            removed = T.alloc_ub((TILE,), storage)
            out = T.alloc_ub((TILE,), storage)
            keep = T.alloc_ub((TILE,), "bool")
            T.vbrc(T.cast(negative_inf, storage), removed)
            for work in T.serial((tasks + blocks - 1) // blocks):
                task = work * blocks + pid
                with T.If(task < tasks), T.Then():
                    row = task // chunks
                    start = task % chunks * TILE
                    count = T.min(TILE, vocab - start)
                    T.vbrc(T.cast(0, storage), raw)
                    T.vbrc(T.cast(0, "int32"), keys)
                    T.copy(Raw[row, start : start + count], raw[:count])
                    T.copy(ProbabilityBits[row, start : start + count], keys[:count])
                    # Select the scalar threshold first; produce the vector
                    # output once instead of overwriting it inside an if.
                    positive_cutoff = T.Select(
                        P[row] == 1.0, T.int32(1), T.cast(Cutoff[row, 0], "int32")
                    )
                    selected_cutoff = T.Select(
                        P[row] == 0.0, T.int32(2147483647), positive_cutoff
                    )
                    T.vbrc(selected_cutoff, threshold)
                    T.vcmp(keys, threshold, keep, "ge")
                    T.vselect(keep, raw, removed, out)
                    # Ordered comparisons are both true only for finite maxima.
                    # Store in each branch so no conditional vector result has
                    # to survive codegen's branch-output collection.
                    with T.If(
                        T.And(
                            Maximum[row, 0] > -T.infinity("float32"),
                            Maximum[row, 0] < T.infinity("float32"),
                        )
                    ):
                        with T.Then():
                            T.copy(out[:count], Out[row, start : start + count])
                        with T.Else():
                            T.copy(raw[:count], Out[row, start : start + count])

    return compile_kernel(main)
