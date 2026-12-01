"""Exact four-byte radix selection, adapted from TileOPs PR #81 for NPUIR."""

from functools import lru_cache

import tilelang.language as T

from .keys import compile_kernel
from .plans import TILE, OUTPUT_TILE


@lru_cache(maxsize=128)
def build_selector(
    rows, length, top_k, groups, tile, resident, early_emit, device, diagnostics=False
):
    blocks = min(rows, 32)
    chunks = (length + tile - 1) // tile

    @T.macro
    def load_keys(Raw, Starts, Ends, raw, keys, row, start, count):
        T.copy(Raw[row, start : start + count], raw[:count])
        for j in T.serial(count):
            keys[j] = T.cast(raw[j], "int64")
            with T.If(raw[j] < 0), T.Then():
                keys[j] = keys[j] + T.int64(2147483648)
            if keys[j] > T.int64(2139095040):
                keys[j] = T.int64(4294967295)
            else:
                if keys[j] == 0:
                    keys[j] = T.int64(2147483648)
                else:
                    if raw[j] < 0:
                        keys[j] = T.int64(2147483647) - keys[j]
                    else:
                        keys[j] = T.int64(2147483648) + keys[j]
            with (
                T.If(
                    (start + j < Starts[row // groups])
                    or (start + j >= Ends[row // groups])
                ),
                T.Then(),
            ):
                keys[j] = T.int64(-1)

    @T.macro
    def emit(Out, result, state, row, index):
        result[state[2]] = index
        state[2] = state[2] + 1
        state[3] = state[3] + 1
        with T.If(state[2] == OUTPUT_TILE), T.Then():
            T.copy(result, Out[row, state[3] - OUTPUT_TILE : state[3]])
            state[2] = 0

    @T.prim_func
    def main(
        Raw: T.Tensor((rows, length), "int32"),
        Starts: T.Tensor((rows // groups,), "int32"),
        Ends: T.Tensor((rows // groups,), "int32"),
        Out: T.Tensor((rows, top_k), "int32"),
    ):
        with T.Kernel(blocks, is_npu=True) as (pid, _):
            raw = T.alloc_ub((tile,), "int32")
            keys = T.alloc_ub((tile,), "int64")
            hist = T.alloc_ub((256,), "int32")
            result = T.alloc_ub((OUTPUT_TILE,), "int32")
            # Remaining quota, selected-bin flag, buffered count, emitted count.
            state = T.alloc_ub((4,), "int32")
            # Current prefix, radix step, previous exclusive upper bound.
            prefix = T.alloc_ub((3,), "int64")
            diagnostic_bounds = T.alloc_ub((2,), "int32")

            for work in T.serial((rows + blocks - 1) // blocks):
                row = work * blocks + pid
                with T.If(row < rows), T.Then():
                    # Short/reversed windows need only absolute indices and N padding.
                    for chunk in T.serial((top_k + OUTPUT_TILE - 1) // OUTPUT_TILE):
                        start = chunk * OUTPUT_TILE
                        count = T.min(OUTPUT_TILE, top_k - start)
                        T.vbrc(T.int32(length), result)
                        with (
                            T.If(Ends[row // groups] - Starts[row // groups] <= top_k),
                            T.Then(),
                        ):
                            for j in T.serial(count):
                                with (
                                    T.If(
                                        start + j
                                        < Ends[row // groups] - Starts[row // groups]
                                    ),
                                    T.Then(),
                                ):
                                    result[j] = Starts[row // groups] + start + j
                        T.copy(result[:count], Out[row, start : start + count])
                    with (
                        T.If(Ends[row // groups] - Starts[row // groups] > top_k),
                        T.Then(),
                    ):
                        T.vbrc(T.int32(0), state)
                        state[0] = top_k
                        prefix[0] = T.int64(0)
                        prefix[1] = T.int64(16777216)
                        if resident:
                            load_keys(Raw, Starts, Ends, raw, keys, row, 0, length)
                        for _digit_round in T.serial(4):
                            prefix[2] = prefix[0] + prefix[1] * T.int64(256)
                            T.vbrc(T.int32(0), hist)
                            for chunk in T.serial(chunks):
                                start = chunk * tile
                                count = T.min(tile, length - start)
                                if not resident:
                                    load_keys(
                                        Raw, Starts, Ends, raw, keys, row, start, count
                                    )
                                if diagnostics:
                                    with T.If(chunk == 0), T.Then():
                                        T.print(raw[:4], "topk raw first chunk")
                                        T.print(keys[:4], "topk keys first chunk")
                                        diagnostic_bounds[0] = T.cast(
                                            keys[0] >= prefix[0], "int32"
                                        )
                                        diagnostic_bounds[1] = T.cast(
                                            keys[0] < prefix[2], "int32"
                                        )
                                        T.print(diagnostic_bounds, "topk lower/upper")
                                for j in T.serial(count):
                                    with (
                                        T.If(
                                            (keys[j] >= prefix[0])
                                            and (keys[j] < prefix[2])
                                        ),
                                        T.Then(),
                                    ):
                                        digit = T.cast(
                                            (keys[j] // prefix[1]) % T.int64(256),
                                            "int32",
                                        )
                                        hist[digit] = hist[digit] + 1
                            if diagnostics:
                                T.print(hist, "topk histogram")
                            state[1] = 0
                            for bucket in T.serial(256):
                                with T.If(state[1] == 0), T.Then():
                                    if state[0] > hist[255 - bucket]:
                                        state[0] = state[0] - hist[255 - bucket]
                                    else:
                                        prefix[0] = (
                                            prefix[0]
                                            + T.cast(255 - bucket, "int64") * prefix[1]
                                        )
                                        state[1] = 1
                            if diagnostics:
                                T.print(prefix, "topk prefix/step/upper")
                                T.print(state, "topk quota/bin/buffered/emitted")
                            if early_emit:
                                # Disjoint accepted ranges are emitted once, before refinement.
                                for chunk in T.serial(chunks):
                                    start = chunk * tile
                                    count = T.min(tile, length - start)
                                    load_keys(
                                        Raw, Starts, Ends, raw, keys, row, start, count
                                    )
                                    for j in T.serial(count):
                                        with (
                                            T.If(
                                                (keys[j] >= prefix[0] + prefix[1])
                                                and (keys[j] < prefix[2])
                                            ),
                                            T.Then(),
                                        ):
                                            emit(Out, result, state, row, start + j)
                            prefix[1] = prefix[1] // T.int64(256)
                        # Full-key ties are resolved by ascending absolute input index.
                        for chunk in T.serial(chunks):
                            start = chunk * tile
                            count = T.min(tile, length - start)
                            if not resident:
                                load_keys(
                                    Raw, Starts, Ends, raw, keys, row, start, count
                                )
                            for j in T.serial(count):
                                if not early_emit:
                                    with T.If(keys[j] > prefix[0]), T.Then():
                                        emit(Out, result, state, row, start + j)
                                with (
                                    T.If((keys[j] == prefix[0]) and (state[0] > 0)),
                                    T.Then(),
                                ):
                                    emit(Out, result, state, row, start + j)
                                    state[0] = state[0] - 1
                        with T.If(state[2] > 0), T.Then():
                            T.copy(
                                result[: state[2]],
                                Out[row, state[3] - state[2] : state[3]],
                            )
                        if diagnostics:
                            T.print(state, "topk final quota/bin/buffered/emitted")

    return compile_kernel(main)


def topk_select_ascend(rows, length, top_k, groups, device):
    """General grouped/large-row fallback with bounded UB and exact int32 counts."""
    return build_selector(rows, length, top_k, groups, TILE, False, False, device)
