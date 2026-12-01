"""Public-contract and forced-plan regressions adapted from TileOPs PR #81."""

import contextlib
import math
import os
from pathlib import Path
import sys

import pytest
import torch

if __name__ == "__main__":
    test_file = Path(__file__).resolve()
    sys.path.insert(0, str(test_file.parents[2]))
    os.environ["TILELANG_ASCEND_MODE"] = "Developer"
    raise SystemExit(
        pytest.main([str(test_file), "-vv", "-s", f"--confcutdir={test_file.parent}"])
    )
else:
    from . import TopKSelectFwdOp, topk_select
    from .plans import (
        MAX_STREAMING_TILE,
        TILE,
        WORKSPACE_LIMIT,
        select_implementation,
        selection_tile,
        workspace_bytes,
    )

with contextlib.suppress(ImportError):
    import torch_npu  # noqa: F401

HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
device_test = pytest.mark.skipif(not HAS_NPU, reason="requires Ascend NPU")


@pytest.mark.parametrize(
    "length,groups,expected",
    [
        (1, 1, "resident"),
        (4097, 3, "resident"),
        (16384, 1, "streaming"),
        (65536, 2, "radix"),
    ],
)
def test_dispatch(length, groups, expected):
    assert select_implementation(length, 1, groups) == expected
    if expected == "resident":
        assert workspace_bytes(selection_tile(length, True)) <= WORKSPACE_LIMIT


def test_tile_candidates_cover_all_int32_lengths():
    common_multiple = 1
    for tile in range(TILE, MAX_STREAMING_TILE + 1, 32):
        if common_multiple < 2**31:
            chosen = selection_tile(common_multiple)
            assert common_multiple % chosen != 0
            assert chosen % 32 == 0 and chosen <= MAX_STREAMING_TILE
            assert workspace_bytes(chosen) <= WORKSPACE_LIMIT
        common_multiple = math.lcm(common_multiple, tile)
    assert common_multiple >= 2**31
    assert selection_tile(16384) == 1056
    assert selection_tile(math.lcm(1024, 1056)) == 1088


@pytest.mark.parametrize("length", [64, 1024, 2048, 4097, 7616])
def test_resident_padding_and_dispatch_budget(length):
    tile = selection_tile(length, True)
    assert tile > length and tile % 64 == 0
    if workspace_bytes(tile) <= WORKSPACE_LIMIT:
        assert select_implementation(length, 1, 1) == "resident"
    else:
        with pytest.raises(ValueError, match="workspace"):
            select_implementation(length, 1, 1, "resident")


@pytest.mark.parametrize(
    "length,groups,choice",
    [(65536, 1, "resident"), (257, 2, "streaming"), (257, 1, "unknown")],
)
def test_invalid_plan(length, groups, choice):
    with pytest.raises(ValueError):
        select_implementation(length, 1, groups, choice)


def test_requires_npu():
    with pytest.raises(RuntimeError, match="NPU"):
        topk_select(
            torch.zeros(1, 1, 1, 1),
            torch.zeros(1, 1, dtype=torch.int32),
            torch.ones(1, 1, dtype=torch.int32),
            1,
        )


def reference(scores, starts, ends, k):
    """Independent floating-point ordering; no kernel key conversion or radix logic."""
    b, q, n, g = scores.shape
    expected = torch.full((b, q, g, k), n, dtype=torch.int32)
    for batch in range(b):
        for query in range(q):
            for group in range(g):
                values = scores[batch, query, :, group].tolist()

                def priority(i, values=values):
                    value = values[i]
                    return (math.isnan(value), 0.0 if math.isnan(value) else value, -i)

                indices = sorted(
                    range(int(starts[batch, query]), int(ends[batch, query])),
                    key=priority,
                    reverse=True,
                )[:k]
                expected[batch, query, group, : len(indices)] = torch.tensor(
                    indices, dtype=torch.int32
                )
    return expected.sort(-1).values


def check(scores, starts, ends, k, implementation="auto"):
    os.environ["TILELANG_ASCEND_MODE"] = "Developer"
    cpu_scores, cpu_starts, cpu_ends = scores.cpu(), starts.cpu(), ends.cpu()
    original_bits = cpu_scores.contiguous().view(torch.int32).clone()
    expected = reference(cpu_scores, cpu_starts, cpu_ends, k)
    op = TopKSelectFwdOp(k, implementation=implementation)
    for _ in range(3):
        output = op(scores, starts, ends)
        assert output.dtype == torch.int32 and output.device == scores.device
        assert output.shape == expected.shape
        assert torch.equal(output.cpu().sort(-1).values, expected)
    assert torch.equal(scores.cpu().contiguous().view(torch.int32), original_bits)
    assert torch.equal(starts.cpu(), cpu_starts) and torch.equal(ends.cpu(), cpu_ends)


@device_test
@pytest.mark.parametrize(
    "pattern,start,end",
    [
        ("random", 0, 16384),
        ("random", 16384, 16384),
        ("random", 127, 128),
        ("random", 129, 2176),
        ("random", 127, 2175),
        ("random", 127, 2176),
        ("random", 14208, 16384),
        ("equal", 0, 16384),
        ("quantized", 0, 16384),
        ("adjacent", 0, 16384),
        ("negative", 0, 16384),
        ("zero", 0, 16384),
        ("special", 127, 16383),
    ],
)
def test_decode_boundaries(pattern, start, end):
    values = torch.randn(16384, generator=torch.Generator().manual_seed(20261105))
    if pattern == "equal":
        values.fill_(1.0)
    elif pattern == "quantized":
        values = (torch.arange(16384) % 4).float()
    elif pattern == "adjacent":
        values = (torch.arange(16384, dtype=torch.int32) + 0x3F800000).view(
            torch.float32
        )
    elif pattern == "negative":
        values = -torch.arange(1, 16385, dtype=torch.float32)
    elif pattern == "zero":
        values.zero_()
        values[::2] = -0.0
    elif pattern == "special":
        values[::5] = float("nan")
        values[1::5] = float("inf")
        values[2::5] = -float("inf")
        values[3::5] = -0.0
        values[4::5] = 0.0
    check(
        values.reshape(1, 1, 16384, 1).npu(),
        torch.tensor([[start]], dtype=torch.int32).npu(),
        torch.tensor([[end]], dtype=torch.int32).npu(),
        2048,
    )


@device_test
@pytest.mark.parametrize(
    "b,q,n,g,k,strided",
    [
        (1, 1, 1, 1, 1, False),
        (2, 3, 257, 3, 17, False),
        (1, 29, 129, 1, 33, False),
        (2, 5, 513, 3, 65, False),
        (1, 1, 127, 1, 126, False),
        (1, 1, 128, 1, 128, False),
        (1, 1, 129, 1, 1, False),
        (1, 2, 4097, 1, 3072, False),
        (1, 2, 65536, 2, 1024, False),
        (1, 3, 65536, 1, 2048, False),
        (2, 3, 257, 2, 17, True),
        (0, 3, 129, 2, 32, False),
        (2, 0, 129, 2, 32, False),
        (2, 3, 129, 0, 32, False),
    ],
)
def test_public_shapes(b, q, n, g, k, strided):
    scores = torch.randn(b, q, n, g * 2 if strided else g).npu()
    if strided:
        scores = scores[..., ::2]
    windows = torch.zeros(b, q, 2, dtype=torch.int32)
    for batch in range(b):
        for query in range(q):
            choices = [
                (0, n),
                (n, n),
                (min(1, n), min(n, k)),
                ((n - k) // 2, (n - k) // 2 + k),
                (0, min(n, k + 1)),
                (1, 0),
            ]
            windows[batch, query] = torch.tensor(choices[(batch * q + query) % 6])
    windows = windows.npu()
    check(scores, windows[..., 0], windows[..., 1], k)


@device_test
@pytest.mark.parametrize("implementation", ["radix", "resident", "streaming"])
@pytest.mark.parametrize("k", [1, 256, 257])
def test_forced_plans(implementation, k):
    values = (torch.arange(1025, dtype=torch.int32) % 7).float()
    values[::17] = float("nan")
    values[1::17] = -0.0
    check(
        values.reshape(1, 1, 1025, 1).npu(),
        torch.tensor([[1]], dtype=torch.int32).npu(),
        torch.tensor([[1025]], dtype=torch.int32).npu(),
        k,
        implementation,
    )


@device_test
@pytest.mark.parametrize(
    "length,implementation",
    [
        (1024, "resident"),
        (2048, "resident"),
        (1024, "radix"),
        (2048, "streaming"),
        (16384, "radix"),
        (33792, "streaming"),
        (33792, "radix"),
        (65536, "streaming"),
    ],
)
@pytest.mark.parametrize("pattern", ["equal", "special"])
def test_aligned_row_selection(length, implementation, pattern):
    values = torch.ones(length)
    if pattern == "special":
        values = (torch.arange(length) % 19 - 9).float()
        values[::17] = float("nan")
        values[1::17] = float("inf")
        values[2::17] = -float("inf")
        values[3::17] = -0.0
    check(
        values.reshape(1, 1, length, 1).npu(),
        torch.tensor([[0]], dtype=torch.int32).npu(),
        torch.tensor([[length]], dtype=torch.int32).npu(),
        257,
        implementation,
    )
