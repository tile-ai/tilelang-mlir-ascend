"""Stage-one contracts, score-bit preservation and NPU key semantics."""

import contextlib
import os
from pathlib import Path
import sys

import pytest
import torch

if __name__ == "__main__":
    # The examples CI executes this file by path, outside its package. Let
    # pytest import it as a package module and propagate the actual test result.
    test_file = Path(__file__).resolve()
    sys.path.insert(0, str(test_file.parents[2]))
    os.environ["TILELANG_ASCEND_MODE"] = "Developer"
    raise SystemExit(
        pytest.main([str(test_file), "-vv", "-s", f"--confcutdir={test_file.parent}"])
    )

else:
    from .prepare import prepare_topk_inputs

with contextlib.suppress(ImportError):
    import torch_npu  # noqa: F401

HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()


@pytest.mark.parametrize(
    "shape",
    [(2, 3, 257, 3), (1, 29, 129, 1), (0, 3, 129, 2), (2, 0, 129, 2), (2, 3, 129, 0)],
)
@pytest.mark.parametrize("strided", [False, True])
def test_layout_and_empty_axes(shape, strided):
    b, q, n, g = shape
    x = torch.randn(b, q, n, g * 2 if strided else g)
    if strided:
        x = x[..., ::2]
    starts = torch.zeros(b, q, dtype=torch.int32)
    ends = torch.full((b, q), n, dtype=torch.int32)
    p = prepare_topk_inputs(x, starts, ends, 17)
    assert p.output_shape == (b, q, g, 17)
    assert p.score_bits.shape == (b * q * g, n)
    torch.testing.assert_close(
        p.score_bits, x.view(torch.int32).permute(0, 1, 3, 2).reshape(b * q * g, n)
    )
    assert (p.limits == 17).all()


@pytest.mark.parametrize(
    "start,end,limit", [(0, 10, 4), (3, 5, 2), (10, 10, 0), (7, 2, 0), (0, 4, 4)]
)
def test_windows_and_owned_storage(start, end, limit):
    x = torch.randn(1, 1, 10, 2)
    s, e = (
        torch.tensor([[start]], dtype=torch.int32),
        torch.tensor([[end]], dtype=torch.int32),
    )
    p = prepare_topk_inputs(x, s, e, 4)
    before = p.score_bits.clone()
    x.zero_()
    s.zero_()
    e.zero_()
    assert torch.equal(p.score_bits, before)
    assert p.starts.item() == start and p.ends.item() == end
    assert p.limits.tolist() == [limit, limit]


@pytest.mark.parametrize("k", [0, -1, 11, 2.0, True])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="top_k"):
        prepare_topk_inputs(
            torch.zeros(1, 1, 10, 1),
            torch.zeros(1, 1, dtype=torch.int32),
            torch.zeros(1, 1, dtype=torch.int32),
            k,
        )


@pytest.mark.parametrize("bound", [-1, 11])
@pytest.mark.parametrize("which", [0, 1])
def test_invalid_bounds(bound, which):
    windows = [
        torch.zeros(1, 1, dtype=torch.int32),
        torch.zeros(1, 1, dtype=torch.int32),
    ]
    windows[which].fill_(bound)
    with pytest.raises(ValueError, match="within"):
        prepare_topk_inputs(torch.zeros(1, 1, 10, 1), *windows, 4)


def test_special_score_bits():
    bits = torch.tensor(
        [0, -2147483648, 2139095040, -8388608, 2143289345, -4194303], dtype=torch.int32
    )
    p = prepare_topk_inputs(
        bits.view(torch.float32).reshape(1, 1, 6, 1),
        torch.tensor([[0]], dtype=torch.int32),
        torch.tensor([[6]], dtype=torch.int32),
        3,
    )
    assert torch.equal(p.score_bits.reshape(-1), bits)
    with pytest.raises(RuntimeError, match="NPU"):
        p.ordered_keys()


@pytest.mark.skipif(not HAS_NPU, reason="requires Ascend NPU")
@pytest.mark.parametrize("length", [1, 257, 1024, 1025, 16384])
def test_device_keys(length, monkeypatch):
    monkeypatch.setenv("TILELANG_ASCEND_MODE", "Developer")
    x = torch.randn(2, 3, length, 3)
    x.reshape(-1)[:6] = torch.tensor(
        [0.0, -0.0, float("inf"), -float("inf"), float("nan"), -1.0]
    )[: min(6, x.numel())]
    starts = torch.zeros(2, 3, dtype=torch.int32)
    ends = torch.full((2, 3), length, dtype=torch.int32)
    ends[0, 1] = 0
    starts[1, 0] = length // 2
    p = prepare_topk_inputs(x.npu(), starts.npu(), ends.npu(), 1)
    got = p.ordered_keys().cpu()
    bits = x.view(torch.int32).permute(0, 1, 3, 2).reshape(18, length).long()
    absolute = bits & 0x7FFFFFFF
    expected = torch.where(bits < 0, 0x7FFFFFFF - absolute, 0x80000000 + absolute)
    expected[absolute == 0] = 0x80000000
    expected[absolute > 0x7F800000] = 0xFFFFFFFF
    positions = torch.arange(length)[None, :]
    valid = (positions >= starts.reshape(-1).repeat_interleave(3)[:, None]) & (
        positions < ends.reshape(-1).repeat_interleave(3)[:, None]
    )
    expected[~valid] = -1
    assert torch.equal(got, expected)
