"""Symmetric quantization boundaries, partitioning and scale accuracy."""

import os

import pytest
import torch

if __name__ == "__main__":
    if __package__:
        from ._test_runner import run_file
    else:
        from _test_runner import run_file

    raise SystemExit(run_file(__file__))

from . import INT8QuantPerBlockFwdOp, INT8QuantPerChannelFwdOp, INT8QuantPerTensorFwdOp
from .common import _apply, _broadcast, _chunks, _int8_operands, developer_mode
from .int8_quant import Granularity, MatrixLayout
from .reference import reference
from .verification import check, check_codes

ENCODERS = (INT8QuantPerTensorFwdOp, INT8QuantPerChannelFwdOp, INT8QuantPerBlockFwdOp)


@pytest.mark.parametrize("op_type", ENCODERS)
def test_rank_and_dtype(op_type):
    op = op_type()
    with pytest.raises(TypeError, match="torch.Tensor"):
        op([1, 2])
    with pytest.raises(ValueError, match="rank"):
        op(torch.ones(1, 2, 3))
    with pytest.raises(ValueError, match="positive width"):
        op(torch.empty(2, 0))
    with pytest.raises(ValueError, match="float16"):
        op(torch.ones(2, 128, dtype=torch.int32))


def test_empty_rows():
    x = torch.empty(0, 129)
    q, scale = INT8QuantPerBlockFwdOp()(x)
    assert q.shape == (0, 129) and scale.shape == (0, 2)
    assert q.dtype == torch.int8 and scale.dtype == torch.float32
    assert INT8QuantPerChannelFwdOp()(x)[1].shape == (0,)
    with pytest.raises(ValueError, match="maximum"):
        INT8QuantPerTensorFwdOp()(x)


@pytest.mark.parametrize("k", [1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257, 4099])
@pytest.mark.parametrize("mode", list(Granularity))
def test_layout_roundtrip(k, mode):
    # Give adjacent rows different values so carry into a padded segment is visible.
    x = torch.arange(3 * k).reshape(3, k)
    layout = MatrixLayout(3, k, mode)
    grouped = layout.groups(x)
    assert torch.equal(layout.restore(grouped), x)
    if mode is Granularity.BLOCK:
        assert grouped.size(1) == 128
        assert not grouped.reshape(3, -1)[:, k:].count_nonzero()
    if mode is Granularity.CHANNEL:
        assert grouped.shape == (3, k)
    if mode is Granularity.TENSOR:
        assert grouped.shape == (1, 3 * k)


@pytest.mark.parametrize(
    "k,width", [(1, 32), (32, 32), (33, 64), (65, 128), (129, 128), (258, 128)]
)
def test_vector_chunk_and_parameter_alignment(k, width):
    groups = torch.arange(17 * k).reshape(17, k).float()
    x, repeats = _chunks(groups)
    assert x.size(0) % 16 == 0 and x.size(1) == width
    assert x.is_contiguous()
    live = 17 * repeats
    assert torch.equal(x[:live].reshape(17, -1)[:, :k], groups)
    assert not x[live:].count_nonzero()
    factors = _broadcast(torch.arange(17), repeats, x.size(0))
    assert torch.equal(factors[:live, 0], torch.arange(17).repeat_interleave(repeats))
    assert (factors[live:] == 1).all()


def test_split_launch_preserves_tuple_order():
    launch_rows = []

    def build(rows, width):
        launch_rows.append(rows)

        def reduce_pair(x):
            return x[:, 0], x[:, 1]

        return reduce_pair

    x = torch.arange((16 * 32768 + 16) * 2).view(-1, 2)
    lo, hi = _apply(build, (), x)
    assert launch_rows == [16 * 32768, 16]
    assert torch.equal(lo, x[:, 0])
    assert torch.equal(hi, x[:, 1])


def test_mode_restoration_on_error(monkeypatch):
    key = "TILELANG_ASCEND_MODE"
    monkeypatch.setenv(key, "Expert")
    with pytest.raises(RuntimeError, match="synthetic"):
        with developer_mode():
            assert os.getenv(key) == "Developer"
            raise RuntimeError("synthetic failure")
    assert os.getenv(key) == "Expert"


def test_half_even(npu):
    x = torch.tensor([[127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5]])
    check(INT8QuantPerChannelFwdOp(), x)


def test_tiny_scale(npu):
    check(INT8QuantPerChannelFwdOp(), torch.tensor([[1e-37, -5e-38, 0.0]]))


@pytest.mark.parametrize("op_type", ENCODERS)
def test_all_zero_scale_is_one(op_type, npu):
    check(op_type(), torch.zeros(3, 129, dtype=torch.bfloat16))


def test_two_independent_tail_scales(npu):
    x = torch.zeros(2, 129)
    x[0, 0] = 127
    x[0, -1] = -254
    x[1, 0] = 381
    x[1, -1] = 508
    check(INT8QuantPerBlockFwdOp(), x)


def test_symmetric_code_distance():
    check_codes(
        torch.tensor([10], dtype=torch.int8), torch.tensor([11], dtype=torch.int8), 1
    )
    for a, b, limit in [(-128, 127, 1), (0, 2, 1), (0, 1, 0)]:
        with pytest.raises(AssertionError):
            check_codes(
                torch.tensor([a], dtype=torch.int8),
                torch.tensor([b], dtype=torch.int8),
                limit,
            )


def test_normalized_int8_operands():

    x = torch.tensor(
        [[1e-37, -5e-38, 0.0], [0.0, 0.0, 0.0], [1.0, -0.5, 0.0], [0.0, 0.0, 0.0]]
    )
    x[3].view(torch.int32).copy_(torch.tensor([190, -2147483553, 0], dtype=torch.int32))
    q, scale = reference("INT8QuantPerChannelFwdOp", (x,))
    peak = x.abs().amax(1)
    peak[3] = 0.0  # Simulate a device that flushed the subnormal inputs.
    adjusted, divisor, actual = _int8_operands(
        x, peak, torch.where(peak > 0, peak / 127, 1.0)
    )
    assert torch.equal(actual.view(torch.int32), scale.view(torch.int32))
    assert torch.equal(
        (adjusted / divisor[:, None]).round().clamp(-127, 127).to(torch.int8), q
    )
