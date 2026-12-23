"""Host-side tests of the real dispatch, reshaping and scale combination.

Only the three vector primitives are replaced, under pytest monkeypatch.
This is independent of the NPU accuracy suite and cannot be used in production.
"""

import os
from dataclasses import replace

import pytest
import torch

if __name__ == "__main__":
    if __package__:
        from ._test_runner import run_file
    else:
        from _test_runner import run_file

    raise SystemExit(run_file(__file__))

from . import INT8DequantPerBlockFwdOp, INT8QuantPerBlockFwdOp, INT8QuantPerTensorFwdOp
from .common import GroupKernel
from .reference import reference
from .verification import compare
from .workloads import load_cases


class HostVectors:
    """Check the launch contracts before evaluating a tile on CPU."""

    @staticmethod
    def check(x, rows, width):
        assert x.shape == (rows, width)
        assert x.is_contiguous()
        assert rows % 16 == 0
        assert width in (32, 64, 128)
        assert os.environ["TILELANG_ASCEND_MODE"] == "Developer"

    @staticmethod
    def extrema(rows, width):
        def reduce(x):
            HostVectors.check(x, rows, width)
            assert x.dtype == torch.float32
            return x.amin(1, keepdim=True), x.amax(1, keepdim=True)

        return reduce

    @staticmethod
    def encode(rows, width, bits):
        def encode_tile(x, factor, offset):
            HostVectors.check(x, rows, width)
            assert x.dtype == factor.dtype == offset.dtype == torch.float32
            assert factor.shape == offset.shape == (rows, 1)
            assert bits in (0, 4, 8)
            if bits == 4:
                values = ((x - offset) * factor).clamp(-8, 7)
            elif bits == 8:
                values = (x / factor).clamp(-127, 127)
            else:
                return (x / factor).clamp(-448, 448)
            return values.round().half().to(torch.int8)

        return encode_tile

    @staticmethod
    def decode(rows, width):
        def decode_tile(q, scale):
            HostVectors.check(q, rows, width)
            assert q.dtype == torch.int8
            assert scale.dtype == torch.float32 and scale.shape == (rows, 1)
            return q.half().float() * scale

        return decode_tile


@pytest.fixture
def host_vectors(monkeypatch):
    monkeypatch.setattr(
        GroupKernel, "_backend", staticmethod(lambda groups: HostVectors)
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1235)
        yield


def test_cpu_execution_is_not_a_fallback():
    with pytest.raises(ValueError, match="NPU"):
        INT8QuantPerTensorFwdOp()(torch.ones(8, 8))


@pytest.mark.parametrize("case", load_cases(), ids=lambda c: c.id)
def test_reduced_dispatch(case, host_vectors):
    """Use non-aligned lengths while retaining each case's dtype and options."""
    if case.name.startswith("INT4"):
        shape = (3, case.group_size * 2)
    elif len(case.shape) == 4:
        shape = (2, 3, 2, case.shape[-1])
    else:
        shape = (3, 259)
    case = replace(case, shape=shape)
    args = case.inputs()
    expected = reference(case.name, args, **case.options)
    got = case.operator()(*args)
    compare(case.name, got, expected)


@pytest.mark.parametrize("width", [1, 32, 64, 127, 128, 129, 1025])
def test_block_roundtrip_with_strided_input(width, host_vectors):
    backing = torch.randn(5, width * 2)
    x = backing[:, ::2]
    before = backing.clone()
    codes, scale = INT8QuantPerBlockFwdOp()(x)
    y = INT8DequantPerBlockFwdOp(torch.float32)(codes, scale)
    limit = scale.repeat_interleave(128, dim=1)[:, :width] * 0.5 + 1e-6
    assert ((x - y).abs() <= limit).all()
    assert y.is_contiguous()
    assert torch.equal(before, backing)


def test_invocations_do_not_share_scale_storage(host_vectors):
    op = INT8QuantPerTensorFwdOp()
    codes_a, scale_a = op(torch.full((3, 130), 127.0))
    codes_b, scale_b = op(torch.full((3, 130), -254.0))
    assert scale_a.item() == 1 and scale_b.item() == 2
    assert codes_a.eq(127).all()
    assert codes_b.eq(-127).all()
    assert scale_a.data_ptr() != scale_b.data_ptr()


def test_cross_chunk_extrema(host_vectors):
    x = torch.zeros(3, 4099)
    x[0, 0] = -254
    x[0, -1] = 127
    x[-1, -1] = 508
    codes, scale = INT8QuantPerTensorFwdOp()(x)
    assert scale.item() == 4
    assert codes[0, 0].item() == -64
    assert codes[-1, -1].item() == 127
