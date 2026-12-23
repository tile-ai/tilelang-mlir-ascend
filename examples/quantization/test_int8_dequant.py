"""Scale shape, dtype and row indexing for INT8 reconstruction."""

import pytest
import torch

if __name__ == "__main__":
    if __package__:
        from ._test_runner import run_file
    else:
        from _test_runner import run_file

    raise SystemExit(run_file(__file__))

from . import (
    INT8DequantPerTensorFwdOp,
    INT8DequantPerChannelFwdOp,
    INT8DequantPerBlockFwdOp,
)
from .int8_quant import Granularity
from .verification import check

DECODERS = (
    INT8DequantPerTensorFwdOp,
    INT8DequantPerChannelFwdOp,
    INT8DequantPerBlockFwdOp,
)


@pytest.mark.parametrize("op_type", DECODERS)
def test_bad_out_dtype(op_type):
    with pytest.raises(ValueError, match="dtype"):
        op_type(out_dtype=torch.int8)


@pytest.mark.parametrize("op_type", DECODERS)
def test_codes_and_scale_types(op_type):
    op = op_type()
    with pytest.raises(ValueError, match="INT8"):
        op(torch.ones(2, 129), torch.ones(1))
    with pytest.raises(ValueError, match="FP32"):
        op(torch.ones(2, 129, dtype=torch.int8), torch.ones(1, dtype=torch.float16))
    with pytest.raises(TypeError, match="parameter"):
        op(torch.ones(2, 129, dtype=torch.int8), 1.0)


@pytest.mark.parametrize(
    "op_type,bad_shape",
    [
        (INT8DequantPerTensorFwdOp, ()),
        (INT8DequantPerTensorFwdOp, (2,)),
        (INT8DequantPerChannelFwdOp, (2, 1)),
        (INT8DequantPerChannelFwdOp, (129,)),
        (INT8DequantPerBlockFwdOp, (2, 1)),
        (INT8DequantPerBlockFwdOp, (4,)),
    ],
)
def test_reject_wrong_scale_shape(op_type, bad_shape):
    q = torch.ones(2, 129, dtype=torch.int8)
    with pytest.raises(ValueError, match="scale shape"):
        op_type()(q, torch.ones(bad_shape))


@pytest.mark.parametrize(
    "op_type,shape",
    [
        (INT8DequantPerTensorFwdOp, (1,)),
        (INT8DequantPerChannelFwdOp, (0,)),
        (INT8DequantPerBlockFwdOp, (0, 2)),
    ],
)
def test_empty_output_dtype(op_type, shape):
    q = torch.empty(0, 129, dtype=torch.int8)
    y = op_type(torch.bfloat16)(q, torch.empty(shape))
    assert y.shape == q.shape
    assert y.dtype == torch.bfloat16


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("op_type", DECODERS)
def test_signed_endpoints(op_type, dtype, npu):
    q = torch.tensor([[-128, -127, -1, 0, 1, 126, 127]], dtype=torch.int8).repeat(2, 19)
    op = op_type(dtype)
    params = {
        Granularity.TENSOR: torch.tensor([0.5]),
        Granularity.CHANNEL: torch.tensor([1.0, 2.0]),
        Granularity.BLOCK: torch.tensor([[1.0, 0.25], [2.0, 0.5]]),
    }
    check(op, q, params[op.granularity])


def test_cross_device_scale(npu):
    with pytest.raises(ValueError, match="input device"):
        INT8DequantPerTensorFwdOp()(
            torch.ones(1, 8, dtype=torch.int8, device="npu"), torch.ones(1)
        )
