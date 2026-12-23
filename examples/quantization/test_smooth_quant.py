"""SmoothQuant broadcasts factors along rows before taking the absolute maximum."""

import pytest
import torch

if __name__ == "__main__":
    if __package__:
        from ._test_runner import run_file
    else:
        from _test_runner import run_file

    raise SystemExit(run_file(__file__))

from . import SmoothQuantFwdOp
from .reference import reference
from .verification import check


@pytest.mark.parametrize("shape", [(3,), (3, 1), (1, 129), (128,), ()])
def test_parameter_shape(shape):
    with pytest.raises(ValueError, match="one smoothing"):
        SmoothQuantFwdOp()(torch.ones(3, 129), torch.ones(shape))


def test_parameter_precision():
    x = torch.ones(3, 128, dtype=torch.float16)
    with pytest.raises(ValueError, match="FP32"):
        SmoothQuantFwdOp()(x, torch.ones(128, dtype=torch.float16))


def test_empty_rows():
    codes, scale = SmoothQuantFwdOp()(torch.empty(0, 257), torch.ones(257))
    assert codes.shape == (0, 257)
    assert scale.shape == (0,)


def test_reference_preconditioning():
    x = torch.tensor([[127.0, 127.0], [0.0, 0.0]])
    smooth = torch.tensor([1.0, 2.0])
    codes, scale = reference("SmoothQuantFwdOp", (x, smooth))
    assert codes.tolist() == [[127, 64], [0, 0]]
    assert scale.tolist() == [1.0, 1.0]


def test_wide_smooth(npu):
    x = torch.randn(3, 32769, dtype=torch.bfloat16)
    x[1].zero_()
    check(SmoothQuantFwdOp(), x, torch.rand(x.size(1)) + 0.5)


def test_power_of_two_factors(npu):
    x = torch.tensor([[127.0, 127.0, -127.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    smooth = torch.tensor([1.0, 2.0, 4.0, 8.0])
    check(SmoothQuantFwdOp(), x, smooth)
