"""Adjacent signed nibbles and asymmetric INT4 group boundaries."""

import pytest
import torch

if __name__ == "__main__":
    if __package__:
        from ._test_runner import run_file
    else:
        from _test_runner import run_file

    raise SystemExit(run_file(__file__))

from . import INT4QuantPerGroupFwdOp
from .common import _chunks
from .int4_quant import unpack_int4
from .reference import reference
from .verification import check, compare


@pytest.mark.parametrize("size", [0, -2, 1, 3, 127, True, 64.0])
def test_unsupported_group_size(size):
    with pytest.raises(ValueError, match="even"):
        INT4QuantPerGroupFwdOp(size)


def test_group_must_end_at_row_boundary():
    # The total size is divisible by 128, but the row width is not.
    with pytest.raises(ValueError, match="divide"):
        INT4QuantPerGroupFwdOp(128)(torch.ones(2, 192))


def test_all_byte_encodings():
    packed = torch.arange(-128, 128, dtype=torch.int16).to(torch.int8).reshape(16, 16)
    q = unpack_int4(packed)
    assert q.shape == (16, 32)

    def signed(nibble):
        return nibble if nibble < 8 else nibble - 16

    expected = []
    for value in range(128, 384):
        expected.extend([signed((value % 256) // 16), signed(value % 16)])
    assert q.flatten().tolist() == expected


def test_signed_order():
    packed = torch.tensor([[-128, -1, 7, 120]], dtype=torch.int8)
    assert unpack_int4(packed).tolist() == [[-8, 0, -1, -1, 0, 7, 7, -8]]


def test_asymmetric_padding():
    groups = torch.tensor([[1.0, 2.0], [-3.0, -4.0]])
    chunks, repeats = _chunks(groups, asymmetric=True)
    assert repeats == 1 and chunks.shape == (16, 32)
    torch.testing.assert_close(chunks[:2].amin(1), groups.amin(1))
    torch.testing.assert_close(chunks[:2].amax(1), groups.amax(1))


def test_constant_reference_uses_unit_scale():
    x = torch.tensor([[2.0, 2.0, -3.0, -3.0]])
    packed, params = reference("INT4QuantPerGroupFwdOp", (x,), group_size=2)
    assert packed.tolist() == [[0, 0]]
    assert params.tolist() == [[1.0, 2.0], [1.0, -3.0]]


def test_no_adjacent_byte_allowance():
    with pytest.raises(AssertionError):
        compare(
            "INT4QuantPerGroupFwdOp",
            torch.tensor([1], dtype=torch.int8),
            torch.tensor([2], dtype=torch.int8),
            manifest=True,
        )


def test_constant_positive_and_negative_groups(npu):
    x = torch.stack((torch.full((8194,), 2.0), torch.full((8194,), -3.0)))
    check(INT4QuantPerGroupFwdOp(8194), x)


@pytest.mark.parametrize("size", [2, 62, 64, 126, 130, 256, 4096])
def test_packed_tail_and_parameters(size, npu):
    x = (
        torch.arange(size * 6, dtype=torch.float32).reshape(3, size * 2).remainder(16)
        - 8
    )
    check(INT4QuantPerGroupFwdOp(size), x.half())
