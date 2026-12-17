# Copyright (c) Tile-AI Organization.
# Licensed under the MIT License.
"""Correctness coverage for the BF16 BMK/BNK -> FP32 Batch GEMM example."""

import pytest
import torch
import tilelang
import tilelang.testing
from example_batch_gemm import batch_gemm


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "batch,m,n,k",
    [
        (1, 1024, 256, 256),
        (1, 1024, 768, 512),
        (2, 1024, 1024, 768),
        (2, 2048, 768, 1024),
        (1, 3072, 512, 512),
        (28, 2048, 2048, 2048),
    ],
    ids=[
        "single-k-tile",
        "rectangular-multi-k",
        "multi-batch-persistent",
        "reverse-swizzle-persistent-tail",
        "three-swizzle-windows",
        "default-shape",
    ],
)
def test_batch_gemm(batch, m, n, k):
    # The kernel has no tail masks: M must span complete four-row windows,
    # and N/K must be multiples of the fixed 256-element tiles.
    # Cases above cover idle cores, >28 output tiles, and reversed windows.
    generator = torch.Generator().manual_seed(0)
    # Multiples of 1/8 are exactly representable in BF16. Products and all
    # partial sums for these K values are exact in FP32, allowing zero tolerance.
    a = torch.randint(-4, 5, (batch, m, k), dtype=torch.int8, generator=generator).to(torch.bfloat16) / 8
    b = torch.randint(-4, 5, (batch, n, k), dtype=torch.int8, generator=generator).to(torch.bfloat16) / 8
    kernel = tilelang.compile(
        batch_gemm(batch, m, n, k),
        out_idx=-1,
        target="ascend",
        execution_backend="tvm_ffi",
    )
    actual = kernel(a.npu(), b.npu()).cpu()

    assert actual.shape == (batch, m, n)
    assert actual.dtype == torch.float32
    # Independent CPU FP32 reference; B is already BNK, not BKN.
    # Compare every batch and every output element, including later core tasks.
    for i in range(batch):
        expected = a[i].float() @ b[i].float().T
        torch.testing.assert_close(actual[i], expected, rtol=0, atol=0)
