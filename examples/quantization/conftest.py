"""Local test setup. CPU-only machines can run contract and reference checks."""

import gc
import os

import pytest
import torch


@pytest.fixture
def npu():
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        if os.getenv("QUANT_REQUIRE_NPU") == "1":
            raise
        pytest.skip("requires torch_npu")
    if not torch.npu.is_available():
        if os.getenv("QUANT_REQUIRE_NPU") == "1":
            pytest.fail("no visible Ascend device")
        pytest.skip("no visible Ascend device")
    torch.manual_seed(1235)
    torch.npu.manual_seed_all(1235)
    yield torch.npu
    gc.collect()
    torch.npu.empty_cache()
