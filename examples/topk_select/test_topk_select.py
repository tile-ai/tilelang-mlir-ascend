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
    from .plans import select_implementation, workspace_bytes, WORKSPACE_LIMIT

with contextlib.suppress(ImportError):
    import torch_npu  # noqa: F401

HAS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
_DIAGNOSED = False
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
        assert workspace_bytes((length + 63) // 64 * 64) <= WORKSPACE_LIMIT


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
        actual = output.cpu().sort(-1).values
        if not torch.equal(actual, expected):
            diagnose_long_row()
        assert torch.equal(actual, expected)
    assert torch.equal(scores.cpu().contiguous().view(torch.int32), original_bits)
    assert torch.equal(starts.cpu(), cpu_starts) and torch.equal(ends.cpu(), cpu_ends)


def diagnose_long_row():
    """Preserve a bounded device trace when the first numerical check fails."""
    global _DIAGNOSED
    if _DIAGNOSED:
        return
    _DIAGNOSED = True
    import tilelang
    import subprocess
    from tilelang.contrib import bishengir
    from . import radix_select

    raw = torch.ones((1, 16384), device="npu").view(torch.int32)
    starts = torch.zeros(1, dtype=torch.int32, device="npu")
    ends = torch.full_like(starts, 16384)
    expected = torch.arange(2048, dtype=torch.int32)
    original_compile = radix_select.compile_kernel
    original_mlir_compile = bishengir.compile_mlir

    def capture_compile(input_path, output_path, **kwargs):
        trace_dir = Path("testing/npuir/output/topk-compiler")
        trace_dir.mkdir(parents=True, exist_ok=True)
        (trace_dir / "input.mlir").write_text(Path(input_path).read_text())
        command = bishengir.build_compile_command(input_path, output_path, **kwargs)
        command += ["--print-after-all", "--mlir-disable-threading"]
        with (trace_dir / "passes.mlir").open("w") as trace:
            result = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=trace, text=True
            )
        if result.returncode:
            print((trace_dir / "passes.mlir").read_text()[-4000:], flush=True)
            return original_mlir_compile(input_path, output_path, **kwargs)
        return bishengir.CommandResult(command, result.returncode, result.stdout, "")

    try:
        for tile in (512, 1056, 1024):
            bishengir.compile_mlir = (
                capture_compile if tile == 1024 else original_mlir_compile
            )

            def compile_diagnostic(main):
                return tilelang.compile(
                    main,
                    target="npuir",
                    pass_configs={
                        tilelang.PassConfigKey.NPUIR_ENABLE_AUTO_MULTI_BUFFER: False,
                        tilelang.PassConfigKey.NPUIR_DISABLE_HIVM_AUTO_INJECT_SYNC: False,
                    },
                )

            radix_select.compile_kernel = compile_diagnostic
            radix_select.build_selector.cache_clear()
            out = torch.full((1, 2048), -7, dtype=torch.int32, device="npu")
            print(
                f"TopK diagnostic: equal N=16384 K=2048 tile={tile}",
                flush=True,
            )
            kernel = radix_select.build_selector(
                1, 16384, 2048, 1, tile, False, True, raw.device.index, False
            )
            kernel(raw, starts, ends, out)
            torch.npu.synchronize()
            actual = out.cpu()[0].sort().values
            print(
                f"TopK diagnostic: match={torch.equal(actual, expected)}, "
                f"padding={(actual == 16384).sum().item()}, "
                f"first={actual[:16].tolist()}, last={actual[-16:].tolist()}",
                flush=True,
            )
    finally:
        bishengir.compile_mlir = original_mlir_compile
        radix_select.compile_kernel = original_compile
        radix_select.build_selector.cache_clear()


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
