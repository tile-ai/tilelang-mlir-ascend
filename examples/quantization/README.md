# Quantization on Ascend NPUIR

Standalone examples adapted from [TileOPs PR #31](https://github.com/yyttt6/TileOPs/pull/31)
at commit `8febb6ed996312fead8b566c9fa87d3fa789b066`. The examples use the
NPUIR Developer APIs and PyTorch device operations. The ten public operators
are exported by this package. No separate TileOPs installation is required.

## Quick start

Use Python 3.11, PyTorch with E4M3FN support, a compatible torch_npu and CANN
stack, and a built TileLang NPUIR package on the Python path. Run from the
`examples` directory so the repository root does not shadow the installed
TileLang. Select a device assigned to the job before starting Python.

```bash
cd examples
export TILELANG_ASCEND_MODE=Developer
export QUANT_REQUIRE_NPU=1
python -m pytest -q quantization/test_manifest.py -k test_smoke
```

Encode and decode a matrix with a partial last block.

```python
import torch
import torch_npu

from quantization import INT8DequantPerBlockFwdOp, INT8QuantPerBlockFwdOp

x = torch.randn(5, 259, dtype=torch.float16, device="npu")
codes, scale = INT8QuantPerBlockFwdOp()(x)
restored = INT8DequantPerBlockFwdOp(out_dtype=x.dtype)(codes, scale)
assert codes.shape == restored.shape == x.shape
assert scale.shape == (5, 3)
```

When importing from a checkout with a working in-tree build, the package
can also be imported as `examples.quantization`.

## Operator contracts

Matrix inputs use shape `[M,K]`. Activation and weight inputs accept float16,
bfloat16 or float32. The last dimension must be positive. Scale and smoothing
tensors use float32 on the input device. INT8 decoding defaults to float16
and accepts `out_dtype=torch.bfloat16` or `out_dtype=torch.float32`.

| Public class | Inputs | Outputs |
| --- | --- | --- |
| INT8QuantPerTensorFwdOp | x | INT8 codes, scale [1] |
| INT8QuantPerChannelFwdOp | w | INT8 codes, scale [M] |
| INT8QuantPerBlockFwdOp | x | INT8 codes, scale [M,ceil(K/128)] |
| INT8DequantPerTensorFwdOp | codes, scale [1] | matrix [M,K] |
| INT8DequantPerChannelFwdOp | codes, scale [M] | matrix [M,K] |
| INT8DequantPerBlockFwdOp | codes, scale [M,ceil(K/128)] | matrix [M,K] |
| INT4QuantPerGroupFwdOp | w | packed INT8 [M,K/2], parameters [M*K/G,2] |
| FP8QuantPerBlockFwdOp | w | E4M3FN codes, scale [ceil(M/128),ceil(K/128)] |
| FP8QuantFwdOp | x [B,S,H,D] | scale [B,S,H], E4M3FN codes [B,S,H,D] |
| SmoothQuantFwdOp | x, smooth [K] | INT8 codes, scale [M] |

### INT8 and SmoothQuant

The scale is the maximum absolute value divided by 127. All-zero groups
use scale one. Encoding clamps to the symmetric range [-127,127] and
rounds ties to even. Decoding multiplies in float32 before converting
to the requested dtype. Row blocks never carry into the next row.

For tiny scales, the implementation preserves float32 subnormal bits and
normalizes the divisor before device division. SmoothQuant divides the
input by one nonzero factor per column before computing row maxima.

### Packed INT4

Set `group_size` to a positive even divisor of K, with 128 as the default.
One group uses the midpoint of its extrema as offset and range divided by
16 as scale. Constant groups use scale one. The even column is stored in
the high nibble. Padding repeats a valid value to preserve one-sided ranges.

```python
from quantization import INT4QuantPerGroupFwdOp
from quantization.int4_quant import unpack_int4

weights = torch.randn(4, 256, device="npu", dtype=torch.float16)
packed, params = INT4QuantPerGroupFwdOp(group_size=64)(weights)
signed = unpack_int4(packed).reshape(-1, 64).float()
decoded = signed * params[:, :1] + params[:, 1:]
approximation = decoded.reshape_as(weights)
```

### FP8

Block quantization uses independent 128 by 128 tiles with partial edges.
An all-zero tile uses scale one. Token quantization takes an independent
maximum over the last dimension and floors it at 1e-4 before dividing by
448. The token API returns the scale first, as in the source branch.

## Implementation

`vector.py` contains the three original NPUIR builders for extrema,
encoding and decoding. The shared driver in `common.py` splits groups
into width-32, 64 or 128 chunks, pads to 16 rows, and bounds each launch.
The family modules own the tensor layouts and public input constraints.

PyTorch on the device handles group packing, cross-chunk reduction, scale
preparation, smoothing, signed nibble assembly and the final E4M3FN cast.
Host references in `reference.py` are used only by tests. Tests in
`test_grouping.py` replace the three primitives locally with host operations
to exercise dispatch on small inputs. The operators have no CPU fallback.

## Correctness

The manifest expands the original dtype variants into 71 records in their
source order. The case identifiers are shared by accuracy and latency tests.

```bash
# From examples/ with QUANT_REQUIRE_NPU=1 for hardware validation
TILEOPS_QUANT_FULL=1 python -m pytest -q quantization
TILEOPS_QUANT_FULL=1 python -m pytest -q quantization/test_manifest.py -k spec10-
```

Only the full-size INT8 and FP8 quantization cases allow one adjacent
code, following the source verification contract. Their scales use
`rtol=1e-6` and `atol=0`. Set `TILEOPS_STRICT_CODES=1` to require exact
codes. The signed INT4 bytes, explicit tie cases and small cases are
checked without the one-code allowance.

For host-only checks, unset `QUANT_REQUIRE_NPU` and run the same suite.
Device cases skip when no NPU is visible. Those skips do not count as
a successful hardware validation.

## Standalone entry points

The example runner launches Python files directly. Test and benchmark
scripts invoke pytest on their own file and forward command-line options.
Running the report without arguments reads the manifest and prints usage.
The two-argument JSONL export remains available in script and module mode.

```bash
# From the repository root, using an installed NPUIR wheel
python examples/run_all.py --sequential --filter quantization/
python examples/quantization/test_manifest.py -k test_smoke
python examples/quantization/report.py --help
```

## Benchmarking

Run the benchmark file explicitly. Choose fresh output paths for each run.
The JSONL writer appends each completed record immediately. The CSV exporter
checks the case list, shapes, labels, options, medians and sample counts.

```bash
results=$(mktemp -d)
QUANT_RESULTS="$results/latency.jsonl" python -m pytest -vs quantization/bench_quantization.py
python -m quantization.report "$results/latency.jsonl" "$results/summary.csv"
```

Each case warms up three times and measures fifteen synchronized calls.
The reported median includes host dispatch and device-side PyTorch stages.
Logical GB/s uses the public input and output sizes. It does not measure
physical HBM traffic or assert a performance target.

### Workspace regression

For older prebuilt packages check [upstream fix #178](https://github.com/tile-ai/tilelang-mlir-ascend/pull/178).
The launcher must release temporary workspace after execution. The following
diagnostic records device free memory and PyTorch allocated and reserved
bytes for the original 8192 by 28672 BF16 case.

```bash
QUANT_TRACE_MEMORY=1 python -m pytest -vs quantization/bench_quantization.py -k spec10-
```

Review the free memory trend from call 3 to call 18. The diagnostic adds
synchronization and omits the latency fields. Run it separately from the
normal benchmark.
