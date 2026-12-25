#!/bin/bash
# Runs the full TIR -> TLIR -> HIVM pipeline for the c2d_im2col example.
# Usage: bash examples/elementwise/run_im2col_pipeline.sh
set -e
cd "$(dirname "$0")/../.."

TVM_LIBRARY_PATH="$(pwd)/build/tvm" LD_LIBRARY_PATH="$(pwd)/build/tvm:$LD_LIBRARY_PATH" \
  python3 examples/elementwise/example_tlir_im2col.py 2>&1 \
  | sed -n '/^module {/,/^}/p' > /tmp/im2col_tlir.mlir

echo "=== TLIR (TIR -> TLIR) ==="
cat /tmp/im2col_tlir.mlir

echo ""
echo "=== HIVM (TLIR -> HIVM lowering) ==="
build/tilelangir/tools/tilelangir-opt/tilelangir-opt \
  --tilelangir-convert-tl-to-hivm /tmp/im2col_tlir.mlir
