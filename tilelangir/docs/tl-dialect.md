# TL dialect (TLIR) v0.1

Restricted TileLang tile-level IR between TVM TIR and HIVM. v0.1 covers
expert-mode elementwise add/sub/mul/div/max/min and the `set_flag` cross-pipe
sync primitive: parse/print, TIR → TLIR import, and
expert-mode elementwise add/sub/mul/div/max/min/atomic_add: parse/print, TIR → TLIR import, and
expert-mode elementwise add/sub/mul/div/max/min/verf: parse/print, TIR → TLIR import, and
expert-mode elementwise add/sub/mul/div/max/min and pad: parse/print, TIR → TLIR import, and
expert-mode elementwise add/sub/mul/div/max/min/flip: parse/print, TIR → TLIR import, and
expert-mode elementwise add/sub/mul/div/max/min and concat: parse/print, TIR → TLIR import, and
expert-mode elementwise add/sub/mul/div/max/min and gemm-style matrix
multiply (`tl.dot`): parse/print, TIR → TLIR import, and
`tilelangir-convert-tl-to-hivm`.

## Attributes

| Attr | Cases |
|------|--------|
| `#tl.address_space<...>` | `gm`, `ub`, `l1`, `l0` |
| `#tl.layout<...>` | `nd`, `nz` |
| `#tl.core_type<...>` | `aic`, `aiv`, `mix` |
| `#tl.pipe<...>` | `pipe_s`, `pipe_v`, `pipe_m`, `pipe_mte1`, `pipe_mte2`, `pipe_mte3`, `pipe_all`, `pipe_mte4`, `pipe_mte5`, `pipe_v2`, `pipe_fix` |

`#tl.address_space` is intended as a memref memory space.
`#tl.core_type` is a function attribute (`tl.core_type = #tl.core_type<aiv>`).
`#tl.pipe` names the HIVM-style execution pipes used by `tl.set_flag`.

## Operations

| Op | Meaning |
|----|---------|
| `tl.alloc` | Allocate a tile buffer |
| `tl.copy` | Same-shape DMA-style copy (spaces may differ) |
| `tl.add` | Destination-style elementwise add |
| `tl.print` | Debug-print a scalar or buffer (lowers to `hivm.hir.debug`) |
| `tl.sub` | Destination-style elementwise subtract (`out = lhs - rhs`) |
| `tl.mul` | Destination-style elementwise multiply |
| `tl.div` | Destination-style elementwise divide (`out = lhs / rhs`) |
| `tl.max` | Destination-style elementwise maximum |
| `tl.vbitcast` | Reinterpret a buffer's bits as a different element type (same shape, same bit width, no destination operand) |
| `tl.min` | Destination-style elementwise minimum |
| `tl.vrelu` | Elementwise ReLU: `dst = max(src, 0)` (lowers to `hivm.hir.vrelu`) |
| `tl.set_flag` | Set a cross-pipe sync flag/event (`set_pipe`, `wait_pipe`, `event_id`) |
| `tl.wait_flag` | Wait on a cross-pipe sync flag/event (`set_pipe`, `wait_pipe`, `event_id`) |
| `tl.atomic_add` | Atomic elementwise add in place (`dst += src`; spaces may differ, no copy-back) |
| `tl.verf` | Destination-style erf approximation (lowers to a polynomial of `hivm.hir.vmul`/`vadd`) |
| `tl.pad` | Destination-style pad along one dimension (`AttrSizedOperandSegments`; static amounts in `static_low`/`static_high`, dynamic amounts via `low`/`high` operands) |
| `tl.flip` | Destination-style flip along `axis` |
| `tl.concat` | Destination-style concat of variadic tile buffers along a static axis |
| `tl.dot` | Matrix multiply (`c = c + a * b`, or `c = a * b` when the init condition operand is true) |

```mlir
func.func @elemwise_add(%gm_a: memref<64xf32, #tl.address_space<gm>>,
                        %gm_b: memref<64xf32, #tl.address_space<gm>>,
                        %gm_c: memref<64xf32, #tl.address_space<gm>>)
    attributes {tl.core_type = #tl.core_type<aiv>} {
  %ub_a = tl.alloc : memref<64xf32, #tl.address_space<ub>>
  %ub_b = tl.alloc : memref<64xf32, #tl.address_space<ub>>
  %ub_c = tl.alloc : memref<64xf32, #tl.address_space<ub>>
  tl.copy %gm_a -> %ub_a : memref<64xf32, #tl.address_space<gm>>, memref<64xf32, #tl.address_space<ub>>
  tl.copy %gm_b -> %ub_b : memref<64xf32, #tl.address_space<gm>>, memref<64xf32, #tl.address_space<ub>>
  tl.add ins(%ub_a, %ub_b) outs(%ub_c) : memref<64xf32, #tl.address_space<ub>>
  tl.copy %ub_c -> %gm_c : memref<64xf32, #tl.address_space<ub>>, memref<64xf32, #tl.address_space<gm>>
  return
}
```

`tl.dot` takes the two input matrices, a boolean init-condition operand (true
means overwrite the output, false means accumulate into it), and writes into
an output matrix, typically allocated in the `l0` address space (HIVM's
accumulator space):

```mlir
func.func @gemm(%gm_a: memref<32x16xf32, #tl.address_space<gm>>,
                %gm_b: memref<16x64xf32, #tl.address_space<gm>>,
                %gm_c: memref<32x64xf32, #tl.address_space<gm>>)
    attributes {tl.core_type = #tl.core_type<aiv>} {
  %ub_a = tl.alloc : memref<32x16xf32, #tl.address_space<ub>>
  %ub_b = tl.alloc : memref<16x64xf32, #tl.address_space<ub>>
  %l0_c = tl.alloc : memref<32x64xf32, #tl.address_space<l0>>
  tl.copy %gm_a -> %ub_a : memref<32x16xf32, #tl.address_space<gm>>, memref<32x16xf32, #tl.address_space<ub>>
  tl.copy %gm_b -> %ub_b : memref<16x64xf32, #tl.address_space<gm>>, memref<16x64xf32, #tl.address_space<ub>>
  %true = arith.constant true
  tl.dot ins(%ub_a, %ub_b, %true) outs(%l0_c) : memref<32x16xf32, #tl.address_space<ub>>, memref<16x64xf32, #tl.address_space<ub>>, memref<32x64xf32, #tl.address_space<l0>>
  tl.copy %l0_c -> %gm_c : memref<32x64xf32, #tl.address_space<l0>>, memref<32x64xf32, #tl.address_space<gm>>
  return
}
```

Round-trip:

```bash
tilelangir-opt tilelangir/test/Dialect/TL/alloc-copy-add.mlir
tilelangir-opt tilelangir/test/Dialect/TL/dot.mlir
```

Lower to HIVM (expert-mode add subset: `memref.alloc` / `memref.copy` / `hivm.hir.vadd`):

```bash
tilelangir-opt --tilelangir-convert-tl-to-hivm \
  tilelangir/test/Dialect/TL/alloc-copy-add.mlir
```

```mlir
func.func @elemwise_pad(%gm_src: memref<60xf32, #tl.address_space<gm>>,
                        %gm_dst: memref<64xf32, #tl.address_space<gm>>)
    attributes {tl.core_type = #tl.core_type<aiv>} {
  %ub_src = tl.alloc : memref<60xf32, #tl.address_space<ub>>
  %ub_dst = tl.alloc : memref<64xf32, #tl.address_space<ub>>
  %pad_val = arith.constant 0.0 : f32
  tl.copy %gm_src -> %ub_src : memref<60xf32, #tl.address_space<gm>>, memref<60xf32, #tl.address_space<ub>>
  tl.pad ins(%ub_src) outs(%ub_dst) pad_value(%pad_val : f32) low() high() {static_low = array<i64: 0>, static_high = array<i64: 4>} : memref<60xf32, #tl.address_space<ub>>, memref<64xf32, #tl.address_space<ub>>
  tl.copy %ub_dst -> %gm_dst : memref<64xf32, #tl.address_space<ub>>, memref<64xf32, #tl.address_space<gm>>
  return
}
```

Round-trip:

```bash
tilelangir-opt tilelangir/test/Dialect/TL/alloc-copy-pad.mlir
```

Lower to HIVM (expert-mode pad subset: `memref.alloc` / `memref.copy` / `hivm.hir.vpad`):

```bash
tilelangir-opt --tilelangir-convert-tl-to-hivm \
  tilelangir/test/Dialect/TL/alloc-copy-pad.mlir
```
Lower `tl.dot` to HIVM (`memref.alloc` / `memref.copy` / `hivm.hir.mmadL1`, M/K/N
read from the operand memref shapes):

```bash
tilelangir-opt --tilelangir-convert-tl-to-hivm \
  tilelangir/test/Conversion/TLToHIVM/dot.mlir
```

This pass does not inject HACC / FFTS / workspace ABI.

### `tl.set_flag`

`tl.set_flag` mirrors `hivm.hir.set_flag`: it signals an event on `set_pipe`
that a consumer on `wait_pipe` can later wait on. `event_id` is any
signless integer value; it is widened to `i64` during `TIR -> TLIR` lowering
the same way the legacy NPUIR path widens `tl.npuir_set_flag`'s event id.

```mlir
%c0_i64 = arith.constant 0 : i64
tl.set_flag[#tl.pipe<pipe_mte2>, #tl.pipe<pipe_v>, %c0_i64] : i64
```

lowers to:

```mlir
hivm.hir.set_flag[<PIPE_MTE2>, <PIPE_V>, %c0_i64]
```

Round-trip and conversion tests:

```bash
tilelangir-opt tilelangir/test/Dialect/TL/alloc-copy-add-set-flag.mlir
tilelangir-opt --tilelangir-convert-tl-to-hivm \
  tilelangir/test/Conversion/TLToHIVM/alloc-copy-add-set-flag.mlir
```

`tl.wait_flag` is not part of this subset yet; it can follow the same
pattern (`TL_PipeAttr` × 2 + an integer operand, lowering to
`hivm.hir.wait_flag`) in a follow-up change.

### `tl.wait_flag`

`tl.wait_flag` mirrors `hivm.hir.wait_flag`: it blocks `wait_pipe` until the
matching `tl.set_flag` on `set_pipe` has signaled `event_id`.

```mlir
%c0_i64 = arith.constant 0 : i64
tl.wait_flag[#tl.pipe<pipe_mte2>, #tl.pipe<pipe_v>, %c0_i64] : i64
```

lowers to:

```mlir
hivm.hir.wait_flag[<PIPE_MTE2>, <PIPE_V>, %c0_i64]
```

Round-trip and conversion tests:

```bash
tilelangir-opt tilelangir/test/Dialect/TL/alloc-copy-add-set-wait-flag.mlir
tilelangir-opt --tilelangir-convert-tl-to-hivm \
  tilelangir/test/Conversion/TLToHIVM/alloc-copy-add-set-wait-flag.mlir
```

Together, `tl.set_flag` and `tl.wait_flag` form a complete, runnable
cross-pipe sync pair.
## tl.arange
A destination-passing op that fills a buffer with a strided index sequence:
`tl.arange outs(%dst) offset(%offset) strides(%s0, %s1, ...) : T`.
`%dst` is written in place; `%offset` is a scalar `index` added to every
generated element, and `%s0, %s1, ...` are per-dimension `index` strides
(one per result dimension) used to compute each element's value from its
multi-dimensional position. Lowers to `hivm.hir.varange` with the same
`offset`/`strides` operands and `outs`, which is backed by a real hardware
vector-arange instruction on `ub`-resident buffers.
## tl.reshape

A pure view op (not destination-passing like tl.add/tl.cast): `%view = tl.reshape %src : T1 to T2`.
src and result share element type and total element count but may differ in
shape/rank. Lowers directly to `memref.reinterpret_cast` with contiguous
strides computed from the result shape -- no HIVM hardware op is involved.
