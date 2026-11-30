"""Shared TileLang helpers for FlashMask prefill kernels."""

import os
from typing import Any

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

_NEG = -1.0e30

# bisheng --cce-aicore-only does not search the host libstdc++ by default.
_CXX_FLAGS: list[str] = []
_cxx_root = "/usr/include/c++"
if os.path.isdir(_cxx_root):
    _versions = sorted(name for name in os.listdir(_cxx_root) if name[:1].isdigit())
    if _versions:
        _base = os.path.join(_cxx_root, _versions[-1])
        _CXX_FLAGS.append("-I" + _base)
        _triples = []
        for _name in sorted(os.listdir(_base)):
            if os.path.isfile(os.path.join(_base, _name, "bits", "c++config.h")):
                _triples.append(_name)
        _triples.sort(key=lambda name: ("linux" not in name, name))
        if _triples:
            _CXX_FLAGS.append("-I" + os.path.join(_base, _triples[0]))


def _simdvf_reduce(src, dst, rtype: str, dim: int, clear: bool = True) -> None:
    """Emit a T.reduce intrin inside a SimdVF region, bypassing the
    language-level shape check.

    ``tilelang.ascend.language.reduce_op.reduce`` only accepts a dst of
    ``src.shape[:dim] + src.shape[dim+1:]`` (e.g. (64,) for a (64, N) row
    reduce), but ``AscendSimdVFLowerParallel`` stores each row's result as a
    full 64-lane vector at element offset ``rep * 64`` (see the ``dst_off``
    emission), so the dst buffer must actually hold ``outer * 64`` elements
    -- with a (64,) dst every store lands out of bounds (probe_simdreduce.py).
    The intrin emission is byte-for-byte what the wrapper does after its
    check; only the mismatched validation is skipped.
    """
    from tilelang.language.common import evaluate
    from tilelang.language.reduce_op import _REDUCE_OP_KEY
    from tilelang.utils.language import to_tile_region
    from tvm import tirx

    return evaluate(
        tirx.call_intrin(
            "handle",
            tirx.op.Op.get(_REDUCE_OP_KEY),
            to_tile_region(src, access_type="r"),
            to_tile_region(dst, access_type="w"),
            rtype,
            dim,
            clear,
        )
    )


# --- Python-level patch: hardware exp() inside SimdVF regions ---
#
# The SimdVF parallel lowerer whitelists legacy "tir.exp"/"tir.log"/
# "tir.sqrt"/"tir.fabs" calls and maps them to native VF instructions
# (simd_vexp/simd_vln/simd_vsqrt/simd_vabs,
# ascend_simdvf_lower_parallel.cc:274-286) -- but this tirx fork
# registers every intrinsic as "tirx.*", so "tir.exp" never existed in
# the op registry and T.exp inside a SimdVF region was rejected as
# unsupported (forcing scalar SimtVF exp: 256 threads x ~32 scalar exp
# per lane group per tile). The FFI exposes ir.RegisterOp /
# ir.RegisterOpAttr, so the missing op is registered from Python; the
# tracer additionally requires the "TCallEffectKind" attr (probe
# verified: max err vs torch.exp == 0.0). simdvf_exp() emits the raw
# tvm.tirx.expr.Call("tir.exp", ...) that the lowerer lowers to vexp.
# No tilelang source change.
import tvm as _tvm


def _register_simdvf_exp() -> Any:
    from tvm.tirx.expr import CallEffectKind

    api = _tvm.ir._ffi_api
    try:
        api.RegisterOp("tir.exp", "vector exp (SimdVF lowering)")
    except Exception:
        pass  # already registered on module reload
    api.RegisterOpAttr("tir.exp", "TCallEffectKind", CallEffectKind.Pure, 10)
    return _tvm.ir.Op.get("tir.exp")


_SIMDVF_EXP_OP = _register_simdvf_exp()


def simdvf_exp(x: Any) -> Any:
    """exp() for use inside T.SimdVF() regions: lowered to the native
    simd_vexp instruction via the Python-registered "tir.exp" op (see
    above). Plain T.exp stays required inside T.SimtVF regions."""
    return _tvm.tirx.expr.Call(x.dtype, _SIMDVF_EXP_OP, [x])


def _make_block_keep(mask_dim, causal, seq_q, seq_k, block_m, block_n):
    """Build the in-kernel whole-block-keep test (replaces the host flags).

    Returns ``block_keep(ext, m0, j1) -> 0/1 scalar``: 1 means every (q, k)
    pair of the q tile starting at ``m0`` and k block ``j1`` passes the mask,
    so the scaled scores are already the masked scores and the per-element
    keep chain can be skipped.  ``ext`` is the ``[2, mask_dim]`` float32
    extrema tile of the k block (row 0 = per-column max, row 1 = min).

    Specialized to the production CONJUNCTIVE layout: D=2 noncausal,
    ``keep = (q < b0) & (q >= b1)`` -- a conjunction decomposes into
    per-limb block-extrema tests.  The interface asserts this layout
    (union layouts -- D=2 causal, D=4 -- and D=1 are rejected host-side:
    the whole-block keep of a disjunction is not block-extrema testable).
    ``mask_dim``/``causal`` stay in the signature for call-site
    compatibility only.
    The bounds are exact f32 integers for real values (< 2^24) and the
    1<<30 padding sentinel (a power of two); dead keys (b0 = 0) drag the
    min row to 0 and veto the block, exactly like the host derivation.

    FM_FORCE_FAST=1/0 (perf probe only) folds the test to a Python constant
    at trace time, which removes the runtime branch / mask chain from the
    traced IR entirely -- used to A/B the cost of the extrema read + branch.
    """
    force = os.environ.get("FM_FORCE_FAST", "")
    if force in ("0", "1"):
        value = int(force)
        return lambda ext, m0, j1: value

    def block_keep(ext, m0, j1):
        q_min = T.cast(m0, "float32")
        q_max = T.cast(T.min(m0 + block_m, seq_q) - 1, "float32")
        tail_ok = T.if_then_else(
            (j1 + 1) * block_n <= seq_k, T.float32(1), T.float32(0)
        )
        # U limb: min(b0) - 1 >= q_max (dead keys veto via min(b0) = 0).
        umin_ok = T.if_then_else(
            ext[1, 0] - 1.0 >= q_max, T.float32(1), T.float32(0)
        )
        # L limb: max(b1) <= q_min.
        lmax_ok = T.if_then_else(ext[0, 1] <= q_min, T.float32(1), T.float32(0))
        return umin_ok * lmax_ok * tail_ok

    return block_keep


def _tile_dtype(dtype: str) -> str:
    """Map a torch dtype name to a TileLang scalar dtype string."""
    if dtype in ("float16", "bfloat16", "float32"):
        return dtype
    raise ValueError(f"Unsupported kernel dtype: {dtype}")


def _threads(block_m: int, block_n: int) -> int:
    extent = block_m * block_n
    if extent >= 256:
        return 256
    if extent >= 128:
        return 128
    return 64


def kept_score(i, j, q_start, b0, b1):
    """Per-lane keep flag of the non-causal D=2 interval layout:
    ``keep = (q < b0) & (q >= b1)``.  This stays SimtVF form: the
    SimdVF parallel lowerer only accepts store-only bodies built from
    +/-/*// and loads, so comparisons cannot be expressed there.  The
    flag feeds a branchless SimdVF score-mask store downstream."""
    q_i = q_start + i
    keep = T.if_then_else(q_i < b0[j], T.float32(1), T.float32(0))
    keep = T.if_then_else(q_i < b1[j], T.float32(0), keep)
    return keep
