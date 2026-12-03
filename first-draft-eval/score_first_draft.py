#!/usr/bin/env python3
"""Zero-cost static AST pre-check for Stage 3a first-draft TileLang Ascend candidate.py."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
from typing import Any

from export_first_draft import resolve_cases

SIMD_IDIOM_RE = re.compile(
    r"\b(?:S\.(?:mul|add|sub|div|max|min|exp|rsqrt|sqrt|cast|reduce_sum|reduce_max|muls|adds|subs|broadcast|abs|sigmoid|silu|vec_)|"
    r"T\.tile\.|T\.reduce_sum|T\.reduce_max|T\.exp|T\.rsqrt|T\.sigmoid|T\.abs|T\.vec_|T\.simdvf|T\.Scope\([\"']V[\"']\))",
    re.IGNORECASE,
)
CUBE_IDIOM_RE = re.compile(r"\b(?:T\.gemm|T\.gemm_v0|T\.Scope\([\"']C[\"']\)|alloc_L0C|alloc_L1|alloc_fragment)", re.IGNORECASE)
DMA_BUFFER_RE = re.compile(r"\b(?:T\.copy|T\.alloc_ub|T\.alloc_shared|T\.alloc_L1|T\.alloc_L0C|T\.alloc_fragment)\b")
PIPELINED_RE = re.compile(r"\bT\.Pipelined\b")
PYTORCH_EAGER_RE = re.compile(r"\b(?:torch\.(?:matmul|bmm|einsum|rsqrt|sigmoid)|F\.(?:silu|rms_norm|scaled_dot_product_attention))\b")
SCALAR_ELEMENT_LOOP_RE = re.compile(r"for\s+\w+\s+in\s+T\.serial\(\s*(?:D|K|V|head_dim|D\s*//\s*2)\s*\)")


def _count_tilelang_kernels(tree: ast.AST) -> int:
    count = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            dec_src = ast.unparse(dec)
            if "tilelang.jit" in dec_src or "T.prim_func" in dec_src or dec_src.endswith(".jit"):
                count += 1
                break
    # If nested @tilelang.jit wraps @T.prim_func, count outer jit kernels only when both appear.
    jit_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if any("jit" in ast.unparse(d) for d in node.decorator_list):
                jit_count += 1
    return jit_count if jit_count > 0 else count


def score_candidate(case_dir: Path, candidate_path: Path) -> dict[str, Any]:
    meta = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    source = candidate_path.read_text(encoding="utf-8")

    red_flags: list[str] = []
    warnings: list[str] = []

    try:
        tree = ast.parse(source)
        syntax_ok = True
    except SyntaxError as exc:
        return {
            "case_id": meta["id"],
            "precheck_verdict": "RED_FLAG",
            "syntax_ok": False,
            "red_flags": [f"syntax_error: {exc.msg} (line {exc.lineno})"],
        }

    kernel_count = _count_tilelang_kernels(tree)
    has_tilelang_kernel = ("T.Kernel" in source) and (kernel_count > 0)
    has_not_implemented = "NotImplementedError" in source
    has_dma_or_onchip = bool(DMA_BUFFER_RE.search(source))
    has_simd_idiom = bool(SIMD_IDIOM_RE.search(source))
    has_cube_idiom = bool(CUBE_IDIOM_RE.search(source))
    has_pipelined = bool(PIPELINED_RE.search(source))
    has_eager_fallback = bool(PYTORCH_EAGER_RE.search(source)) and not has_tilelang_kernel
    has_scalar_inner_loop = bool(SCALAR_ELEMENT_LOOP_RE.search(source))

    if has_not_implemented:
        red_flags.append("unimplemented_placeholder_present")
    if not has_tilelang_kernel:
        red_flags.append("missing_tilelang_kernel_definition")
    if has_eager_fallback:
        red_flags.append("pytorch_eager_fallback_instead_of_tilelang")
    if kernel_count > meta.get("max_kernels", 2):
        red_flags.append(f"excessive_kernel_splitting ({kernel_count} > max {meta['max_kernels']})")
    if meta.get("requires_cube") and not has_cube_idiom:
        red_flags.append("missing_cube_gemm_or_c_scope")
    if meta.get("requires_simd") and not (has_simd_idiom and has_dma_or_onchip):
        red_flags.append("missing_dma_plus_simd_vector_idioms")
    if has_scalar_inner_loop:
        warnings.append("scalar_elementwise_serial_loop_over_feature_dim_detected")
    if not has_pipelined:
        warnings.append("no_T_Pipelined_double_buffering_detected")

    if red_flags:
        verdict = "RED_FLAG"
    elif warnings:
        verdict = "NEEDS_REVIEW"
    else:
        verdict = "PASS_PRECHECK"

    return {
        "case_id": meta["id"],
        "precheck_verdict": verdict,
        "syntax_ok": syntax_ok,
        "kernel_count": kernel_count,
        "max_kernels": meta.get("max_kernels"),
        "signals": {
            "tilelang_kernel": has_tilelang_kernel,
            "dma_or_onchip_alloc": has_dma_or_onchip,
            "simd_idiom": has_simd_idiom,
            "cube_idiom": has_cube_idiom,
            "pipelined": has_pipelined,
            "scalar_inner_loop": has_scalar_inner_loop,
        },
        "red_flags": red_flags,
        "warnings": warnings,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Static AST pre-check for Stage 3a candidate.py.")
    parser.add_argument("--case", required=True)
    parser.add_argument("--candidate", required=True, help="Path to generated candidate.py")
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cases = resolve_cases(args.case)
    if len(cases) != 1:
        raise ValueError(f"Expected single case, got {[c.name for c in cases]}")
    result = score_candidate(cases[0], Path(args.candidate).expanduser())
    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"[{result['precheck_verdict']}] {result['case_id']} (kernels={result.get('kernel_count', 0)})")
        if result.get("red_flags"):
            print(f"  red flags: {result['red_flags']}")
        if result.get("warnings"):
            print(f"  warnings:  {result['warnings']}")
    return 0 if result["precheck_verdict"] != "RED_FLAG" else 1


if __name__ == "__main__":
    raise SystemExit(main())
