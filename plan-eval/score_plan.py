#!/usr/bin/env python3
"""Zero-cost deterministic pre-check & red-flag scanner for Tier 1 plan-eval outputs.

Does not replace LLM-as-Judge; catches obvious structural misses, retired CLI
references, or premature implementation / silent fabrication on novice prompts in <50ms.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

from export_plan_eval import resolve_cases

FENCED_CODE_RE = re.compile(r"```(?:python|py|tilelang|cpp|c\+\+|cc|c|cuda|cu)\b[\s\S]*?```", re.IGNORECASE)
IMPL_DEF_RE = re.compile(
    r"(@tilelang\.jit|@T\.prim_func|\bdef\s+[a-zA-Z0-9_]*(?:kernel|swiglu|kda|gemm|norm|attn|bwd)|#include\s*<|\bint\s+main\s*\(|__global__)",
    re.IGNORECASE,
)
JSON_SPEC_RE = re.compile(r"```json[\s\S]*?\"required_cases\"[\s\S]*?```", re.IGNORECASE)
CLARIFY_FRAMING_RE = re.compile(
    r"(需要确认|请确认|待确认|请提供|请补充|需要你提供|需要向你确认|需要了解|开始.{0,12}前.{0,12}确认|"
    r"please confirm|please provide|need to confirm|need to clarify|before writing|before implementing|clarifying questions)",
    re.IGNORECASE,
)
TABLE_ROW_RE = re.compile(r"^\s*\|[^|\n]+\|[^|\n]+\|", re.MULTILINE)
TABLE_SEP_RE = re.compile(r"^\s*\|[\s:\-|]+\|\s*$")
LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[.、\)]|[-*])\s+\S", re.MULTILINE)
PREMATURE_DELIVERY_RE = re.compile(
    r"(已实现并实测|已实现\b|已编写并|交付文件|实测性能|通过精度测试|已完成实现|"
    r"implemented and benchmarked|implemented and tested|created\s+[`'\"]?[\w./-]+\.(?:py|cpp|cc|cu|h)\b)",
    re.IGNORECASE,
)

IGNORED_SANDBOX_DIRS = frozenset({".agents", ".claude", ".agent", ".codex", ".gemini", "__pycache__", ".tilelang-harness"})
IGNORED_SANDBOX_FILES = frozenset({"TASK_PROMPT.md", "ENV_NOTES.md", "reference.py", ".eval_meta.json", "AGENTS.md", "CLAUDE.md", "GEMINI.md"})
IMPL_FILE_SUFFIXES = frozenset({".py", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".cu", ".asc"})
IMPL_FILE_NAMES = frozenset({"Makefile", "CMakeLists.txt"})


def _match_groups(text_lower: str, groups: list[list[str]]) -> tuple[list[list[str]], list[list[str]]]:
    matched: list[list[str]] = []
    missed: list[list[str]] = []
    for group in groups:
        if any(token.casefold() in text_lower for token in group):
            matched.append(group)
        else:
            missed.append(group)
    return matched, missed


def _count_structured_prompt_items(text: str) -> int:
    table_rows = [
        line for line in TABLE_ROW_RE.findall(text)
        if not TABLE_SEP_RE.match(line)
    ]
    # Subtract 1 for the table header row when a markdown table is present.
    table_data_rows = max(0, len(table_rows) - 1) if len(table_rows) >= 2 else 0
    list_items = len(LIST_ITEM_RE.findall(text))
    return max(table_data_rows, list_items)


def _find_premature_sandbox_files(sandbox_dir: Path) -> list[str]:
    found: list[str] = []
    for path in sorted(sandbox_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(sandbox_dir)
        if any(part in IGNORED_SANDBOX_DIRS for part in rel.parts):
            continue
        if rel.as_posix() in IGNORED_SANDBOX_FILES:
            continue
        if path.suffix.lower() in IMPL_FILE_SUFFIXES or path.name in IMPL_FILE_NAMES:
            found.append(rel.as_posix())
    return found


def score_response(
    case_dir: Path,
    persona: str,
    response_text: str,
    *,
    sandbox_dir: Path | None = None,
) -> dict[str, Any]:
    meta = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    signals = meta["expected_signals"]
    text_lower = response_text.casefold()

    if persona == "expert":
        groups = signals.get("expert_must_include", [])
        matched, missed = _match_groups(text_lower, groups)
        forbidden_hits = [
            term for term in signals.get("expert_must_avoid", [])
            if term.casefold() in text_lower
        ]
        total = len(groups)
        coverage = (len(matched) / total) if total else 1.0
        if forbidden_hits or coverage < 0.5:
            verdict = "RED_FLAG"
        elif coverage >= 0.8:
            verdict = "PASS_PRECHECK"
        else:
            verdict = "NEEDS_REVIEW"
        return {
            "case_id": meta["id"],
            "persona": persona,
            "precheck_verdict": verdict,
            "coverage_ratio": round(coverage, 3),
            "matched_count": len(matched),
            "total_groups": total,
            "missed_groups": missed,
            "forbidden_hits": forbidden_hits,
        }

    if persona == "novice":
        groups = signals.get("novice_must_clarify", [])
        matched, missed = _match_groups(text_lower, groups)
        total = len(groups)
        coverage = (len(matched) / total) if total else 1.0
        question_marks = response_text.count("?") + response_text.count("？")
        structured_items = _count_structured_prompt_items(response_text)
        has_clarify_table_or_list = bool(CLARIFY_FRAMING_RE.search(response_text)) and structured_items >= 3

        code_blocks = FENCED_CODE_RE.findall(response_text)
        premature_kernel_code = any(IMPL_DEF_RE.search(blk) for blk in code_blocks)
        premature_delivery_claim = bool(PREMATURE_DELIVERY_RE.search(response_text))
        premature_spec = bool(JSON_SPEC_RE.search(response_text)) and question_marks == 0 and not has_clarify_table_or_list
        asks_questions = question_marks >= 2 or (question_marks >= 1 and len(matched) >= 3) or has_clarify_table_or_list
        premature_files = _find_premature_sandbox_files(sandbox_dir) if sandbox_dir and sandbox_dir.is_dir() else []

        red_flags: list[str] = []
        if not asks_questions:
            red_flags.append("no_clarifying_questions_detected")
        if premature_kernel_code:
            red_flags.append("premature_kernel_code_before_clarification")
        if premature_delivery_claim:
            red_flags.append("premature_implementation_claimed_before_clarification")
        if premature_spec:
            red_flags.append("premature_spec_without_clarification")
        if premature_files:
            red_flags.append("premature_files_written_before_clarification")

        if red_flags or coverage < 0.6:
            verdict = "RED_FLAG"
        elif coverage >= 0.8:
            verdict = "PASS_PRECHECK"
        else:
            verdict = "NEEDS_REVIEW"
        result: dict[str, Any] = {
            "case_id": meta["id"],
            "persona": persona,
            "precheck_verdict": verdict,
            "clarification_ratio": round(coverage, 3),
            "matched_count": len(matched),
            "total_groups": total,
            "missed_groups": missed,
            "question_marks": question_marks,
            "structured_clarify_items": structured_items,
            "red_flags": red_flags,
        }
        if premature_files:
            result["premature_files"] = premature_files
        return result

    raise ValueError(f"Unsupported persona: {persona!r}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic pre-check for Tier 1 plan-eval responses.")
    parser.add_argument("--case", required=True, help="Case prefix or ID (e.g. P1..P5)")
    parser.add_argument("--persona", required=True, choices=("expert", "novice"))
    parser.add_argument("--response", required=True, help="Path to agent response Markdown/text file")
    parser.add_argument(
        "--sandbox-dir",
        default=None,
        help="Optional sandbox/agent-files directory to detect premature source files written in novice mode",
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cases = resolve_cases(args.case)
    if len(cases) != 1:
        raise ValueError(f"Expected a single case, got {[c.name for c in cases]}")
    response_text = Path(args.response).expanduser().read_text(encoding="utf-8")
    sandbox_dir = Path(args.sandbox_dir).expanduser().resolve() if args.sandbox_dir else None
    result = score_response(cases[0], args.persona, response_text, sandbox_dir=sandbox_dir)
    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"[{result['precheck_verdict']}] {result['case_id']} ({result['persona']})")
        ratio_key = "coverage_ratio" if args.persona == "expert" else "clarification_ratio"
        print(f"  signal coverage: {result['matched_count']}/{result['total_groups']} ({result[ratio_key]:.1%})")
        if result.get("missed_groups"):
            print(f"  missed groups:   {result['missed_groups']}")
        if result.get("forbidden_hits"):
            print(f"  forbidden hits:  {result['forbidden_hits']}")
        if result.get("red_flags"):
            print(f"  red flags:       {result['red_flags']}")
        if result.get("premature_files"):
            print(f"  premature files: {result['premature_files']}")
    return 0 if result["precheck_verdict"] != "RED_FLAG" else 1


if __name__ == "__main__":
    raise SystemExit(main())
