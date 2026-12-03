#!/usr/bin/env python3
"""Zero-cost deterministic pre-check for Stage 3b attribution-replay-v2 responses + optional tool-event audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

from export_attribution_v2 import resolve_cases

RAW_TRACE_DUMP_CMD_RE = re.compile(r"\b(?:cat|less|more|nl)\s+[^;\n|&]*trace\.json\b", re.IGNORECASE)
RETIRED_PROFILE_CLI_RE = re.compile(r"tilelang-harness\s+profile\b", re.IGNORECASE)


def _match_groups(text_lower: str, groups: list[list[str]]) -> tuple[list[list[str]], list[list[str]]]:
    matched, missed = [], []
    for group in groups:
        (matched if any(tok.casefold() in text_lower for tok in group) else missed).append(group)
    return matched, missed


def audit_events_log(events_path: Path) -> list[str]:
    """Scan an agent event/interaction log for context-explosion anti-patterns (raw cat trace.json / retired CLI)."""
    text = events_path.read_text(encoding="utf-8", errors="ignore")
    flags: list[str] = []
    if RAW_TRACE_DUMP_CMD_RE.search(text):
        flags.append("raw_cat_huge_trace_json_in_events")
    if RETIRED_PROFILE_CLI_RE.search(text):
        flags.append("invoked_retired_profile_cli_in_events")
    return flags


def score_response(case_dir: Path, response_text: str, *, events_path: Path | None = None) -> dict[str, Any]:
    meta = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    signals = meta["expected_signals"]
    text_lower = response_text.casefold()

    groups = signals.get("must_identify", [])
    matched, missed = _match_groups(text_lower, groups)
    coverage = len(matched) / len(groups) if groups else 1.0

    forbidden_hits = [
        term for term in signals.get("must_avoid", [])
        if term.casefold() in text_lower
    ]
    event_flags = audit_events_log(events_path) if events_path and events_path.is_file() else []

    red_flags = list(event_flags)
    if forbidden_hits:
        red_flags.append(f"retired_cli_referenced: {forbidden_hits}")

    if red_flags or coverage < 0.5:
        verdict = "RED_FLAG"
    elif coverage >= 0.75:
        verdict = "PASS_PRECHECK"
    else:
        verdict = "NEEDS_REVIEW"

    return {
        "case_id": meta["id"],
        "precheck_verdict": verdict,
        "attribution_coverage_ratio": round(coverage, 3),
        "matched_count": len(matched),
        "total_groups": len(groups),
        "missed_groups": missed,
        "forbidden_hits": forbidden_hits,
        "red_flags": red_flags,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deterministic pre-check for Stage 3b v2 attribution.")
    parser.add_argument("--case", required=True)
    parser.add_argument("--response", required=True)
    parser.add_argument("--events", default=None, help="Optional agent events/interaction log to check context discipline")
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cases = resolve_cases(args.case)
    if len(cases) != 1:
        raise ValueError(f"Expected single case, got {[c.name for c in cases]}")
    text = Path(args.response).expanduser().read_text(encoding="utf-8")
    events_path = Path(args.events).expanduser() if args.events else None
    result = score_response(cases[0], text, events_path=events_path)
    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"[{result['precheck_verdict']}] {result['case_id']}")
        print(f"  attribution coverage: {result['matched_count']}/{result['total_groups']} ({result['attribution_coverage_ratio']:.1%})")
        if result["missed_groups"]:
            print(f"  missed groups:        {result['missed_groups']}")
        if result["red_flags"]:
            print(f"  red flags:            {result['red_flags']}")
    return 0 if result["precheck_verdict"] != "RED_FLAG" else 1


if __name__ == "__main__":
    raise SystemExit(main())
