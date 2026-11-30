#!/usr/bin/env python3
"""Parse Ascend950 msprof op InstrTimeline traces with -g debug_line source attribution.

Pure Python 3 stdlib; runs completely offline without NPU/CANN dependencies.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any

FRAME_RE = re.compile(r"^(.*):(\d+)$")
INCOMPLETE_LOG_RE = re.compile(r"InstrTimeline of pipes\[[^\]]*\] is incomplete[^\n]*", re.IGNORECASE)

SYNC_WAIT_PREFIXES = ("WAIT_", "PIPE_BARRIER", "BARRIER", "SYNC_ALL")
SYNC_SET_PREFIXES = ("SET_FLAG", "SET_INTRA_BLOCK", "SET_CROSS_CORE")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_trace_path(path_arg: str | Path) -> Path:
    path = Path(path_arg).resolve()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"trace path does not exist: {path}")
    for candidate_name in ("trace.json", "trace.json.gz"):
        direct = path / candidate_name
        if direct.is_file():
            return direct
    matches = sorted(path.glob("OPPROF_*/trace.json")) + sorted(path.glob("OPPROF_*/trace.json.gz"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"multiple OPPROF_*/trace.json(.gz) files found under {path}; specify an explicit trace file"
        )
    raise FileNotFoundError(f"no trace.json or trace.json.gz found under {path}")


def load_trace_json(path: Path) -> Any:
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def summarize_values(vals: list[float]) -> dict[str, float | int]:
    if not vals:
        return {"count": 0, "total_us": 0.0, "mean_us": 0.0, "min_us": 0.0, "p50_us": 0.0, "p95_us": 0.0, "max_us": 0.0}
    ordered = sorted(vals)
    total = sum(ordered)
    return {
        "count": len(ordered),
        "total_us": round(total, 6),
        "mean_us": round(total / len(ordered), 6),
        "min_us": round(ordered[0], 6),
        "p50_us": round(statistics.median(ordered), 6),
        "p95_us": round(percentile(ordered, 95.0), 6),
        "max_us": round(ordered[-1], 6),
    }


def is_wait_opcode(name: str) -> bool:
    upper = name.upper()
    return upper.startswith(SYNC_WAIT_PREFIXES) or "BARRIER" in upper


def is_set_opcode(name: str) -> bool:
    return name.upper().startswith(SYNC_SET_PREFIXES)


def extract_user_frame(code_str: str | None, preferred_name: str | None = None) -> tuple[str, int | None, list[str]]:
    if not code_str:
        return ("<no-debug-info>", None, [])
    frames = [line.strip() for line in str(code_str).splitlines() if line.strip()]
    if not frames:
        return ("<no-debug-info>", None, [])

    parsed: list[tuple[str, str, int | None]] = []
    for frame in frames:
        m = FRAME_RE.match(frame)
        if m:
            fpath, lineno = m.group(1), int(m.group(2))
            base = Path(fpath).name
            parsed.append((frame, base, lineno))
        else:
            parsed.append((frame, frame, None))

    # Prefer outermost matching user kernel source (.asc > preferred_name > .cpp/.cce > non-.h > last)
    chosen = None
    if preferred_name:
        for item in reversed(parsed):
            if item[1] == preferred_name:
                chosen = item
                break
    if chosen is None:
        for ext in (".asc", ".cce", ".cpp", ".cu"):
            for item in reversed(parsed):
                if item[1].lower().endswith(ext):
                    chosen = item
                    break
            if chosen is not None:
                break
    if chosen is None:
        for item in reversed(parsed):
            if not item[1].lower().endswith((".h", ".hpp")):
                chosen = item
                break
    if chosen is None:
        chosen = parsed[-1]

    _, base, lineno = chosen
    loc = f"{base}:{lineno}" if lineno is not None else base
    return (loc, lineno, frames)


def load_asc_lines(asc_path: Path | None) -> list[str]:
    if asc_path is None:
        return []
    return asc_path.read_text(encoding="utf-8", errors="replace").splitlines()


def lookup_asc_snippet(asc_lines: list[str], lineno: int | None) -> str | None:
    if not asc_lines or lineno is None:
        return None
    if 1 <= lineno <= len(asc_lines):
        return asc_lines[lineno - 1].strip()
    return None


def parse_log_warnings(log_path: Path | None) -> list[str]:
    if log_path is None:
        return []
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return sorted({m.group(0).strip() for m in INCOMPLETE_LOG_RE.finditer(text)})


def analyze_instr_trace(
    trace_path: Path,
    *,
    asc_path: Path | None = None,
    log_path: Path | None = None,
    core_filter: str | None = None,
    top_n: int = 20,
) -> dict[str, Any]:
    raw = load_trace_json(trace_path)
    if isinstance(raw, dict):
        events = raw.get("traceEvents", [])
        trace_meta = {
            "displayTimeUnit": raw.get("displayTimeUnit"),
            "profilingType": raw.get("profilingType"),
            "schemaVersion": raw.get("schemaVersion"),
        }
    elif isinstance(raw, list):
        events = raw
        trace_meta = {}
    else:
        raise ValueError("trace.json must be a JSON object with traceEvents or a JSON array")

    asc_lines = load_asc_lines(asc_path)
    preferred_name = asc_path.name if asc_path else None

    sampled_cores: set[str] = set()
    pipes_seen: set[str] = set()
    core_max_end: dict[str, float] = defaultdict(float)

    # Per (pid, tid) stats
    pt_counts: dict[tuple[str, str], int] = defaultdict(int)
    pt_wait_us: dict[tuple[str, str], float] = defaultdict(float)
    pt_exec_us: dict[tuple[str, str], float] = defaultdict(float)
    pt_set_us: dict[tuple[str, str], float] = defaultdict(float)
    pt_bounds: dict[tuple[str, str], list[float]] = {}

    # Grouped hotspots: key = (tid, name, loc, lineno)
    wait_durs: dict[tuple[str, str, str, int | None], list[float]] = defaultdict(list)
    wait_cores: dict[tuple[str, str, str, int | None], set[str]] = defaultdict(set)
    wait_sample: dict[tuple[str, str, str, int | None], dict[str, Any]] = {}

    exec_durs: dict[tuple[str, str, str, int | None], list[float]] = defaultdict(list)
    exec_cores: dict[tuple[str, str, str, int | None], set[str]] = defaultdict(set)
    exec_sample: dict[tuple[str, str, str, int | None], dict[str, Any]] = {}

    total_events = 0
    events_with_code = 0
    total_wait_us = 0.0

    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        pid = str(ev.get("pid", ""))
        tid = str(ev.get("tid", ""))
        name = str(ev.get("name", ""))
        if core_filter and pid != core_filter:
            continue
        try:
            ts = float(ev["ts"])
            dur = float(ev["dur"])
        except (KeyError, TypeError, ValueError):
            continue
        end = ts + dur
        total_events += 1
        sampled_cores.add(pid)
        pipes_seen.add(tid)
        if end > core_max_end[pid]:
            core_max_end[pid] = end

        pt_key = (pid, tid)
        pt_counts[pt_key] += 1
        if pt_key not in pt_bounds:
            pt_bounds[pt_key] = [ts, end]
        else:
            if ts < pt_bounds[pt_key][0]:
                pt_bounds[pt_key][0] = ts
            if end > pt_bounds[pt_key][1]:
                pt_bounds[pt_key][1] = end

        args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
        code_str = args.get("code")
        pc_addr = args.get("pc_addr")
        if code_str:
            events_with_code += 1
        loc, lineno, stack = extract_user_frame(code_str, preferred_name=preferred_name)
        hkey = (tid, name, loc, lineno)

        if is_wait_opcode(name):
            pt_wait_us[pt_key] += dur
            total_wait_us += dur
            wait_durs[hkey].append(dur)
            wait_cores[hkey].add(pid)
            if hkey not in wait_sample:
                wait_sample[hkey] = {"pc_addr": pc_addr, "stack_depth": len(stack)}
        elif is_set_opcode(name):
            pt_set_us[pt_key] += dur
        else:
            pt_exec_us[pt_key] += dur
            exec_durs[hkey].append(dur)
            exec_cores[hkey].add(pid)
            if hkey not in exec_sample:
                exec_sample[hkey] = {"pc_addr": pc_addr, "stack_depth": len(stack)}

    # Per (core, pipe) completeness and wait ratio
    pipe_health = []
    truncated_pipes: list[str] = []
    for (pid, tid) in sorted(pt_counts.keys()):
        cnt = pt_counts[(pid, tid)]
        w_us = pt_wait_us[(pid, tid)]
        e_us = pt_exec_us[(pid, tid)]
        s_us = pt_set_us[(pid, tid)]
        start, end = pt_bounds[(pid, tid)]
        c_end = core_max_end[pid]
        cov = (end / c_end) if c_end > 0 else 1.0
        # 1024-instruction hardware buffer cap heuristic (counts can slightly exceed 1024 when merged/expanded)
        trunc_suspect = cnt >= 1000 or (cnt >= 500 and cov < 0.85)
        if trunc_suspect:
            truncated_pipes.append(f"{pid}:{tid}(n={cnt},cov={cov:.2f})")
        denom = w_us + e_us + s_us
        pipe_health.append({
            "core": pid,
            "pipe": tid,
            "instr_count": cnt,
            "exec_us": round(e_us, 4),
            "wait_us": round(w_us, 4),
            "set_us": round(s_us, 4),
            "wait_share_pct": round((w_us / denom) * 100.0, 2) if denom > 0 else 0.0,
            "first_ts_us": round(start, 4),
            "last_end_us": round(end, 4),
            "span_us": round(max(0.0, end - start), 4),
            "core_coverage_ratio": round(cov, 4),
            "truncated_suspect": trunc_suspect,
        })

    def build_ranked(
        durs_map: dict[tuple[str, str, str, int | None], list[float]],
        cores_map: dict[tuple[str, str, str, int | None], set[str]],
        sample_map: dict[tuple[str, str, str, int | None], dict[str, Any]],
        share_denom: float | None = None,
    ) -> list[dict[str, Any]]:
        rows = []
        for hkey, vals in durs_map.items():
            tid, name, loc, lineno = hkey
            st = summarize_values(vals)
            row: dict[str, Any] = {
                "pipe": tid,
                "opcode": name,
                "source_loc": loc,
                "line": lineno,
                "asc_code": lookup_asc_snippet(asc_lines, lineno),
                "cores_seen": len(cores_map[hkey]),
                **st,
                "sample_pc": sample_map[hkey].get("pc_addr"),
            }
            if share_denom is not None:
                row["share_of_total_wait_pct"] = round((st["total_us"] / share_denom) * 100.0, 2) if share_denom > 0 else 0.0
            rows.append(row)
        rows.sort(key=lambda r: (-r["total_us"], -r["count"], r["pipe"], r["opcode"]))
        return rows[: max(1, top_n)]

    top_waits = build_ranked(wait_durs, wait_cores, wait_sample, share_denom=total_wait_us)
    top_execs = build_ranked(exec_durs, exec_cores, exec_sample, share_denom=None)

    warnings: list[str] = []
    if total_events == 0:
        warnings.append("No X events found in InstrTimeline trace.")
    elif events_with_code == 0:
        warnings.append(
            "No source locations (args.code) found in trace. Recompile diagnostic build with -g "
            "and preserve kernel.get_kernel_source() as .asc."
        )
    elif events_with_code < total_events:
        pct = (events_with_code / total_events) * 100.0
        warnings.append(f"Partial debug_line coverage: {events_with_code}/{total_events} ({pct:.1f}%) events have args.code.")

    log_warnings = parse_log_warnings(log_path)
    for lw in log_warnings:
        warnings.append(f"msprof log: {lw}")
    if truncated_pipes:
        preview = ", ".join(truncated_pipes[:6])
        more = f" (+{len(truncated_pipes) - 6} more)" if len(truncated_pipes) > 6 else ""
        warnings.append(
            f"1024-instruction pipe buffer truncation suspected on {len(truncated_pipes)} (core, pipe) tracks: "
            f"{preview}{more}. Restrict conclusions to the captured window or use a shorter shape / MetricsProfStart-Stop."
        )

    return {
        "schema": "operator-harness/instr-timeline-summary@1",
        "trace_path": str(trace_path),
        "trace_sha256": sha256_file(trace_path),
        "asc_path": str(asc_path) if asc_path else None,
        "trace_meta": trace_meta,
        "time_unit": "us",
        "core_filter": core_filter,
        "sampled_cores": sorted(sampled_cores),
        "pipes_seen": sorted(pipes_seen),
        "total_instructions": total_events,
        "instructions_with_source": events_with_code,
        "total_wait_us": round(total_wait_us, 4),
        "pipe_health": pipe_health,
        "top_waits": top_waits,
        "top_execs": top_execs,
        "warnings": warnings,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Ascend950 `InstrTimeline (-g)` 逐指令源码归因摘要")
    lines.append("")
    lines.append(f"- **Trace**: `{report['trace_path']}` (`sha256: {report['trace_sha256'][:16]}...`)")
    if report["asc_path"]:
        lines.append(f"- **关联 `.asc` 源码**: `{report['asc_path']}`")
    lines.append(
        f"- **采样核数**: {len(report['sampled_cores'])} | **总指令事件**: `{report['total_instructions']}` | "
        f"**含源码行号**: `{report['instructions_with_source']}` | **累计 WAIT**: `{report['total_wait_us']:.3f} us`"
    )
    lines.append(
        "- **口径说明**：`InstrTimeline` 单条事件的 `dur` 包含发射排队到完成的跨度（同一 pipe 流水队列中相邻指令可重叠），"
        "因此 `累计 (us)` 是指令级累计延迟，用于排序定位热点，不直接等于物理核墙钟时间。"
    )
    lines.append("")

    if report["warnings"]:
        lines.append("## 完整性与截断告警")
        lines.append("")
        for w in report["warnings"]:
            lines.append(f"- **WARNING**: {w}")
        lines.append("")

    lines.append("## 1. Top WAIT / 同步阻塞源码热点")
    lines.append("")
    if report["top_waits"]:
        lines.append("| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 占总 WAIT | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for r in report["top_waits"]:
            safe_code = r["asc_code"][:72].replace("|", "\\|") if r["asc_code"] else ""
            code_txt = f"`{safe_code}`" if safe_code else "-"
            lines.append(
                f"| `{r['pipe']}` | `{r['opcode']}` | `{r['source_loc']}` | {r['count']} | "
                f"{r['total_us']:.3f} | {r['share_of_total_wait_pct']:.1f}% | {r['mean_us']:.4f} | "
                f"{r['p95_us']:.4f} | {r['max_us']:.4f} | {code_txt} |"
            )
    else:
        lines.append("_未检测到 WAIT/BARRIER 类指令。_")
    lines.append("")

    lines.append("## 2. Top 计算 / 搬运指令源码热点")
    lines.append("")
    if report["top_execs"]:
        lines.append("| Pipe | 指令 | 源码位置 | 次数 | 累计 (us) | 均值 (us) | P95 (us) | 最大 (us) | `.asc` 代码行 |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for r in report["top_execs"]:
            safe_code = r["asc_code"][:72].replace("|", "\\|") if r["asc_code"] else ""
            code_txt = f"`{safe_code}`" if safe_code else "-"
            lines.append(
                f"| `{r['pipe']}` | `{r['opcode']}` | `{r['source_loc']}` | {r['count']} | "
                f"{r['total_us']:.3f} | {r['mean_us']:.4f} | {r['p95_us']:.4f} | {r['max_us']:.4f} | {code_txt} |"
            )
    else:
        lines.append("_未检测到计算/搬运指令。_")
    lines.append("")

    lines.append("## 3. 逐核逐 Pipe 覆盖与 WAIT 占比")
    lines.append("")
    lines.append("| Core | Pipe | 指令数 | 执行 (us) | WAIT (us) | WAIT 占比 | 末指令覆盖比 | 截断疑似 |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in report["pipe_health"]:
        flag = "YES" if row["truncated_suspect"] else "no"
        lines.append(
            f"| `{row['core']}` | `{row['pipe']}` | {row['instr_count']} | "
            f"{row['exec_us']:.3f} | {row['wait_us']:.3f} | {row['wait_share_pct']:.1f}% | "
            f"{row['core_coverage_ratio']:.2f} | {flag} |"
        )
    lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, help="Path to InstrTimeline trace.json or OPPROF directory")
    parser.add_argument("--asc", default=None, help="Optional saved .asc/.cpp kernel source for line lookup")
    parser.add_argument("--log", default=None, help="Optional msprof op stdout/stderr log for truncation checks")
    parser.add_argument("--core", default=None, help="Optional pid filter (e.g. core0.cubecore)")
    parser.add_argument("--top", type=int, default=20, help="Number of top hotspots to report (default: 20)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    parser.add_argument("--output-json", default=None, help="Optional path to write JSON summary")
    parser.add_argument("--output-md", default=None, help="Optional path to write Markdown summary")
    args = parser.parse_args(argv)

    trace_path = resolve_trace_path(args.trace)
    asc_path = Path(args.asc).resolve() if args.asc else None
    log_path = Path(args.log).resolve() if args.log else None
    report = analyze_instr_trace(
        trace_path,
        asc_path=asc_path,
        log_path=log_path,
        core_filter=args.core,
        top_n=args.top,
    )
    md = render_markdown(report)

    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif not args.output_json and not args.output_md:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
