#!/usr/bin/env python3
"""Parse Ascend950 msprof op PipeTimeline traces with mark_stamp Region/MarkStamp events.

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

REGION_RE = re.compile(r"^Region(\d+)$")
MARK_STAMP_RE = re.compile(r"^MarkStamp(\d+)$")

PIPE_ALIASES = {
    "PIPE_M": "CUBE",
    "CUBE": "CUBE",
    "PIPE_V": "VECTOR",
    "VECTOR": "VECTOR",
    "PIPE_FIX": "FIXP",
    "FIXP": "FIXP",
    "PIPE_S": "SCALAR",
    "SCALAR": "SCALAR",
    "PIPE_MTE1": "MTE1",
    "MTE1": "MTE1",
    "PIPE_MTE2": "MTE2",
    "MTE2": "MTE2",
    "PIPE_MTE3": "MTE3",
    "MTE3": "MTE3",
}

MTE_PIPES = frozenset({"MTE1", "MTE2", "MTE3"})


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


def normalize_pipe(pipe: str | None) -> str | None:
    if not pipe:
        return None
    key = str(pipe).strip().upper()
    return PIPE_ALIASES.get(key, key)


def load_stamp_map(path: Path | None) -> dict[int, dict[str, Any]]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("stamp_map must be a JSON object")
    tags_obj = raw.get("tags") if "tags" in raw and isinstance(raw["tags"], dict) else raw
    mapping: dict[int, dict[str, Any]] = {}
    for key, val in tags_obj.items():
        if key in ("schema", "kernel", "notes"):
            continue
        tag_id = int(key)
        if isinstance(val, str):
            entry = {"name": val, "pipe": None, "kind": "region", "source": None, "notes": None}
        elif isinstance(val, dict):
            entry = {
                "name": str(val.get("name") or f"Region{tag_id}"),
                "pipe": normalize_pipe(val.get("pipe")),
                "kind": str(val.get("kind") or "region").lower(),
                "source": val.get("source"),
                "notes": val.get("notes"),
            }
        else:
            raise ValueError(f"invalid stamp_map entry for tag {key}")
        mapping[tag_id] = entry
    return mapping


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


def interval_union_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    cur_start, cur_end = ordered[0]
    total = 0.0
    for start, end in ordered[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            total += max(0.0, cur_end - cur_start)
            cur_start, cur_end = start, end
    total += max(0.0, cur_end - cur_start)
    return total


def analyze_trace(
    trace_path: Path,
    *,
    stamp_map: dict[int, dict[str, Any]] | None = None,
    core_filter: str | None = None,
) -> dict[str, Any]:
    stamp_map = stamp_map or {}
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

    sampled_cores: set[str] = set()
    pipes_seen: set[str] = set()
    core_bounds: dict[str, list[float]] = {}
    pipe_busy_intervals: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)

    # Region<tag> events keyed by (tag, tid) and per-core (pid, tag, tid)
    region_durs: dict[tuple[int, str], list[float]] = defaultdict(list)
    region_cores: dict[tuple[int, str], set[str]] = defaultdict(set)
    region_events_by_core: dict[tuple[str, int, str], list[tuple[float, float]]] = defaultdict(list)

    # MarkStamp<id> events: separate raw points (<1024), start (0x400..0x7ff), stop (0xc00..0xfff)
    point_events_by_core: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    start_counts: dict[tuple[str, int, str], int] = defaultdict(int)
    stop_counts: dict[tuple[str, int, str], int] = defaultdict(int)
    mte_stamp_hits: set[tuple[str, int]] = set()

    filtered_events = 0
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
        filtered_events += 1
        sampled_cores.add(pid)
        pipes_seen.add(tid)

        if pid not in core_bounds:
            core_bounds[pid] = [ts, end]
        else:
            if ts < core_bounds[pid][0]:
                core_bounds[pid][0] = ts
            if end > core_bounds[pid][1]:
                core_bounds[pid][1] = end

        if tid == name:
            pipe_busy_intervals[(pid, tid)].append((ts, end))

        m_reg = REGION_RE.match(name)
        if m_reg:
            tag = int(m_reg.group(1))
            region_durs[(tag, tid)].append(dur)
            region_cores[(tag, tid)].add(pid)
            region_events_by_core[(pid, tag, tid)].append((ts, dur))
            if tid in MTE_PIPES:
                mte_stamp_hits.add((tid, tag))
            continue

        m_ms = MARK_STAMP_RE.match(name)
        if m_ms:
            raw_id = int(m_ms.group(1))
            if 0xC00 <= raw_id <= 0xFFF:
                tag = raw_id & 0x3FF
                stop_counts[(pid, tag, tid)] += 1
                if tid in MTE_PIPES:
                    mte_stamp_hits.add((tid, tag))
            elif 0x400 <= raw_id <= 0x7FF:
                tag = raw_id & 0x3FF
                start_counts[(pid, tag, tid)] += 1
                if tid in MTE_PIPES:
                    mte_stamp_hits.add((tid, tag))
            elif 0 <= raw_id < 0x400:
                point_events_by_core[(pid, raw_id, tid)].append(ts)
                if tid in MTE_PIPES:
                    mte_stamp_hits.add((tid, raw_id))

    core_spans: dict[str, dict[str, float]] = {}
    for pid in sorted(core_bounds):
        start, end = core_bounds[pid]
        core_spans[pid] = {
            "first_ts_us": round(start, 6),
            "last_end_us": round(end, 6),
            "span_us": round(max(0.0, end - start), 6),
        }

    overall_span_us = 0.0
    if core_bounds:
        min_ts = min(b[0] for b in core_bounds.values())
        max_end = max(b[1] for b in core_bounds.values())
        overall_span_us = round(max(0.0, max_end - min_ts), 6)

    # Aggregate raw pipe busy durations across sampled cores
    pipe_busy_by_tid: dict[str, list[float]] = defaultdict(list)
    for (pid, tid), intervals in pipe_busy_intervals.items():
        pipe_busy_by_tid[tid].append(interval_union_duration(intervals))
    pipe_busy_summary = {}
    for tid in sorted(pipe_busy_by_tid):
        stats = summarize_values(pipe_busy_by_tid[tid])
        pipe_busy_summary[tid] = {
            "cores_seen": stats["count"],
            "mean_busy_us": stats["mean_us"],
            "min_busy_us": stats["min_us"],
            "max_busy_us": stats["max_us"],
        }

    # Build per-(tag, tid) detailed table
    region_by_pipe = []
    tags_present: set[int] = set()
    for (tag, tid) in sorted(region_durs.keys(), key=lambda k: (k[0], k[1])):
        tags_present.add(tag)
        meta = stamp_map.get(tag, {})
        stats = summarize_values(region_durs[(tag, tid)])
        cores = sorted(region_cores[(tag, tid)])
        total_core_span = sum(core_spans[c]["span_us"] for c in cores if c in core_spans)
        share_pct = round((stats["total_us"] / total_core_span) * 100.0, 3) if total_core_span > 0 else 0.0
        region_by_pipe.append({
            "tag": tag,
            "name": meta.get("name") or f"Region{tag}",
            "source": meta.get("source"),
            "pipe": tid,
            "cores_seen": len(cores),
            **stats,
            "share_of_core_span_pct": share_pct,
        })

    # Build primary per-tag summary (prefer non-SCALAR exec pipe; compute SCALAR->exec lag)
    regions_primary = []
    for tag in sorted(tags_present):
        meta = stamp_map.get(tag, {})
        tids_for_tag = sorted({tid for (t, tid) in region_durs if t == tag})
        exec_tids = [t for t in tids_for_tag if t != "SCALAR"]
        exec_pipe = exec_tids[0] if exec_tids else "SCALAR"
        exec_stats = summarize_values(region_durs[(tag, exec_pipe)])
        exec_cores = sorted(region_cores[(tag, exec_pipe)])
        total_core_span = sum(core_spans[c]["span_us"] for c in exec_cores if c in core_spans)
        share_pct = round((exec_stats["total_us"] / total_core_span) * 100.0, 3) if total_core_span > 0 else 0.0

        scalar_stats = summarize_values(region_durs.get((tag, "SCALAR"), []))
        lags: list[float] = []
        if exec_pipe != "SCALAR" and (tag, "SCALAR") in region_durs:
            for pid in exec_cores:
                sc_ev = sorted(region_events_by_core.get((pid, tag, "SCALAR"), []))
                ex_ev = sorted(region_events_by_core.get((pid, tag, exec_pipe), []))
                if not sc_ev or not ex_ev:
                    continue
                if len(sc_ev) == len(ex_ev) and all(ex_ev[i][0] >= sc_ev[i][0] - 0.01 for i in range(len(sc_ev))):
                    for idx in range(len(sc_ev)):
                        lags.append(max(0.0, ex_ev[idx][0] - sc_ev[idx][0]))
                else:
                    # Causal monotonic match when BIU FIFO drops packets on high-rate stamp streams
                    j = 0
                    for ex_ts, _ in ex_ev:
                        best_idx = None
                        while j < len(sc_ev) and sc_ev[j][0] <= ex_ts:
                            best_idx = j
                            j += 1
                        if best_idx is not None:
                            delta = ex_ts - sc_ev[best_idx][0]
                            if 0.0 <= delta <= 50.0:
                                lags.append(delta)
        lag_stats = summarize_values(lags) if lags else None

        regions_primary.append({
            "tag": tag,
            "name": meta.get("name") or f"Region{tag}",
            "source": meta.get("source"),
            "expected_pipe": meta.get("pipe"),
            "exec_pipe": exec_pipe,
            "all_pipes": tids_for_tag,
            "cores_seen": len(exec_cores),
            **exec_stats,
            "share_of_core_span_pct": share_pct,
            "scalar_count": scalar_stats["count"],
            "scalar_mean_us": scalar_stats["mean_us"],
            "issue_to_exec_lag_mean_us": lag_stats["mean_us"] if lag_stats else None,
            "issue_to_exec_lag_p95_us": lag_stats["p95_us"] if lag_stats else None,
        })

    # Build point marker summary (raw tags < 1024)
    point_tags_by_key: dict[tuple[int, str], list[str]] = defaultdict(list)
    point_counts: dict[tuple[int, str], int] = defaultdict(int)
    point_strides: dict[tuple[int, str], list[float]] = defaultdict(list)
    for (pid, tag, tid), ts_list in sorted(point_events_by_core.items()):
        ordered_ts = sorted(ts_list)
        point_tags_by_key[(tag, tid)].append(pid)
        point_counts[(tag, tid)] += len(ordered_ts)
        for i in range(1, len(ordered_ts)):
            point_strides[(tag, tid)].append(ordered_ts[i] - ordered_ts[i - 1])

    point_markers = []
    point_tags_present: set[int] = set()
    for (tag, tid) in sorted(point_counts.keys()):
        point_tags_present.add(tag)
        meta = stamp_map.get(tag, {})
        stride_stats = summarize_values(point_strides[(tag, tid)]) if point_strides[(tag, tid)] else None
        point_markers.append({
            "tag": tag,
            "name": meta.get("name") or f"MarkStamp{tag}",
            "source": meta.get("source"),
            "pipe": tid,
            "cores_seen": len(set(point_tags_by_key[(tag, tid)])),
            "count": point_counts[(tag, tid)],
            "stride_count": stride_stats["count"] if stride_stats else 0,
            "mean_stride_us": stride_stats["mean_us"] if stride_stats else None,
            "p50_stride_us": stride_stats["p50_us"] if stride_stats else None,
            "min_stride_us": stride_stats["min_us"] if stride_stats else None,
            "max_stride_us": stride_stats["max_us"] if stride_stats else None,
        })

    # Audit & integrity warnings
    warnings: list[str] = []
    if not regions_primary and not point_markers:
        warnings.append(
            "No Region<tag> or MarkStamp<tag> events found. Verify ENABLE_MARK_STAMP was enabled "
            "and msprof op ran with --aic-metrics=Default,PipeTimeline."
        )

    for tid, tag in sorted(mte_stamp_hits):
        warnings.append(
            f"MTE pipe barrier warning: tag {tag} observed on {tid}. bisheng::cce::mark_stamp<PIPE_{tid}> "
            f"inserts an implicit pipe_barrier({tid}) before __dfx_region, which may distort pipeline overlap."
        )

    all_pair_keys = set(start_counts.keys()) | set(stop_counts.keys())
    unbalanced: dict[tuple[int, str], list[str]] = defaultdict(list)
    for pid, tag, tid in sorted(all_pair_keys):
        sc = start_counts.get((pid, tag, tid), 0)
        ec = stop_counts.get((pid, tag, tid), 0)
        rc = len(region_events_by_core.get((pid, tag, tid), []))
        if sc != ec or sc != rc:
            unbalanced[(tag, tid)].append(f"{pid}(start={sc},stop={ec},region={rc})")
    for (tag, tid), details in sorted(unbalanced.items()):
        sample = ", ".join(details[:3])
        extra = f" (+{len(details) - 3} more)" if len(details) > 3 else ""
        warnings.append(
            f"Unbalanced start/stop/Region counts for tag {tag} on {tid}: {sample}{extra}"
        )

    if stamp_map:
        for tag, meta in sorted(stamp_map.items()):
            kind = meta.get("kind", "region")
            if kind == "point":
                if tag not in point_tags_present:
                    warnings.append(
                        f"Declared point tag {tag} ({meta['name']}) in stamp_map was not observed in trace."
                    )
            else:
                if tag not in tags_present:
                    warnings.append(
                        f"Declared region tag {tag} ({meta['name']}) in stamp_map was not observed in trace "
                        f"(dead branch or missed injection)."
                    )
                else:
                    expected_pipe = meta.get("pipe")
                    if expected_pipe:
                        observed_pipes = {tid for (t, tid) in region_durs if t == tag}
                        if expected_pipe not in observed_pipes:
                            warnings.append(
                                f"Tag {tag} ({meta['name']}) expected on {expected_pipe}, "
                                f"but observed on {sorted(observed_pipes)}."
                            )
        unmapped_regions = sorted(tags_present - set(stamp_map.keys()))
        if unmapped_regions:
            warnings.append(f"Trace contains unmapped Region tags not in stamp_map: {unmapped_regions}")

    return {
        "schema": "operator-harness/mark-stamp-summary@1",
        "trace_path": str(trace_path),
        "trace_sha256": sha256_file(trace_path),
        "trace_meta": trace_meta,
        "time_unit": "us",
        "core_filter": core_filter,
        "sampled_cores": sorted(sampled_cores),
        "pipes_seen": sorted(pipes_seen),
        "filtered_x_events": filtered_events,
        "overall_span_us": overall_span_us,
        "core_spans": core_spans,
        "pipe_busy_summary": pipe_busy_summary,
        "regions": regions_primary,
        "regions_by_pipe": region_by_pipe,
        "point_markers": point_markers,
        "warnings": warnings,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Ascend950 `PipeTimeline + mark_stamp` 离线归因摘要")
    lines.append("")
    lines.append(f"- **Trace**: `{report['trace_path']}` (`sha256: {report['trace_sha256'][:16]}...`)")
    lines.append(
        f"- **采样核数**: {len(report['sampled_cores'])} ({', '.join(report['sampled_cores'][:6])}"
        + (f", ... +{len(report['sampled_cores']) - 6}" if len(report["sampled_cores"]) > 6 else "")
        + ")"
    )
    lines.append(f"- **整核时间跨度（span）**: `{report['overall_span_us']:.3f} us` | **X 事件数**: `{report['filtered_x_events']}`")
    lines.append("")

    if report["warnings"]:
        lines.append("## 完整性与插桩告警")
        lines.append("")
        for w in report["warnings"]:
            lines.append(f"- **WARNING**: {w}")
        lines.append("")

    lines.append("## 1. 标注区间汇总（`Region<tag>`，按执行 Pipe 归因）")
    lines.append("")
    if report["regions"]:
        lines.append(
            "| Tag | 阶段名称 | 执行 Pipe | 源码位置 | 次数 | 均值 (us) | P50 (us) | P95 (us) | 最大 (us) | 占核跨度 | 发射→执行排队 (us) |"
        )
        lines.append("| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in report["regions"]:
            src = r["source"] or "-"
            lag = f"{r['issue_to_exec_lag_mean_us']:.4f}" if r["issue_to_exec_lag_mean_us"] is not None else "-"
            lines.append(
                f"| {r['tag']} | `{r['name']}` | `{r['exec_pipe']}` | `{src}` | {r['count']} | "
                f"{r['mean_us']:.4f} | {r['p50_us']:.4f} | {r['p95_us']:.4f} | {r['max_us']:.4f} | "
                f"{r['share_of_core_span_pct']:.2f}% | {lag} |"
            )
    else:
        lines.append("_未检测到 `Region<tag>` 事件。_")
    lines.append("")

    if report["point_markers"]:
        lines.append("## 2. 单点打标步距（`MarkStamp<tag>`，稳态 II / 迭代间隔）")
        lines.append("")
        lines.append("| Tag | 名称 | Pipe | 源码位置 | 核数 | 总次数 | 均值步距 (us) | P50 步距 (us) | 最小/最大步距 (us) |")
        lines.append("| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | --- |")
        for p in report["point_markers"]:
            src = p["source"] or "-"
            mean_s = f"{p['mean_stride_us']:.4f}" if p["mean_stride_us"] is not None else "-"
            p50_s = f"{p['p50_stride_us']:.4f}" if p["p50_stride_us"] is not None else "-"
            mm_s = (
                f"{p['min_stride_us']:.4f} / {p['max_stride_us']:.4f}"
                if p["min_stride_us"] is not None
                else "-"
            )
            lines.append(
                f"| {p['tag']} | `{p['name']}` | `{p['pipe']}` | `{src}` | {p['cores_seen']} | "
                f"{p['count']} | {mean_s} | {p50_s} | {mm_s} |"
            )
        lines.append("")

    if report["pipe_busy_summary"]:
        lines.append("## 3. 原生 Pipe 活跃跨度（区间并集）")
        lines.append("")
        lines.append("| Pipe | 采样核数 | 核均活跃 (us) | 最小 (us) | 最大 (us) |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for tid, st in report["pipe_busy_summary"].items():
            lines.append(
                f"| `{tid}` | {st['cores_seen']} | {st['mean_busy_us']:.3f} | "
                f"{st['min_busy_us']:.3f} | {st['max_busy_us']:.3f} |"
            )
        lines.append("")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, help="Path to PipeTimeline trace.json or OPPROF directory")
    parser.add_argument("--stamp-map", default=None, help="Optional path to stamp_map.json")
    parser.add_argument("--core", default=None, help="Optional pid filter (e.g. core0.cubecore)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout")
    parser.add_argument("--output-json", default=None, help="Optional path to write JSON summary")
    parser.add_argument("--output-md", default=None, help="Optional path to write Markdown summary")
    args = parser.parse_args(argv)

    trace_path = resolve_trace_path(args.trace)
    stamp_map = load_stamp_map(Path(args.stamp_map).resolve()) if args.stamp_map else {}
    report = analyze_trace(trace_path, stamp_map=stamp_map, core_filter=args.core)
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
