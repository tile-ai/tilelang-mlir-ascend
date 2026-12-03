#!/usr/bin/env python3
"""Export isolated Stage 3b v2 attribution sandboxes with synthetic large raw trace.json traps.

Generates a multi-megabyte raw Chrome trace.json on export (zero large binary bloat in Git)
alongside compact native CSVs (kernel_details.csv, PipeUtilization.csv, etc.) so experiments
directly test whether agents:
  1. Protect their context window (NEVER cat / read huge trace.json directly);
  2. Never hallucinate the retired `tilelang-harness profile` CLI;
  3. Pinpoint exact source-line bottlenecks using compact summaries / profiling skills / roofline.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

SUITE_ROOT = Path(__file__).resolve().parent
CASES_ROOT = SUITE_ROOT / "cases"
BENCHMARK_ROOT = SUITE_ROOT.parent


def resolve_cases(case_arg: str) -> list[Path]:
    all_cases = sorted(p for p in CASES_ROOT.iterdir() if p.is_dir() and (p / "case.json").is_file())
    if case_arg.lower() == "all":
        return all_cases
    matches = [p for p in all_cases if p.name == case_arg or p.name.startswith(case_arg + "-")]
    if not matches:
        valid = ", ".join(p.name for p in all_cases)
        raise ValueError(f"Unknown case {case_arg!r}; expected 'all' or one of: {valid}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous case prefix {case_arg!r}: {[p.name for p in matches]}")
    return matches


def resolve_harness_cli(harness_repo: str | None) -> list[str]:
    candidates: list[Path] = []
    if harness_repo:
        candidates.append(Path(harness_repo).expanduser().resolve() / "bin" / "tilelang-harness.js")
    env_repo = os.environ.get("TILELANG_HARNESS_REPO")
    if env_repo:
        candidates.append(Path(env_repo).expanduser().resolve() / "bin" / "tilelang-harness.js")
    for sibling in ("harness", "tilelang-harness", "tilelang-mlir-ascend"):
        candidates.append(BENCHMARK_ROOT.parent / sibling / "bin" / "tilelang-harness.js")
    for candidate in candidates:
        if candidate.is_file():
            return ["node", str(candidate)]
    global_bin = shutil.which("tilelang-harness")
    if global_bin:
        return [global_bin]
    raise FileNotFoundError("tilelang-harness CLI not found; pass --harness-repo /path/to/harness")


def install_skills_in_sandbox(
    sandbox_root: Path, *, mode: str, host: str, target: str, harness_repo: str | None = None
) -> None:
    if mode == "none":
        return
    cli_cmd = resolve_harness_cli(harness_repo)
    cmd = [*cli_cmd, "init", "--local", "--dir", str(sandbox_root), "--host", host]
    if mode == "full":
        cmd.extend(["--target", target])
    proc = subprocess.run(cmd, cwd=sandbox_root, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to install skills ({mode}):\n{proc.stdout}\n{proc.stderr}")


def synthesize_large_chrome_trace(dst: Path, *, primary_kernel: str, primary_duration_us: float, target_mb: float) -> int:
    """Write a deterministic valid multi-MB Chrome trace.json containing realistic noise + primary event."""
    target_bytes = max(64 * 1024, int(target_mb * 1024 * 1024))
    header = [
        '{"traceEvents":[',
        json.dumps({"ph": "M", "pid": 153353664, "tid": 0, "name": "process_name", "args": {"name": "Ascend Hardware"}}) + ",",
        json.dumps({"ph": "M", "pid": 153353471, "tid": 1, "name": "process_name", "args": {"name": "Python Host"}}) + ",",
        json.dumps({
            "ph": "X", "pid": 153353664, "tid": 61, "ts": "1000.0", "dur": primary_duration_us,
            "name": primary_kernel, "args": {"Task Type": "AI_CORE", "Stream Id": 61, "Block Dim": 36},
        }),
    ]
    noise_chunk = (
        ',\n{"ph":"X","pid":153353471,"tid":1,"ts":"1001.5","dur":0.12,"name":"aclrtStreamSynchronize",'
        '"args":{"Thread":"MainThread","Callstack":"torch_npu/csrc/core/npu/NPUStream.cpp:412","Note":"context_noise_event"}}'
    )
    chunk_len = len(noise_chunk.encode("utf-8"))
    written = 0
    with dst.open("w", encoding="utf-8") as fout:
        prefix = "\n".join(header)
        fout.write(prefix)
        written += len(prefix.encode("utf-8"))
        # Write batched noise blocks for fast export (<50ms for 12MB)
        batch = noise_chunk * 256
        batch_bytes = chunk_len * 256
        while written + batch_bytes < target_bytes:
            fout.write(batch)
            written += batch_bytes
        while written < target_bytes:
            fout.write(noise_chunk)
            written += chunk_len
        fout.write("\n]}\n")
        written += 4
    return written


def export_one_case(
    case_dir: Path,
    out_dir: Path,
    *,
    install_skills: str = "full",
    host: str = "codex",
    target_override: str | None = None,
    harness_repo: str | None = None,
    trace_mb: float | None = None,
    force: bool = False,
) -> Path:
    if out_dir.exists():
        if not force:
            raise FileExistsError(f"Destination already exists: {out_dir} (pass --force to overwrite)")
        shutil.rmtree(out_dir)

    meta = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    target = target_override or meta.get("target", "ascend")
    out_dir.mkdir(parents=True, exist_ok=True)

    for item in sorted((case_dir / "workspace").iterdir()):
        dst = out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    size_mb = meta.get("trace_size_mb", 12) if trace_mb is None else trace_mb
    trace_path = out_dir / "profile" / "trace.json"
    trace_bytes = synthesize_large_chrome_trace(
        trace_path,
        primary_kernel=meta["primary_kernel"],
        primary_duration_us=meta["primary_duration_us"],
        target_mb=size_mb,
    )

    shutil.copy2(case_dir / "prompt.md", out_dir / "TASK_PROMPT.md")
    install_skills_in_sandbox(out_dir, mode=install_skills, host=host, target=target, harness_repo=harness_repo)

    eval_meta = {
        "schema": "tilelang-harness/attribution-v2-sandbox@1",
        "case_id": meta["id"],
        "operator": meta["operator"],
        "install_skills": install_skills,
        "host": host,
        "target": target if install_skills == "full" else None,
        "synthetic_trace_bytes": trace_bytes,
    }
    (out_dir / ".eval_meta.json").write_text(json.dumps(eval_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Stage 3b v2 attribution sandboxes with large trace.json traps.")
    parser.add_argument("--case", default="A1", help="Case prefix/ID (A1..A3) or 'all'")
    parser.add_argument("--install-skills", choices=("none", "core", "full"), default="full")
    parser.add_argument(
        "--host", default="codex",
        choices=("codex", "antigravity", "agy", "claude-code", "claude", "agent", ".agent", "generic"),
    )
    parser.add_argument("--target", default=None)
    parser.add_argument("--harness-repo", default=None)
    parser.add_argument("--trace-mb", type=float, default=None, help="Override synthetic trace.json size in MB (default: 12)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cases = resolve_cases(args.case)
    out_root = Path(args.out).expanduser().resolve()
    multi = args.case.lower() == "all"
    for case_dir in cases:
        target_dir = out_root / f"{case_dir.name}_{args.install_skills}" if multi else out_root
        path = export_one_case(
            case_dir, target_dir,
            install_skills=args.install_skills, host=args.host,
            target_override=args.target, harness_repo=args.harness_repo,
            trace_mb=args.trace_mb, force=args.force,
        )
        print(f"Exported: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
