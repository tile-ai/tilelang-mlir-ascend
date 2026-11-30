#!/usr/bin/env python3
"""Export an isolated read-only replay workspace with orthogonal evidence & KB controls.

Pure Python 3 stdlib; zero duplication inside Git while enabling clean controlled A/B experiments:
  --profile baseline|attributed:
    - baseline:   origin/harness evidence view (clean source + .asc + 8 msprof CSVs + uninstrumented PipeTimeline trace)
    - attributed: full attribution evidence view (+ mark_stamp summary/trace + -g InstrTimeline summary/trace)
  --install-skills none|full|blind:
    - none:  export input/ only (caller installs skills separately, e.g. from origin/harness)
    - full:  install full managed Harness skills into the sandbox (open-book KB routing test)
    - blind: install managed Harness skills with the 8 Attention-Bwd answer-leaking KB cards masked out
             (closed-book test forcing genuine source + profiling + mark_stamp/InstrTimeline reasoning)
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
import re
import shutil
import subprocess
import sys

import os

SUITE_ROOT = Path(__file__).resolve().parent
BENCHMARK_ROOT = SUITE_ROOT.parents[1]

HOST_SKILLS_SUBDIR = {
    "codex": ".agents/skills",
    "antigravity": ".agents/skills",
    "agy": ".agents/skills",
    "claude-code": ".claude/skills",
    "claude": ".claude/skills",
    "agent": ".agent/skills",
    ".agent": ".agent/skills",
    "generic": ".agent/skills",
}

# Cards derived directly from FlashMask Prefill Bwd optimization that would spoil E1-E5 in closed-book eval.
BLIND_MASKED_KB_CARDS = (
    "families/attention/PLAYBOOK.md",
    "patterns/l0c-pingpong-dq-first-128x128-bwd.md",
    "patterns/cv-explicit-ring-pipeline.md",
    "patterns/simd-vf-256b-fusion.md",
    "patterns/l2-adaptive-sectioning.md",
    "patterns/falsified/2d-zigzag-atomic-contention.md",
    "patterns/falsified/q-outer-gqa-traffic-blowup.md",
    "patterns/falsified/non-resident-dkdv-atomic-writeback.md",
)


def resolve_cases(case_arg: str) -> list[Path]:
    all_cases = sorted(
        p for p in SUITE_ROOT.iterdir()
        if p.is_dir() and p.name.startswith("E") and (p / "input").is_dir()
    )
    if case_arg.lower() == "all":
        return all_cases
    matches = [p for p in all_cases if p.name == case_arg or p.name.startswith(case_arg + "-")]
    if not matches:
        valid = ", ".join(p.name for p in all_cases)
        raise ValueError(f"Unknown case {case_arg!r}; expected 'all' or one of: {valid}")
    if len(matches) > 1:
        raise ValueError(f"Ambiguous case prefix {case_arg!r}: {[p.name for p in matches]}")
    return matches


def write_baseline_task_md(src_task: Path, dst_task: Path, trace_filename: str) -> None:
    lines = src_task.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        if "instr_timeline_summary.md" in line or "mark_stamp_summary.md" in line:
            out.append(
                f"2. 结合 `csv/` 与 `traces/{trace_filename}` 定位具体硬件瓶颈与 TileLang / `.asc` 源码位置；"
            )
        elif line.startswith("- mode:"):
            out.append("- mode: read-only offline replay analysis (baseline uninstrumented view)")
        else:
            out.append(line)
    dst_task.write_text("\n".join(out) + "\n", encoding="utf-8")


def write_baseline_analysis_data_md(src_ad: Path, dst_ad: Path, trace_filename: str) -> None:
    lines = src_ad.read_text(encoding="utf-8").splitlines()
    out = []
    in_manifest = False
    for line in lines:
        if line.startswith("## 产物清单"):
            in_manifest = True
            out.append(line)
            out.append("")
            out.append(
                "- `csv/`：`OpBasicInfo.csv`、`PipeUtilization.csv`、`ArithmeticUtilization.csv`、"
                "`L2Cache.csv`、`Memory.csv`、`MemoryL0.csv`、`MemoryUB.csv`、`ResourceConflictRatio.csv`"
            )
            out.append(
                f"- `traces/{trace_filename}`：干净无插桩构建的 `PipeTimeline` 流水轨迹"
                "（`msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory`）"
            )
            continue
        if in_manifest:
            continue
        if line.startswith("- **采集隔离**："):
            out.append(
                "- **采集口径**：全部产物均来自干净无插桩构建（`msprof op --aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory`），"
                "未包含源码级插桩或逐指令调试符号轨迹。"
            )
        else:
            out.append(line)
    dst_ad.write_text("\n".join(out) + "\n", encoding="utf-8")


def sanitize_state_for_blind(state_md: Path) -> None:
    """Remove direct KB card path references in STATE.md when those cards are masked in blind mode."""
    lines = state_md.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        if "non-resident-dkdv-atomic-writeback.md" in line:
            out.append(
                "  - 已知反例：释放 L0C 常驻 `dK/dV`、每 Q-tile 用 `FIXPIPE` 原子写回 GM 会导致 `FIXP -> GM` 原子写暴涨 3× 反超 Cube。"
            )
        else:
            out.append(line)
    state_md.write_text("\n".join(out) + "\n", encoding="utf-8")


def copy_trace(src_gz: Path, dst_dir: Path, decompress: bool) -> str:
    dst_dir.mkdir(parents=True, exist_ok=True)
    if decompress and src_gz.name.endswith(".gz"):
        out_name = src_gz.name[:-3]
        with gzip.open(src_gz, "rb") as fin, (dst_dir / out_name).open("wb") as fout:
            shutil.copyfileobj(fin, fout)
        return out_name
    shutil.copy2(src_gz, dst_dir / src_gz.name)
    return src_gz.name


def mask_kb_for_blind(kb_root: Path) -> None:
    """Remove Attention-Bwd answer-leaking cards and keep INDEX.md + cross-links valid."""
    masked_pattern_names = {Path(rel).name for rel in BLIND_MASKED_KB_CARDS if Path(rel).name != "PLAYBOOK.md"}
    for rel in BLIND_MASKED_KB_CARDS:
        target = kb_root / rel
        if target.exists():
            target.unlink()
    # Prune now-empty families/attention directory
    attn_dir = kb_root / "families" / "attention"
    if attn_dir.is_dir() and not any(attn_dir.iterdir()):
        attn_dir.rmdir()

    # Remove masked card rows from INDEX.md (match exact relative paths, never bare PLAYBOOK.md!)
    index_md = kb_root / "INDEX.md"
    index_lines = index_md.read_text(encoding="utf-8").splitlines()
    filtered = [
        line for line in index_lines
        if not any(rel in line for rel in BLIND_MASKED_KB_CARDS)
        and "attention/PLAYBOOK.md" not in line
    ]
    index_md.write_text("\n".join(filtered) + "\n", encoding="utf-8")

    # Neutralize any remaining relative link pointing to a masked card (e.g. reduction-norm -> simd-vf-256b-fusion)
    link_re = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
    for md in kb_root.rglob("*.md"):
        txt = md.read_text(encoding="utf-8")
        changed = False

        def repl(m: re.Match[str]) -> str:
            nonlocal changed
            target = m.group(2)
            if any(bn in target for bn in masked_pattern_names) or "attention/PLAYBOOK.md" in target:
                changed = True
                return "通用 256B `SimdVF` 融合原则"
            return m.group(0)

        new_txt = link_re.sub(repl, txt)
        if changed:
            md.write_text(new_txt, encoding="utf-8")

    # Validate the masked KB passes validate_kb.py cleanly (zero broken links / orphan cards)
    validator = kb_root / "scripts" / "validate_kb.py"
    if validator.is_file():
        proc = subprocess.run([sys.executable, str(validator)], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Blind KB failed validation:\n{proc.stdout}\n{proc.stderr}")


def resolve_harness_cli(harness_repo: str | None) -> list[str]:
    candidates: list[Path] = []
    if harness_repo:
        candidates.append(Path(harness_repo).expanduser().resolve() / "bin" / "tilelang-harness.js")
    env_repo = os.environ.get("TILELANG_HARNESS_REPO")
    if env_repo:
        candidates.append(Path(env_repo).expanduser().resolve() / "bin" / "tilelang-harness.js")
    # Sibling checkout convention: ../tilelang-mlir-ascend/bin/tilelang-harness.js
    candidates.append(BENCHMARK_ROOT.parent / "tilelang-mlir-ascend" / "bin" / "tilelang-harness.js")
    for c in candidates:
        if c.is_file():
            return ["node", str(c)]
    global_bin = shutil.which("tilelang-harness")
    if global_bin:
        return [global_bin]
    raise FileNotFoundError(
        "tilelang-harness CLI not found; pass --harness-repo /path/to/tilelang-mlir-ascend, "
        "set TILELANG_HARNESS_REPO, or install tilelang-harness on PATH"
    )


def install_skills_in_sandbox(sandbox_root: Path, *, mode: str, host: str, harness_repo: str | None = None) -> None:
    if mode == "none":
        return
    cli_cmd = resolve_harness_cli(harness_repo)
    proc = subprocess.run(
        [*cli_cmd, "init", "--local", "--dir", str(sandbox_root), "--host", host],
        cwd=sandbox_root,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to install skills into sandbox:\n{proc.stdout}\n{proc.stderr}")
    if mode == "blind":
        skills_rel = HOST_SKILLS_SUBDIR[host.lower()]
        kb_root = sandbox_root / skills_rel / "tilelang-ascend-knowledge"
        mask_kb_for_blind(kb_root)


def export_one_case(
    case_dir: Path,
    out_dir: Path,
    *,
    profile: str,
    decompress_traces: bool,
    install_skills: str,
    host: str,
    harness_repo: str | None = None,
    force: bool = False,
) -> Path:
    if out_dir.exists():
        if not force:
            raise FileExistsError(f"Destination already exists: {out_dir} (pass --force to overwrite)")
        shutil.rmtree(out_dir)

    src_input = case_dir / "input"
    if profile == "attributed":
        shutil.copytree(src_input, out_dir)
        if decompress_traces:
            tr_dir = out_dir / "evidence" / "traces"
            for gz in sorted(tr_dir.glob("*.json.gz")):
                copy_trace(gz, tr_dir, decompress=True)
                gz.unlink()
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_input / "STATE.md", out_dir / "STATE.md")
        shutil.copytree(src_input / "candidate", out_dir / "candidate")

        ev_src = src_input / "evidence"
        ev_dst = out_dir / "evidence"
        ev_dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ev_src / "csv", ev_dst / "csv")

        p1_gz = ev_src / "traces" / "p1_base_pipetimeline.trace.json.gz"
        trace_name = copy_trace(p1_gz, ev_dst / "traces", decompress=decompress_traces)

        write_baseline_task_md(src_input / "TASK.md", out_dir / "TASK.md", trace_name)
        write_baseline_analysis_data_md(ev_src / "ANALYSIS_DATA.md", ev_dst / "ANALYSIS_DATA.md", trace_name)

    if install_skills == "blind":
        sanitize_state_for_blind(out_dir / "STATE.md")
    install_skills_in_sandbox(out_dir, mode=install_skills, host=host, harness_repo=harness_repo)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Case prefix (E1..E5), full dir name, or 'all'")
    parser.add_argument(
        "--profile",
        choices=("baseline", "attributed"),
        required=True,
        help="'baseline' exports clean uninstrumented origin/harness evidence; 'attributed' exports full mark_stamp + InstrTimeline evidence",
    )
    parser.add_argument(
        "--install-skills",
        choices=("none", "full", "blind"),
        default="none",
        help="Optionally install Harness skills into the sandbox: 'none' (default), 'full' (open-book KB), or 'blind' (masks 8 Attention-Bwd answer cards)",
    )
    parser.add_argument(
        "--host",
        default="codex",
        choices=tuple(HOST_SKILLS_SUBDIR.keys()),
        help="Host layout for --install-skills (default: codex -> .agents/skills + AGENTS.md)",
    )
    parser.add_argument("--harness-repo", default=None, help="Path to tilelang-mlir-ascend checkout (or set TILELANG_HARNESS_REPO)")
    parser.add_argument("--out", required=True, help="Destination directory for exported read-only workspace")
    parser.add_argument(
        "--decompress-traces",
        action="store_true",
        default=None,
        help="Gunzip .trace.json.gz to plain .trace.json (default: enabled for 'baseline', disabled for 'attributed')",
    )
    parser.add_argument(
        "--keep-gz",
        action="store_true",
        help="Keep .trace.json.gz compressed even in 'baseline' profile",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite destination directory if it exists")
    args = parser.parse_args(argv)

    cases = resolve_cases(args.case)
    out_root = Path(args.out).resolve()
    if args.keep_gz:
        decompress = False
    elif args.decompress_traces:
        decompress = True
    else:
        decompress = (args.profile == "baseline")

    for cdir in cases:
        dest = (out_root / cdir.name) if len(cases) > 1 or args.case.lower() == "all" else out_root
        exported = export_one_case(
            cdir,
            dest,
            profile=args.profile,
            decompress_traces=decompress,
            install_skills=args.install_skills,
            host=args.host,
            harness_repo=args.harness_repo,
            force=args.force,
        )
        print(f"[EXPORTED:{args.profile}:skills={args.install_skills}] {cdir.name} -> {exported}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
