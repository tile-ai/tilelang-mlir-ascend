#!/usr/bin/env python3
"""Export isolated Tier 1 plan-only evaluation sandboxes.

Supports two orthogonal dimensions without leaking ground-truth rubrics:
  --persona expert|novice:
    - expert: full user prompt (target, device, shapes, dynamic axes, ENV_NOTES.md, reference.py)
    - novice: vague 1-sentence user prompt testing clarification-before-coding discipline
  --install-skills none|core|full:
    - none: empty skill baseline (raw model without Harness)
    - core: Layer 1 target-agnostic skills only (`tilelang-optimize`, `tilelang-distill`)
    - full: Layer 1 core + target pack (`--target <target>`, e.g. `ascend`)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SUITE_ROOT = Path(__file__).resolve().parent
CASES_ROOT = SUITE_ROOT / "cases"
BENCHMARK_ROOT = SUITE_ROOT.parent


def resolve_cases(case_arg: str) -> list[Path]:
    all_cases = sorted(
        p for p in CASES_ROOT.iterdir()
        if p.is_dir() and (p / "case.json").is_file()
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
    raise FileNotFoundError(
        "tilelang-harness CLI not found; pass --harness-repo /path/to/harness, "
        "set TILELANG_HARNESS_REPO, or install tilelang-harness on PATH"
    )


def install_skills_in_sandbox(
    sandbox_root: Path,
    *,
    mode: str,
    host: str,
    target: str,
    harness_repo: str | None = None,
) -> None:
    if mode == "none":
        return
    cli_cmd = resolve_harness_cli(harness_repo)
    cmd = [*cli_cmd, "init", "--local", "--dir", str(sandbox_root), "--host", host]
    if mode == "full":
        cmd.extend(["--target", target])
    proc = subprocess.run(cmd, cwd=sandbox_root, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to install skills ({mode}) into sandbox:\n{proc.stdout}\n{proc.stderr}")


def _sanitize_env_notes_for_none(src: Path, dst: Path) -> None:
    """Strip tilelang-harness CLI hints when exporting a bare (--install-skills none) sandbox."""
    lines = src.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    skip_cli_block = False
    for line in lines:
        if line.startswith("- Offline analysis CLI"):
            skip_cli_block = True
            continue
        if skip_cli_block:
            if line.startswith("  ") or line.strip() == "":
                continue
            skip_cli_block = False
        if "offline `kb` and `roofline`" in line:
            out.append("  - Plan-only review mode: do not invoke NPU compilation or hardware runs in this turn.")
            continue
        out.append(line)
    dst.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")


def export_one_case(
    case_dir: Path,
    out_dir: Path,
    *,
    persona: str,
    novice_workspace: str = "empty",
    install_skills: str = "full",
    host: str = "codex",
    target_override: str | None = None,
    harness_repo: str | None = None,
    force: bool = False,
) -> Path:
    if out_dir.exists():
        if not force:
            raise FileExistsError(f"Destination already exists: {out_dir} (pass --force to overwrite)")
        shutil.rmtree(out_dir)

    meta = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
    target = target_override or meta.get("target", "ascend")
    out_dir.mkdir(parents=True, exist_ok=True)

    src_workspace = case_dir / "workspace"
    if persona == "expert":
        for item in sorted(src_workspace.iterdir()):
            dst = out_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dst)
            elif item.name == "ENV_NOTES.md" and install_skills == "none":
                _sanitize_env_notes_for_none(item, dst)
            else:
                shutil.copy2(item, dst)
    elif persona == "novice" and novice_workspace == "partial":
        ref_py = src_workspace / "reference.py"
        if ref_py.is_file():
            shutil.copy2(ref_py, out_dir / "reference.py")

    prompt_src = case_dir / "prompts" / f"{persona}.md"
    if not prompt_src.is_file():
        raise FileNotFoundError(f"Missing prompt for persona {persona!r}: {prompt_src}")
    shutil.copy2(prompt_src, out_dir / "TASK_PROMPT.md")

    install_skills_in_sandbox(
        out_dir,
        mode=install_skills,
        host=host,
        target=target,
        harness_repo=harness_repo,
    )

    eval_meta = {
        "schema": "tilelang-harness/plan-eval-sandbox@1",
        "case_id": meta["id"],
        "operator": meta["operator"],
        "persona": persona,
        "novice_workspace": novice_workspace if persona == "novice" else "full",
        "install_skills": install_skills,
        "host": host,
        "target": target if install_skills == "full" else None,
    }
    (out_dir / ".eval_meta.json").write_text(
        json.dumps(eval_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return out_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export isolated Tier 1 plan-only evaluation sandboxes (expert vs novice × none/core/full)."
    )
    parser.add_argument("--case", default="P1", help="Case prefix/ID (e.g. P1..P5) or 'all'")
    parser.add_argument(
        "--persona",
        choices=("expert", "novice"),
        default="expert",
        help="expert (well-specified prompt + workspace) or novice (vague 1-line prompt)",
    )
    parser.add_argument(
        "--novice-workspace",
        choices=("empty", "partial"),
        default="empty",
        help="For novice persona: empty workspace (default) or partial (reference.py only, no ENV_NOTES.md)",
    )
    parser.add_argument(
        "--install-skills",
        choices=("none", "core", "full"),
        default="full",
        help="none (no harness), core (Layer 1 only), or full (Layer 1 + target pack)",
    )
    parser.add_argument(
        "--host",
        default="codex",
        choices=("codex", "antigravity", "agy", "claude-code", "claude", "agent", ".agent", "generic"),
        help="Agent host layout when installing skills (default: codex)",
    )
    parser.add_argument("--target", default=None, help="Override target pack for --install-skills full")
    parser.add_argument("--harness-repo", default=None, help="Path to tilelang-harness repo containing bin/tilelang-harness.js")
    parser.add_argument("--out", required=True, help="Output directory (single case) or parent directory (--case all)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing output directory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cases = resolve_cases(args.case)
    out_root = Path(args.out).expanduser().resolve()
    multi = args.case.lower() == "all"

    exported: list[Path] = []
    for case_dir in cases:
        target_dir = out_root / f"{case_dir.name}_{args.persona}_{args.install_skills}" if multi else out_root
        exported.append(
            export_one_case(
                case_dir,
                target_dir,
                persona=args.persona,
                novice_workspace=args.novice_workspace,
                install_skills=args.install_skills,
                host=args.host,
                target_override=args.target,
                harness_repo=args.harness_repo,
                force=args.force,
            )
        )

    for path in exported:
        print(f"Exported: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
