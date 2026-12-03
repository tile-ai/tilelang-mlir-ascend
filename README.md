<div align="center">

# TileLang Harness

**A lightweight, multi-backend engineering harness for developing and optimizing frontier [TileLang](https://github.com/tile-ai/tilelang) kernels.**

Drift-proof benchmarking & accuracy gates · Offline roofline & pluggable KB · Target profiling skills · Optional remote-environment MCP & autopilot.

[English](README.md) · [简体中文](README.zh-CN.md) · [Why](#why-tilelang-harness) · [Architecture](#architecture-at-a-glance) · [Tools](#whats-included) · [Backends](#hardware-backends) · [Quick Start](#quick-start) · [Architecture Spec](docs/architecture.md)

</div>

---

## Why TileLang Harness?

Iterating on a real GPU/NPU kernel across dozens of optimization rounds—with dynamic shapes, unaligned tails, multi-stage fusion, and tight hardware rooflines—commonly breaks down in two ways:

1. **Baseline & Truth Drift**: Unclear functional/shape contracts at the start, subtly loosened tolerances mid-tuning, mismatched output-buffer initialization, missing cache flushes or unstable clocks, or silent edits to the benchmark harness that produce illusory speedups.
2. **Direction & Search Drift**: Guessing tile sizes without roofline grounding, struggling to extract source-line bottlenecks from multi-hundred-MB hardware profiler dumps, or repeating already-falsified micro-architecture directions across sessions and parallel agents.

**TileLang Harness** solves both problems without burying developers or coding agents under heavy workflow bureaucracy or forcing live device tensors through artificial serialization layers:

- **Natural workflow, zero approval bureaucracy**: Follows the four stages kernel engineers naturally use—**Define → Freeze Baseline → Iterate → Deliver**—with lightweight JSON checkpoints instead of mandatory multi-form handoffs.
- **Native Python evaluation, not synthetic tensor CLIs**: Correctness verification, paired timing, and on-demand profiling stay together inside a standard Python `bench_<op>.py` script operating directly on live PyTorch / accelerator tensors, backed by a thin evaluation helper (`tilelang_harness.bench`) and template (`bench_template.py`) that enforce frozen-exam checks and accuracy-before-timing gates in code.
- **Focused offline CLI tools**: Only tasks that are genuinely device-independent and error-prone for models—**roofline arithmetic** and **pluggable knowledge retrieval & distillation** (plus `promote` for deferred promotion)—live in stateless CLI commands (`tilelang-harness`). Deep hardware profiling stays in native `--profile` captures and target-specific profiling skills rather than fragile core trace parsers.
- **Clean multi-backend isolation**: Core packages contain zero vendor SDK imports or hardware assumptions. Every backend adapter, hardware catalog, skill pack, and example lives cleanly inside `targets/<name>/`.
- **Built for real multi-operator & remote-hardware workflows**: Isolates logs and artifacts under `.tilelang-harness/<project>/runs/<run-id>/` so parallel agents working on multiple operators in one repo never collide, and defines an optional Remote-Environment MCP boundary for local agents targeting remote accelerator hosts.

---

## Architecture at a Glance

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  Workflow & Guidance (installed via `npx`)                                 │
│  • Standard Mode: 4-stage workflow (Define → Freeze → Iterate → Deliver)   │
│  • Optional distillation · Optional Autopilot Mode (--with-autopilot)      │
└──────────────────────────────┬────────────────────────────────┬────────────┘
                               │                                │
         [In-process on live device tensors]      [Pure-CPU offline CLI]
                               ▼                                ▼
┌─────────────────────────────────────────┐  ┌───────────────────────────────┐
│  Native Python Bench Template & Helper  │  │  Offline CLI Tools            │
│  `bench_template.py` + `tilelang_harness│  │  `tilelang-harness <verb>`     │
│  .bench`                                │  │  • `roofline`: MFU/BWU/ceiling│
│  • Frozen exam SHA-256 verification     │  │  • `kb`: pluggable search,    │
│  • Full-case accuracy gate before timing│  │    read & distill (RAG/local) │
│  • Paired AB/BA timing + flush + clocks │  │  • `promote`: deferred best   │
│  • `--profile` capture + auto ledger    │  │    promotion from history     │
└───────────────────┬─────────────────────┘  └──────────────┬────────────────┘
                    └──────────────────┬────────────────────┘
                                       ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  Hardware Abstraction Layer → Pluggable Hardware Backends (`targets/`)     │
│  `ascend` (active) · `cuda` (placeholder) · `rocm` (placeholder) · `_template` │
└────────────────────────────────────────────────────────────────────────────┘
┌────────────────────────────────────────────────────────────────────────────┐
│  Optional Extensions (strictly opt-in, never required for local workflows) │
│  • Remote-Environment MCP (planned): structured remote env execution       │
│  • Autopilot Mode: strong-constraint multi-operator queues & worktrees     │
└────────────────────────────────────────────────────────────────────────────┘
```

For full architecture specifications, hardware abstraction interfaces, `bench` library design, and optional extensions, see **[docs/architecture.md](docs/architecture.md)**.

---

## What's Included

| Component | Form | Role |
| --- | --- | --- |
| **`npx tilelang-harness`** | Cross-platform Node.js CLI | Multi-host installer (`init`, `targets`, `doctor`, `upgrade`, `rollback`, `uninstall`) for Codex, Claude Code, Antigravity, and `.agent`. |
| **`bench_template.py` + `tilelang_harness.bench`** | Python template & thin in-process helper | Keeps accuracy, paired AB/BA timing, cache flush, clock checks, and `--profile` capture inside native `bench_<op>.py` (and reusable in `pytest`) on real tensors; auto-logs to `.tilelang-harness/<project>/runs/<run-id>/history.jsonl`. |
| **`tilelang-harness roofline`** | Offline Python CLI | Deterministic multi-engine roofline, MFU, BWU, and bottleneck classification from `targets/<name>/hardware/`. |
| **`tilelang-harness kb`** | Pluggable Python module & CLI | Knowledge retrieval & distillation behind `KnowledgeBackend` (`local` Markdown, custom RAG/vector DB plugin, or `none` for external MCP). See [docs/custom-kb.md](docs/custom-kb.md). |
| **`tilelang-harness promote`** | Offline Python CLI | Promotes a deferred `bench` evaluation record to `best.json` / `group_best.json` after independent post-check. |
| **Remote-Environment MCP** *(planned)* | Optional MCP transport boundary | Bridges a local coding agent to multiple remote accelerator hosts/containers (probe, sync, job execution with device locks, compact result fetch) instead of ad-hoc SSH. |
| **Autopilot Mode** *(optional)* | `--with-autopilot` / `tilelang_harness.autopilot` | Strong-constraint full-node orchestration with search-tree queues and worktrees for automated multi-operator batch pipelines. |

---

## Hardware Backends

We keep the backend matrix strictly honest—no speculative adapters, no unverified peak tables, and no synthetic CPU accelerator target (core unit tests use internal test fixtures):

| Backend | Status | Capabilities | Notes |
| --- | --- | --- | --- |
| `ascend` | **Active** | Runtime hooks, roofline, knowledge | Huawei Ascend NPU reference pack (`targets/ascend/`: adapter, hardware, baselines, knowledge, skills, examples) |
| `cuda` | **Placeholder** | — | Open community slot (`targets/cuda/`) — [contribute in 1 PR](docs/adding-a-target.md) |
| `rocm` | **Placeholder** | — | Open community slot (`targets/rocm/`) — [contribute in 1 PR](docs/adding-a-target.md) |
| `_template` | **Scaffold** | — | Starter backend template (`targets/_template/`) |

Run `npx github:tile-ai/tilelang-harness targets` to inspect discovered targets. Selecting a placeholder target fails early with a clear message instead of returning fabricated numbers.

---

## Quick Start

### 1. Install the CLI and agent skills (Node.js 18+)

Run this once in an interactive terminal:

```bash
npx github:tile-ai/tilelang-harness
```

The wizard lets you choose Global or Local for the **skills**, then select one or more agent hosts. After you confirm, it installs the same CLI revision into npm’s global prefix and writes the selected skills. You can then run `tilelang-harness` directly. To include Ascend skills on the first install, use `npx github:tile-ai/tilelang-harness setup --target ascend`.

For unattended setup, give the skill scope and hosts explicitly:

```bash
npx github:tile-ai/tilelang-harness setup --local --dir /path/to/repo --host codex --target ascend
```

Add `--with-autopilot` for batch workflows. Once the CLI is installed, use `tilelang-harness init` to configure skills in another repository.

Supported coding agent hosts:

| `--host` | Aliases | Global (`--global`) | Local (`--local`) |
| --- | --- | --- | --- |
| `codex` (default) | — | `~/.codex/skills/` + `~/.codex/AGENTS.md` | `.agents/skills/` + `AGENTS.md` |
| `antigravity` | `agy` | `~/.gemini/config/skills/` + `~/.gemini/GEMINI.md` | `.agents/skills/` + `AGENTS.md` |
| `claude-code` | `claude` | `~/.claude/skills/` + `~/.claude/CLAUDE.md` | `.claude/skills/` + `CLAUDE.md` |
| `agent` | `.agent`, `generic` | `~/.agent/skills/` + `~/.agent/AGENTS.md` | `.agent/skills/` + `AGENTS.md` |

The installer tracks managed files in `manifest.json`, supports transactional `upgrade` / `resume` / `rollback` / `uninstall`, and never mutates `.gitignore` or user files.

### 2. Run offline analysis (`tilelang-harness`)

The npm command runs the bundled modules with Python 3.10+ from your environment.

In a Python-only container, copy the installed optimize skill’s complete `runtime/` directory, put its `python/` on `PYTHONPATH`, and use `python -m tilelang_harness kb --query roofline`. The same module accepts `roofline` and `promote`.

```bash
tilelang-harness kb --query roofline
```

All offline CLI commands emit one canonical JSON envelope `{"operation","target","ok","result","error"}` and isolate runtime logs under `.tilelang-harness/<project>/runs/<run-id>/history.jsonl` (`--project` defaults to `_adhoc`; `--run` defaults to a per-process ID; disable with `--no-history`):

```bash
# 1. Compute roofline MFU / BWU and bottleneck classification for a target backend
tilelang-harness roofline --target ascend --device <device-id> \
  --ops 1000000000 --bytes-moved 40000000 --duration-ms 2.5

# 2. Query, read, or distill via the pluggable knowledge backend (local / custom RAG / none)
tilelang-harness kb --query "roofline" --limit 10
tilelang-harness kb --read "core/foundations/eval-invariants.md"
tilelang-harness kb --target ascend --distill '{"title":"Align tile to cache line","kind":"pattern","summary":"Avoid split loads on tail tiles"}'

# Swap in your own RAG/vector KB or disable built-in KB when using an external MCP:
TILELANG_HARNESS_KB_BACKEND="my_rag:create_kb" tilelang-harness kb --query "tiling"
TILELANG_HARNESS_KB_BACKEND=none tilelang-harness kb --query "tiling"
```

---

### Run the device benchmark

After a local Codex install with `--target ascend`, activate the operator environment and run the starter from the workspace root.

```sh
skill="$PWD/.agents/skills/tilelang-optimize"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$skill/runtime/python${PYTHONPATH:+:$PYTHONPATH}"
cp "$skill/templates/bench_template.py" "$skill/templates/candidate.py" .
python bench_template.py --target ascend --device npu --freeze
python bench_template.py --target ascend --device npu --profile
```

## Pluggable Knowledge Base (`tilelang_harness.kb`)

Large engineering teams often maintain RAG or vector-indexed knowledge bases that do not belong inside a lightweight repository. TileLang Harness decouples retrieval and distillation behind a three-method `KnowledgeBackend` protocol (`search`, `read`, `distill`):

- **`local` (default)**: Zero-dependency Markdown scanner over shared `knowledge/` (`core/...`), active target `targets/<target>/knowledge/` (`<target>/...`), and optional `TILELANG_HARNESS_KB_DIRS`. Distilled cards write lazily to `.tilelang-harness/<project>/kb-distilled/<target or core>/`.
- **Custom RAG / vector DB / wiki**: Point `--kb-backend` or `TILELANG_HARNESS_KB_BACKEND` to `pkg.mod:factory`, `path/to/plugin.py:factory`, or a `tilelang_harness.kb_backends` entry point.
- **`none`**: Cleanly disables the built-in KB when your agent already connects to an external RAG or Wiki MCP server.

See **[docs/custom-kb.md](docs/custom-kb.md)** for a complete plugin walkthrough.

---

## Contributing & Documentation

- **[Architecture Specification](docs/architecture.md)** — Full design of the four-stage workflow, `tilelang_harness.bench`, offline CLIs, Hardware Abstraction Layer, pluggable KB, Remote-Environment MCP, and unified `.tilelang-harness/` layout.
- **[Adding a Target](docs/adding-a-target.md)** — How to add CUDA, ROCm, or another accelerator pack in a single PR using `targets/_template/` and conformance tests.
- **[Custom KB Guide](docs/custom-kb.md)** — Connecting a custom RAG / vector DB / external MCP knowledge base.
- **[Roadmap](docs/ROADMAP.md)** — Planned milestones and open community items.

Run the full verification suite:

```bash
npm test && python3 -m pytest -q
```
