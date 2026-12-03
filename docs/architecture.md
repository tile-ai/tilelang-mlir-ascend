# TileLang Harness System Architecture

> **Language**: **English** · [简体中文](architecture.zh-CN.md)  
> **Related Docs**: [README (EN)](../README.md) · [README (中文)](../README.zh-CN.md) · [Adding a Target](adding-a-target.md) · [Custom KB Guide](custom-kb.md) · [Roadmap](ROADMAP.md)

---

## 1. Problem Statement & Design Goals

### 1.1 Core Engineering Challenges

Developing and optimizing high-performance kernels with [TileLang](https://github.com/tile-ai/tilelang) on modern heterogeneous accelerators (GPUs / NPUs) typically spans dozens of "analyze–edit–verify–attribute" iterations. Whether driven by human kernel engineers or Coding Agents, long-horizon kernel development consistently faces four systemic risks:

1. **Baseline & Truth Drift**
   - Unclear task boundaries before coding begins—such as dynamic-shape compilation and execution semantics, unaligned tail rules, output-buffer initialization conventions under real end-to-end network execution, error tolerances, and timing scope;
   - Unintended edits to benchmark scripts, reference implementations, or tolerances mid-tuning that silently invalidate comparisons across candidates;
   - Performance measurements missing cache flushes, clock-stability checks, or paired sampling—or invalid candidates entering timing comparisons before passing full correctness verification;
   - Silent execution fallbacks off the intended accelerator path (e.g., to host CPU or unintended fallback units) that violate semantic or timing boundaries.
2. **Direction & Search Drift**
   - Tuning without deterministic roofline ceilings (compute vs. memory bounds), leading to wasted cycles on non-bottleneck parameters;
   - Raw hardware profiler outputs that are multi-hundred-MB and vendor-specific, making it difficult for agents to consume directly or trace hardware stalls and pipeline bubbles back to source lines;
   - Lack of structured experiment records across sessions or agent handoffs, causing repeated exploration of already-falsified micro-architecture dead ends.
3. **Multi-Operator Concurrency Collisions & Large-Scale Knowledge Management**
   - Developing multiple operators concurrently in a single repository with multiple parallel agents quickly causes artifact overwrites, interleaved logs, and git pollution without a unified isolated runtime root;
   - As hardware micro-architecture knowledge scales across chip generations and compiler releases, lightweight repository-local Markdown scanning cannot handle vector embeddings, semantic retrieval, or lifecycle governance; teams must be able to plug in their own knowledge bases seamlessly.
4. **Execution Gap Between Local Agents and Remote Multi-Hardware Environments**
   - Real engineering teams frequently run Coding Agents locally while targeting multiple remote accelerator hosts or containers;
   - Ad-hoc SSH command chaining leads to broken environment activation, multi-job device contention, orphaned remote processes on disconnect, and oversized build/profiler logs flooding the agent context.

### 1.2 Architectural Principles

1. **Hard Invariants, Soft Exploration Guidance**: Enforce the four physical guardrails deterministically in code—exam integrity, accuracy-before-timing gates, fair paired timing, and fallback detection—while leaving optimization strategy, edit granularity, and iteration cadence to the model.
2. **RSI-Aware Elastic Constraints**: Account for continuous capability improvements in foundation models (Recursive Self-Improvement) through a dual-gear structure—always-on physical truth and observability underneath, strictly opt-in procedural workflow control on top—so rigid static processes never cap stronger models.
3. **Decouple In-Process Evaluation from Offline Analysis**: Keep correctness checks, device timing, and raw profiler capture inside the target operator's native Python process operating directly on live device tensors; isolate theoretical roofline modeling, large trace parsing, and knowledge operations into pure-CPU stateless offline tools.
4. **Zero Vendor Leakage & Honest Backend Matrix**: Keep the core engine and shared knowledge base completely free of vendor SDK imports and hardware assumptions. Integrate every accelerator through the Hardware Abstraction Layer, and keep unverified backends strictly as `placeholder` slots.
5. **Single Isolated Runtime Root & Modular Extensibility**: Consolidate all runtime artifacts under `.tilelang-harness/<project>/`, keeping knowledge backends, hardware backend packs, strict orchestration, and remote execution transport cleanly decoupled and opt-in.

---

## 2. System Architecture Overview

![TileLang Harness Layered Architecture](figures/fig1_system_architecture.svg)

As shown in Figure 1, TileLang Harness is organized into four clean, top-down architectural tiers with strict one-way dependencies. The remainder of this specification follows the exact top-down tier order:

| Architectural Tier | Logical Responsibilities | Runtime Dependencies | Section |
| --- | --- | --- | --- |
| **Workflow & Guidance** | Distributes **Standard Mode** (default light 4-stage workflow) and optional **Autopilot Mode** (strict full-node orchestration) to Coding Agent hosts on demand | Node.js >= 18 (installation, lifecycle and CLI dispatch) | Section 3 |
| **Harness Core** | Target-agnostic engineering infrastructure supporting the workflow, centered on the Anti-Drift Gate Hub: kernel bench helper & template, pure-CPU offline CLI, pluggable knowledge module, and isolated runtime root | Pure Python >= 3.10 stdlib for core & offline CLI; `bench` runs in target operator Python env | Section 4 |
| **Hardware Abstraction** | Standardizes declarative backend discovery, device runtime primitives (sync, flush, clocks, timing, capture, fallback check), and hardware catalogs—guaranteeing zero vendor coupling in Harness Core | Pure Python >= 3.10 stdlib | Section 5 |
| **Hardware Backends** | Independently evolved accelerator packs under `targets/<name>/` (`ascend` active reference pack, `cuda` and `rocm` community placeholder slots, `_template` onboarding scaffold) | Zero dependencies during discovery; lazy vendor SDK imports inside runtime primitives | Section 5 |

---

## 3. Workflow & Guidance: Four-Stage Lifecycle and Elastic Constraints

![Four-Stage Lifecycle and Dual-Gear Elastic Constraint Model](figures/fig2_lifecycle_and_rsi.svg)

### 3.1 Natural Four-Stage Lifecycle

Kernel development from scoping to delivery naturally follows the four logical stages illustrated in Figure 2(a). Each stage is backed by the Harness Core infrastructure in Section 4 and persists minimal machine-readable checkpoints without mandatory approval forms or heavy process reports:

1. **Stage 1 · Define (Establish Task Boundaries)**
   - Lock functional semantics, shape contracts and dynamic-shape compilation/execution rules, dtypes and layouts, tolerances, **real end-to-end network output-buffer initialization conventions**, timing boundaries, and target metrics;
   - Emit a compact `.tilelang-harness/<project>/spec.json` serving as the single semantic ground truth for reference and test construction.
2. **Stage 2 · Freeze Baseline (Verify Environment & Lock Exam)**
   - Verify target toolchain and runtime readiness;
   - Physically separate **Exam Files** (deterministic inputs, independent high-precision reference, tolerance checks, and optional baseline wrapper) from **Candidate Files** (editable TileLang kernel implementations);
   - Measure the reference baseline via the kernel benchmark script, compute SHA-256 digests over the exam files, and write `.tilelang-harness/<project>/baseline.json`.
3. **Stage 3 · Iterate (Fast Attribution ↔ Edit ↔ Eval Loop)**
   - **Anchor & Hypothesize**: Compute compute/memory ceilings with offline `roofline`, optionally consult `kb` for known bottleneck patterns and falsified traps, and form a minimal falsifiable hypothesis;
   - **Edit & Benchmark In-Process**: Modify the candidate kernel and run the operator benchmark script, automatically passing through exam-hash verification, full accuracy gating, and paired timing with structured logging;
   - **Offline Attribution**: When measured latency lags the target, trigger raw profiler capture from the same benchmark entry point and inspect compact native summary tables or use the target's dedicated profiling skill (without loading large raw trace dumps into context), then proceed to the next iteration.
4. **Stage 4 · Deliver & Distill (Full Verification & Optional Distillation)**
   - Re-verify across the complete required case matrix and report every case honestly—including regressions slower than baseline, accuracy margins, hardware/toolchain scope, and reproduction commands;
   - Optionally distill reusable micro-architecture patterns or falsified anti-patterns back into the configured knowledge backend via `kb`.

### 3.2 RSI-Aware Dual-Gear Elastic Constraints

The durability of an Agent Harness depends on how its constraint model scales with **continuously improving foundation models (Recursive Self-Improvement)**, as illustrated in Figure 2(b):

- **Divergent Value of Two Constraint Classes**:
  - **Rigid procedural control** (mandatory serialized nodes, per-stage approval handoffs, fixed-schema process reports) compensates for weaker models' planning and discipline limits. As foundation models strengthen, rigid procedural overhead yields diminishing returns and becomes a significant token tax and velocity cap;
  - **Physical truth and hardware observability** (drift-guarded exams and baselines, full accuracy-before-timing gates, fair paired timing, deterministic roofline bounds, and high-signal hardware attribution) act as **positive leverage** for stronger models—enabling faster convergence to hardware limits while guarding against unintended benchmark exploitation.
- **Dual-Gear Architecture**:
  - **Standard Mode (Default Light)**: Keeps all physical invariants and offline observability tools always active alongside the natural four-stage lifecycle and compact JSON checkpoints, letting frontier models iterate rapidly within a single session;
  - **Autopilot Mode (Optional Strict)**: Designed for smaller/faster model fleets or unattended high-volume batch operator pipelines, explicitly enabling mandatory full-node traversal, structured contracts, and search-tree budget control.

### 3.3 Autopilot Mode: Optional Strict Full-Node Orchestration

**Autopilot Mode** (`python/tilelang_harness/autopilot/` and optional skill `tilelang-autopilot`) forms the **strict-constraint gear**, complementing the default lightweight Standard Mode:

- **Mechanism**:
  - Models kernel development as a controlled state machine and directed dependency queue, **requiring agents to traverse every lifecycle node and submit structured contracts** (project registration, immutable input freezing, candidate identity tracking, search-tree hypotheses and lineage, and separation of task acceptance from best-candidate promotion);
  - Isolates concurrent code edits in dedicated worktrees and tracks step budgets, resource reservations, and job settlement in a programmatic control ledger for cross-session recovery and reconciliation.
- **Proven Effectiveness & Trade-Off**:
  - This strict orchestration model has been **proven effective in long-horizon optimization of complex kernels**—substantially reducing skipped steps, lost context, and evidence drift when using weaker models, making it well suited for **automated pipelines driving many smaller/faster models in parallel to generate operators at scale**;
  - Its trade-off is **significantly higher token consumption and state-transition overhead**, which slows down interactive frontier exploration by stronger models.
- **Isolation Boundary**:
  - Autopilot is a **strictly opt-in module** (`--with-autopilot`) that depends one-way on Harness Core and shares the same `.tilelang-harness/<project>/` directory;
  - The core bench helper, offline CLIs, and Standard Mode remain completely unaware of and decoupled from Autopilot.

---

## 4. Harness Core: Engineering Infrastructure & Toolset

Harness Core provides the target-agnostic engineering infrastructure that powers the four-stage workflow in Section 3. Centered around the Anti-Drift Gate Hub, it comprises four cohesive components matching the four blocks inside Harness Core in Figure 1.

### 4.1 Kernel Bench Helper & Reusable Template (`tilelang_harness.bench`)

In-process execution infrastructure powering Stage 2 (baseline freezing), Stage 3 (per-iteration evaluation and capture), and Stage 4 (full delivery verification). Because accuracy verification, device timing, and profiler capture depend directly on live device tensors, dynamic metadata, and compiler runtime state, evaluation runs inside the target operator's native Python process via a **standard benchmark script template + lightweight Python helper library**, without cross-process tensor serialization:

- **Exam/Candidate Separation & Dual Entry-Point Reuse**
  - **Exam Files**: Deterministic input generation, independent high-precision reference, error checks, and optional baseline wrapper, frozen via SHA-256 in Stage 2;
  - **Candidate Files**: Editable TileLang kernel implementation iterated freely during Stage 3;
  - `tilelang_harness.bench` decomposes exam-hash verification, accuracy gating, paired timing, and auto-logging into composable primitives usable both from standalone `bench_<op>.py` scripts generated from the template and directly inside existing `pytest` suites.
- **Four-Step Deterministic Gate Pipeline**
  1. **Exam Digest Check & Graceful Degradation**: `frozen_files` covers only the source and config files defining the exam (never large raw tensor dumps, and never the editable candidate kernel). Ad-hoc runs without a baseline are permitted with a clear warning (`official_comparison: false`, no `best.json` update). If a frozen exam file is modified mid-iteration, the runner **does not hard-abort** (so agents can diagnose or fix buggy test scripts); instead, it **degrades gracefully to an unofficial run**—emitting a prominent warning, stamping `exam_modified: true` and `comparable_to_baseline: false`, and blocking `best.json` promotion until the user explicitly re-freezes the baseline.
  2. **Network-Aligned Accuracy-Before-Timing Gate**: Rather than hardcoding universal `NaN` buffer pre-fill, the template and `spec.json` guide developers to **initialize output buffers strictly according to real end-to-end network semantics** (preserving zero-init for accumulate/partial-write outputs, while recommending sentinel fill during accuracy checks for full-overwrite outputs to catch unwritten tails). All required cases are verified first—supporting in-place dynamic metadata mutation to validate cache invalidation—and **any single accuracy failure records the failure and exits immediately before timing**.
  3. **Physics-Safe Timing & On-Demand Profiling**: Only after every required case passes accuracy does the helper invoke the active backend's device runtime primitives for synchronization, cache flushing, clock-stability observation, paired AB/BA timing, and fallback detection. When profiling is requested explicitly, raw profiler artifacts are captured through the same entry point into the active run directory, strictly separated from official timing runs to avoid measurement overhead contamination.
  4. **Zero-Form Auto-Ledger**: Every run appends a compact structured record to the run ledger and automatically updates `best.json` only when all required cases pass accuracy, no exam drift occurred, full required coverage is met, and performance strictly improves.

For a diagnostic subset, validate every selected case before paired timing or capture. The run records missing required cases and cannot update the best pointer. Formal comparisons require a fully covered case matrix and verified cache and candidate fallback checks.

### 4.2 Pure-CPU Offline Analysis CLI (`tilelang-harness`)

Stateless offline tools powering Stage 3 bottleneck grounding, deferred promotion, and Stage 4 knowledge distillation. All deterministic analysis and knowledge tasks that do not require an accelerator converge into **3 pure Python >= 3.10 stdlib CLI subcommands** sharing one canonical JSON envelope `{"operation", "target", "ok", "result", "error"}`:

| Command | Logical Role | Input / Output Contract | Hardware-Agnostic Boundary |
| --- | --- | --- | --- |
| **`tilelang-harness roofline`** | Deterministic performance ceiling modeling & efficiency calculation | Inputs: target backend, device ID, compute engine type, effective/actual op counts, memory bytes across hierarchy levels, measured duration<br>Outputs: compute/memory ceilings, arithmetic intensity, MFU, BWU, and bound classification | Modeling math is generic; device SKUs, valid engine sets, and hardware peaks live exclusively in `targets/<name>/hardware/` |
| **`tilelang-harness kb`** | Knowledge search, retrieval, and post-run distillation | Inputs: target backend, query / card ID / distilled entry, optional backend selector, result limit<br>Outputs: ranked summaries, full card contents, or write receipt | Decoupled from storage and retrieval engines via `KnowledgeBackend` (Section 4.3) |
| **`tilelang-harness promote`** | Deferred promotion of a verified evaluation record | Inputs: project root, run ID, optional record index<br>Outputs: promotion status and updated `best.json` / `group_best.json` | Operates purely on normalized history records produced by `tilelang_harness.bench` |

> **Scope Boundary**: Offline analysis and knowledge tools in this repository remain **CLI and Python-library first**; this repository does not host a local offline replay-sandbox MCP server. Standalone offline benchmark repositories that require read-only sandbox wrapping can wrap the same underlying core functions directly.

### 4.3 Pluggable Knowledge Base Module (`tilelang_harness.kb`)

As kernel engineering matures across accelerator generations and compiler releases, micro-architecture insights, compiler quirks, falsified traps, and tuning cases grow into a **very large knowledge base**. Simple repository-local Markdown scanning cannot sustain high recall or ranking precision at that scale, while a lightweight zero-dependency harness should never embed a heavy vector database or RAG stack.

TileLang Harness therefore decouples the **invocation protocol** from the **storage and retrieval engine**, giving users full ownership of their knowledge stack via a minimal three-method `KnowledgeBackend` protocol:
- `search(query, target, limit)`: Retrieve ranked summaries matching target architecture and bottleneck symptoms;
- `read(card_id, target)`: Read the full content of a specific knowledge entry;
- `distill(entry, target)`: Persist or propose a verified pattern or falsified anti-pattern into the active backend.

Users switch seamlessly among three modes via CLI flag or environment variable:
1. **`local` (zero-config default)**: Zero-dependency Markdown scanner over shared `knowledge/`, active backend `targets/<name>/knowledge/`, and optional external directories, writing distilled drafts safely to `.tilelang-harness/<project>/kb-distilled/<scope>/`;
2. **Custom Plugin (RAG / Vector DB / Enterprise Wiki)**: Connects any user-built RAG retrieval and ingestion pipeline via module factory path or Python entry point, transparently to upper-tier agents;
3. **`none` (clean pass-through disable)**: Disables the built-in KB cleanly when the agent host already connects to an external RAG or Wiki MCP server, avoiding duplicate tools and context clutter.

### 4.4 Unified Isolated Runtime Root (`.tilelang-harness/`)

All runtime state, frozen checkpoints, experiment logs, and local distilled drafts live under a single gitignored `.tilelang-harness/` directory at the repository root, eliminating write collisions across concurrent operators and parallel agents:

```text
.tilelang-harness/
└── <project>/                        # Isolated per operator/task (defaults to `_adhoc`)
    ├── spec.json                     # Stage 1: task contract & real-network buffer init rules
    ├── baseline.json                 # Stage 2: exam file digests & measured reference baseline
    ├── best.json                     # Auto-maintained pointer to best comparable candidate
    ├── runs/
    │   └── <run-id>/                 # Dedicated per concurrent agent/session, zero collisions
    │       ├── history.jsonl         # Append-only structured evaluation & CLI ledger
    │       └── profile/              # On-demand raw hardware profiler captures
    ├── kb-distilled/<scope>/         # Local-mode distilled pattern & anti-pattern drafts
    └── (present only when Autopilot Mode is enabled)
        ├── project.json              # Project ownership, lifecycle, and registered repo
        ├── search/tree.json          # Search tree, explicit dependency queue & budget ledger
        └── worktrees/                # Isolated git worktrees for concurrent sub-tasks
```

---

## 5. Hardware Abstraction Layer & Hardware Backends

### 5.1 Declarative Discovery & Lazy Loading

Each accelerator backend lives in an isolated directory `targets/<slug>/` and registers itself with Harness Core via a declarative manifest `target.json` (schema `tilelang-harness/target@1`) declaring its slug, display name, status (`active` / `placeholder`), adapter entry point, supported capabilities, hardware catalog directory, target knowledge directory, and optional target skills directory.

- **Zero Code Execution During Discovery**: Listing or inspecting available backends reads `target.json` manifests only and never imports backend Python modules;
- **Role-Scoped Lazy Loading**: Backend adapters load only when explicitly selected for an `active` backend, and every vendor SDK import is strictly deferred inside device runtime primitives;
- **Honest Placeholders**: Selecting a `placeholder` backend fails early with an actionable message pointing to the onboarding guide—never silently falling back or fabricating metrics.

### 5.2 Two Orthogonal Hardware Abstraction Interfaces

To ensure pure-CPU offline tools never trigger device SDK dependencies, the Hardware Abstraction Layer cleanly partitions hardware behavior into two single-responsibility interfaces:

1. **Device Runtime Hooks (`DeviceRuntimeHooks`, in-process, called by `tilelang_harness.bench`)**
   - Environment probe (device/driver/toolchain readiness), device synchronization, cache flush, clock sampling, high-precision timing, raw profiler capture, and target-specific forbidden-fallback checks.
2. **Hardware Catalog (`HardwareCatalog`, pure-CPU offline, called by `tilelang-harness roofline`)**
   - Provides device SKU enumeration, device peak specifications (compute engines, on-chip/off-chip memory hierarchy bandwidths and peak throughput), and conditional roofline evaluation.

Deep profiler analysis and source-line attribution are intentionally kept outside Core SPI and delivered via target-specific profiling skills (e.g., `targets/<name>/skills/`), avoiding fragile re-parsing of fast-evolving vendor profiler schemas inside Harness Core.

### 5.3 Hardware Backend Support Matrix

Because TileLang compiles for heterogeneous accelerators, this repository includes only real accelerator backend slots (core and abstraction conformance unit tests run on CPU-only CI using internal in-memory test fixtures under `tests/`, without shipping a synthetic CPU target):

| Backend Directory | Status | Role & Scope |
| --- | --- | --- |
| `targets/ascend` | **Active** | Fully integrated reference hardware pack encapsulating device runtime hooks, hardware peak catalog, micro-architecture knowledge cards, target profiling/authoring skills, and kernel examples |
| `targets/cuda` | **Placeholder** | Open community slot ready for hardware-verified contribution against the Hardware Abstraction Layer |
| `targets/rocm` | **Placeholder** | Open community slot ready for hardware-verified contribution against the Hardware Abstraction Layer |
| `targets/_template` | **Scaffold** | Standard new-backend scaffold and interface contract template (excluded from runtime discovery) |

---

## 6. Planned Evolution: Remote Multi-Environment Execution Transport (Optional MCP Boundary)

> **Status**: Confirmed architectural direction reserved as a **post-v1 extension**; defined here to lock boundaries cleanly without coupling the initial local workflow.

### 6.1 Topology Pain Points

Many kernel teams operate in a **"local Coding Agent + multiple remote accelerator hosts/containers"** topology. Driving remote builds and benchmarks via ad-hoc SSH shell strings leads to missed environment activation, multi-job device contention, orphaned processes on network drops, massive build/profiler logs overflowing context windows, and inconsistent source sync.

### 6.2 Bounded Transport Interface & Two Deployment Modes

The Remote-Environment MCP is strictly scoped as a **stateless, non-decision-making execution transport boundary** (it never takes over workflow planning and never replaces the native `bench` script running on the remote host), exposing four bounded primitives to a local agent:
- **Environment Discovery & Probe**: List registered remote environments and available device slots, activate the target toolchain, and verify runtime health;
- **Isolated Sync**: Incrementally synchronize controlled local files into a remote `<project>/<run-id>` working directory with digest verification;
- **Controlled Execution & Lifecycle**: Submit jobs (e.g., benchmark or profiler capture) under activated environments and device locks, with async status polling and clean process-tree teardown that releases locks;
- **Compact Result Fetch**: Return only structured evaluation summaries or remotely parsed paginated profile JSON back to the local agent while leaving multi-hundred-MB raw dumps on the remote host.

The same protocol supports two practical deployment topologies:
- **Mode A (Lightweight Local SSH Wrapper)**: A lightweight local MCP process wrapping existing SSH channels and remote directory locks, requiring **zero persistent daemons on remote hosts**—ideal for individuals and agile teams;
- **Mode B (Shared Cluster Persistent HTTP Service)**: A persistent Streamable HTTP MCP server on a cluster management node providing centralized multi-user environment registries, cross-job device queuing, and auditing for shared lab clusters.
