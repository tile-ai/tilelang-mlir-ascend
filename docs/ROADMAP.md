# TileLang Harness Roadmap

TileLang Harness aims to give coding agents **fast, honest hardware feedback** and **reusable micro-architecture knowledge** across every backend supported by [TileLang](https://github.com/tile-ai/tilelang)—without heavy ceremony or vendor lock-in.

See also: [Architecture](architecture.md) · [Adding a Target](adding-a-target.md) · [Custom KB](custom-kb.md)

---

## Shipped Foundation

- **Evaluation and analysis**: Native Python bench with a frozen baseline, paired timing, on-demand profiler capture and run history. The npm CLI provides offline roofline, knowledge queries, and deferred best promotion.
- **Active Hardware Targets**:
  - `ascend` — Huawei Ascend NPU target pack (`targets/ascend/`) with runtime hooks, verified Ascend 950 roofline catalogs, target profiling/simulation skills, examples, and distilled micro-architecture cards.
- **Ultra-Thin Skills & Opt-In Autopilot**: Lean workflow skills (`tilelang-optimize`, `tilelang-distill`), multi-host `npx` installer (`codex`, `claude-code`, `antigravity`, `.agent`), and opt-in `tilelang-autopilot` (`--with-autopilot`) for multi-operator batch pipelines.
- **Pluggable Knowledge Base (`tilelang_harness.kb`)**: Built-in zero-dependency `local` Markdown store, custom `KnowledgeBackend` plugin loading (`pkg.mod:factory`, file path, or entry point), and clean `none` mode for external RAG/Wiki MCP servers.

---

## Near-Term Priorities

### 1. Community Target Onboarding (`cuda` & `rocm`)
Graduate `targets/cuda/` and `targets/rocm/` from `placeholder` to `active` via self-contained target packs:
- Verified hardware peak tables (compute throughput & memory bandwidth across common GPU SKUs).
- Accurate timing (`measure`), on-demand profiler capture (`ncu` / `rocprof`), target profiling skills, and roofline grounding.
- CPU-safe conformance tests (`tests/targets/test_target_conformance.py`).
- Contributions welcome in a single PR—see [Adding a Target](adding-a-target.md).

### 2. Static Pre-Compile Verifiers
Add fast, deterministic pre-compile static checks in the native bench so broken or infeasible schedules fail in milliseconds before invoking full backend compilation:
- On-chip buffer / shared-memory capacity checks across multi-buffering stages.
- Tile alignment, tail-mask coverage, and basic synchronization hazard checks.
- Target-extensible rule hooks so each backend can register hardware-specific static limits without bloating core.

### 3. `TileSight` Cost Model Hook
Introduce a lightweight, pluggable schedule cost-model hook alongside `roofline`:
- Estimate latency, memory traffic, and occupancy/pipeline efficiency for candidate schedules before on-device benchmarking.
- Prune clearly dominated tile shapes early during both interactive optimization (`tilelang-optimize`) and batch search (`tilelang-autopilot`).
- Keep the hook strictly optional and backend-extensible so targets without a trained model continue using analytical roofline bounds cleanly.

### 4. Custom RAG & Vector Knowledge Plugins
Expand the `tilelang_harness.kb` ecosystem beyond the built-in `local` Markdown scanner:
- Reference plugin templates for vector databases, hybrid BM25 + embedding retrieval, and team knowledge graphs implementing `KnowledgeBackend` ([Custom KB](custom-kb.md)).
- End-to-end MCP composition guides for pairing `TILELANG_HARNESS_KB_BACKEND=none` with external RAG or Wiki MCP servers.
- Optional schema validation utilities for teams curating large multi-target knowledge repositories.

---

## Medium-Term Exploration

### 5. Optional Standalone Single-Binary Engine
Investigate packaging the deterministic core core (CLI + manifest discovery, roofline math, history logging, and KB scanner) as an optional cross-platform single binary (Linux / macOS / Windows):
- Eliminates local Python setup friction for lightweight IDE and coding-agent environments while preserving full Python SPI extensibility.
- Keeps hardware catalogs, knowledge cards, and target packs externalized as plain files so updates take effect via `git pull` without binary rebuilds.

### 6. Offline Replay & Agent Evaluation Suites
Build reproducible, hardware-free replay suites across targets to evaluate skill clarity, context efficiency, first-pass contract compliance, and bottleneck attribution accuracy as new models and targets arrive.

---

## Contributing

- **Contribute a backend (`cuda`, `rocm`, or custom accelerator)**: [docs/adding-a-target.md](adding-a-target.md)
- **Build a custom RAG / vector KB plugin**: [docs/custom-kb.md](custom-kb.md)
- **Review core contracts & invariants**: [docs/architecture.md](architecture.md)
