# TileLang Harness Contributor & Agent Guide

Rules for developing [`tile-ai/tilelang-harness`](https://github.com/tile-ai/tilelang-harness).

## Architecture Boundaries

The npm command `tilelang-harness` manages skills and dispatches the offline `kb`, `roofline` and `promote` operations. The Python core uses the standard library. Native operator scripts and pytest import `tilelang_harness.bench` for evaluation. See [the architecture](docs/architecture.md).

Hardware packs implement independent runtime and hardware catalog roles. Keep the core independent of optional Autopilot orchestration. Install Autopilot with `--with-autopilot`. Keep the shared workflow skills concise and backend agnostic.

## Zero-Vendor-Leakage & Target Isolation

- `python/tilelang_harness/` and shared `knowledge/` MUST contain **zero** vendor SDK imports, hardware peak tables, or vendor-specific assumptions.
- All backend adapters, hardware catalogs, target skills, examples, and micro-architecture cards live inside `targets/<name>/` and are discovered declaratively via `targets/<name>/target.json`.
- Target adapters MUST lazy-import vendor SDKs inside methods so discovery and CPU-only CI always succeed.
- Keep unverified targets as `"status": "placeholder"` (`targets/cuda/`, `targets/rocm/`)—never ship speculative adapters or unverified hardware peaks.

## Runtime Root & Repository Hygiene

- Runtime logs, distilled knowledge cards, and autopilot state live lazily under `.tilelang-harness/<project>/` (`--project` defaults to `_adhoc`; runs isolate under `runs/<run-id>/history.jsonl`). Never require upfront `project.json` ceremony for standard evaluation.
- Never commit private machine paths, local workspace records, or hardcoded external repository commits. External dependency versions belong to user runtime environments.
- Keep `docs/` focused on four user-facing specs: [architecture.md](docs/architecture.md), [adding-a-target.md](docs/adding-a-target.md), [custom-kb.md](docs/custom-kb.md), and [ROADMAP.md](docs/ROADMAP.md).

## Verification Gate

Run the full Node + Python test suite before committing:

```bash
npm test && python3 -m pytest -q
```
