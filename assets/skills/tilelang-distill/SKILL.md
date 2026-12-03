---
name: tilelang-distill
description: Optional post-optimization distillation of verified kernel patterns and falsified anti-patterns through the pluggable tilelang_harness.kb backend (local Markdown, custom RAG/vector store, or external MCP).
---

# TileLang Distill

Distill durable, reusable engineering knowledge after a verified optimization session so future runs avoid dead ends and start closer to roofline. Skip distillation for one-off shape tuning without a general mechanism.

## Pluggable Distillation Backends

Distill via `tilelang-harness kb --target <target> --distill <json-or-@file>`. Backend selection follows `--kb-backend` → `TILELANG_HARNESS_KB_BACKEND` → `local` (see `docs/custom-kb.md`):

- **`local` (default)**: Writes YAML-frontmatter Markdown cards to `output_dir` / `TILELANG_HARNESS_KB_DISTILL_DIR` / `./.tilelang-harness/<project>/kb-distilled/<target or core>/` (`--project` / `TILELANG_HARNESS_PROJECT`, default `_adhoc`) without mutating repo-tracked `knowledge/`. When upstreaming cards into the repository, use `knowledge/templates/` (`pattern-card.md`, `falsified-card.md`, `family-playbook.md`) under `knowledge/` (target-agnostic) or `targets/<target>/knowledge/` (hardware-specific).
- **Custom backend (`pkg.mod:factory` or `path/to/plugin.py:factory`)**: Calls `KnowledgeBackend.distill(entry, target=...)` to ingest directly into your RAG, vector DB, or team wiki.
- **`none`**: Built-in KB is disabled—write distilled entries directly to your external RAG/Wiki MCP server instead.

## Entry Schema & Quality Bar

Pass a JSON object with required `title` and `summary`, plus optional `kind` (`pattern` | `falsified` | `playbook` | `note`, default `note`), `body`, `tags`, `id`, and `output_dir`. Every distilled entry must:

1. **Explain the physical mechanism**: State the triggering roofline/profiler/counter signal, quantitative delta (memory traffic, stall cycles, MFU/BWU), and the exact boundary where it stops applying.
2. **Stay clean and portable**: Strip private machine paths, local hostnames, temporary run IDs, and unverified speculation.
3. **Preserve scope honesty**: Never put vendor-specific intrinsics or hardware assumptions into target-agnostic knowledge (`knowledge/`); keep them scoped to the target.

## Verification

1. For local drafts, set `TILELANG_HARNESS_KB_DIRS` to the directory containing the returned file and use its `extra/0/` card ID. Confirm retrieval through the active backend:
   ```bash
   tilelang-harness kb --target <target> --query "<keyword>"
   tilelang-harness kb --target <target> --read "<card_id>"
   ```
2. If upstreaming cards into repo-tracked `knowledge/` or `targets/<target>/knowledge/`, update `INDEX.md` (if present) and run `python3 -m pytest -q` before committing.
