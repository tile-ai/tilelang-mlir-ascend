# Pluggable Knowledge Base (`tilelang_harness.kb`)

Knowledge retrieval and distillation in TileLang Harness are decoupled from storage behind a minimal `KnowledgeBackend` protocol (`python/tilelang_harness/kb/protocol.py`). You are never locked into built-in Markdown files: keep the zero-dependency `local` backend, plug in your own RAG / vector DB / team wiki in ~20 lines of Python, or disable the built-in KB (`none`) when your agent already uses an external RAG/Wiki MCP server.

See also: [Architecture](architecture.md) · [Adding a Target](adding-a-target.md) · [Roadmap](ROADMAP.md)

## Backend Selection Precedence

Every `tilelang-harness kb` CLI call resolves its backend in this order:

1. Explicit flag / argument: `--kb-backend SPEC`
2. Environment variable: `TILELANG_HARNESS_KB_BACKEND`
3. Default: `local`

---

## 1. Default `local` Markdown Backend

`LocalMarkdownKB` ships with zero third-party dependencies and requires no server:

- **Retrieval (`search` / `read`)** scans:
  - Shared target-agnostic cards in `knowledge/` (namespaced `core/...`)
  - Active target cards in `targets/<target>/<knowledge_dir>/` (namespaced `<target>/...`, without executing target adapter code)
  - Optional extra directories from `TILELANG_HARNESS_KB_DIRS` (OS path-separator / `:`-separated, namespaced `extra/<idx>/...`)
- **Distillation (`distill`)** writes a YAML-frontmatter Markdown card to `entry["output_dir"]`, then `TILELANG_HARNESS_KB_DISTILL_DIR`, or finally `./.tilelang-harness/<project>/kb-distilled/<target or core>/` (where `<project>` comes from `--project` / `TILELANG_HARNESS_PROJECT`, default `_adhoc`). Repo-tracked `knowledge/` is never mutated unless `output_dir` explicitly points there.

```bash
# Search and read cards
tilelang-harness kb --query "roofline" --limit 10
tilelang-harness kb --read "core/foundations/eval-invariants.md"

# Include extra local note directories during search/read
TILELANG_HARNESS_KB_DIRS="/path/to/team-notes:/path/to/lab-kb" \
  tilelang-harness kb --query "tiling"

# Distill a verified pattern (inline JSON or @file.json)
tilelang-harness kb --distill \
  '{"title":"Align tile to cache line","kind":"pattern","summary":"Eliminates split loads on non-aligned tails.","tags":["tiling","memory"]}'
tilelang-harness kb --distill @card.json
```

**Distill entry fields**: `title` (required, non-empty string), `summary` (required, non-empty string), optional `kind` (`"pattern" | "falsified" | "playbook" | "note"`, default `"note"`), `body`, `tags`, `id`, and `output_dir`. The `local` backend returns `{"written": true, "id": "...", "path": "..."}`.

---

## 2. Plug In a Custom RAG / Vector DB / Wiki Backend

Implement the `KnowledgeBackend` protocol (`python/tilelang_harness/kb/protocol.py`):

```python
from typing import Any, Protocol, runtime_checkable

@runtime_checkable
class KnowledgeBackend(Protocol):
    name: str
    def search(self, query: str = "", *, target: str | None = None, limit: int = 20) -> list[dict[str, Any]]: ...
    def read(self, card_id: str, *, target: str | None = None) -> str: ...
    def distill(self, entry: dict[str, Any], *, target: str | None = None) -> dict[str, Any]: ...
```

Drop a thin adapter (e.g., `my_rag.py`) anywhere on `PYTHONPATH` or reference it by file path:

```python
# my_rag.py
from typing import Any

class MyRagKB:
    name = "my-rag"

    def __init__(self, client: Any) -> None:
        self._client = client

    def search(self, query: str = "", *, target: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        hits = self._client.query(text=query, filters={"target": target}, top_k=limit)
        return [{"id": h["id"], "source": self.name, "title": h["title"]} for h in hits]

    def read(self, card_id: str, *, target: str | None = None) -> str:
        return self._client.fetch_document(card_id, target=target)

    def distill(self, entry: dict[str, Any], *, target: str | None = None) -> dict[str, Any]:
        doc_id = self._client.upsert(entry, target=target)
        return {"written": True, "id": doc_id}

def create_kb(*, target_manifest=None, repo_root=None) -> MyRagKB:
    return MyRagKB(connect_vector_client())
```

> Your factory may accept zero arguments `create_kb()` or optional `target_manifest` / `repo_root` keyword arguments—the registry inspects the signature automatically and validates `isinstance(backend, KnowledgeBackend)`.

Activate your backend in any of three ways:

```bash
# 1. Environment variable (module:factory or path/to/file.py:factory)
export TILELANG_HARNESS_KB_BACKEND="my_rag:create_kb"
tilelang-harness kb --query "flash attention tiling"

# 2. Per-call CLI flag
tilelang-harness kb --kb-backend ./plugins/my_rag.py:create_kb --query "roofline"
```

```toml
# 3. Packaged Python entry point (pyproject.toml) -> select with --kb-backend my-rag
[project.entry-points."tilelang_harness.kb_backends"]
my-rag = "my_rag:create_kb"
```

---

## 3. Disable Built-In KB (`none`) for External RAG / Wiki MCP Servers

If your agent already connects to a dedicated RAG, vector-search, or team-wiki MCP server, disable the built-in KB cleanly so there is only one source of truth:

```bash
export TILELANG_HARNESS_KB_BACKEND=none
# or per call:
tilelang-harness kb --kb-backend none --query "roofline"
```

When disabled (`none`):
- Retrieval calls (`search` / listing) return `ok: true` with `{"backend": "none", "disabled": true, "paths": [], "items": [], "content": null}`.
- `--read` and `--distill` fail cleanly with `ok: false` and `error: "knowledge backend is disabled (none)"`.

---

## CLI Reference

| CLI Flag (`tilelang-harness kb ...`) | Notes |
| --- | --- |
| `--target NAME` | Optional active target. Omit to query shared knowledge. |
| `--query TEXT` | Filter/search query string |
| `--read CARD_ID` | Fetch full content of one card (mutually exclusive with `distill`) |
| `--distill JSON_OR_@FILE` | Distill a new entry into the active backend (mutually exclusive with `read`) |
| `--kb-backend SPEC` | `local`, `none`, `pkg.mod:factory`, `path/to/plugin.py:factory`, or entry-point name |
| `--limit N` | Maximum search results returned (default `20`) |
| `--project SLUG` | Runtime project namespace under `.tilelang-harness/<project>/` (env `TILELANG_HARNESS_PROJECT`, default `_adhoc`) |
| `--run SLUG` | Per-run directory under `.tilelang-harness/<project>/runs/<run-id>/` (env `TILELANG_HARNESS_RUN`, default per-process ID) |

**Canonical result envelopes**:
- Retrieval: `{"backend": "<name>", "paths": ["<id>", ...], "items": [{"id", "source", "title"}, ...], "content": "<text>" | null}`
- Distillation: `{"backend": "<name>", "distilled": {...}}`
