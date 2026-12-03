"""Filesystem-backed Markdown knowledge cards."""

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile

_REPO_ROOT = Path(__file__).resolve().parents[3]


def default_knowledge_dir(repo_root: Path | None = None) -> Path:
    override = os.environ.get("TILELANG_HARNESS_KNOWLEDGE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path(repo_root or _REPO_ROOT).resolve() / "knowledge"


def _relative(value):
    if (not isinstance(value, str) or not value or "\\" in value or "\x00" in value
            or Path(value).is_absolute() or PureWindowsPath(value).anchor or ".." in Path(value).parts):
        raise ValueError(f"invalid relative knowledge path: {value!r}")
    return Path(value)


def _title(body, fallback):
    lines = body.splitlines()
    if lines and lines[0] == "---" and "---" in lines[1:]:
        for line in lines[1:lines.index("---", 1)]:
            key, sep, value = line.partition(":")
            value = value.strip()
            if sep and key == "title" and value:
                if value.startswith('"'):
                    try:
                        return json.loads(value)
                    except ValueError:
                        pass
                if value.startswith("'") and value.endswith("'"):
                    return value[1:-1].replace("''", "'")
                return value
    return next((line[2:].strip() for line in lines if line.startswith("# ")), fallback)


def _text(value):
    return isinstance(value, str) and bool(value.strip())


class LocalMarkdownKB:
    name: str = "local"

    def __init__(self, *, target_manifest=None, repo_root: Path | None = None,
                 core_knowledge_dir: Path | None = None, extra_dirs=None, project: str | None = None):
        self._project = project
        self._target = target_manifest.name if target_manifest else "core"
        self._repo_cards = (Path(repo_root or _REPO_ROOT) / "knowledge").resolve()
        self._roots = [("core", Path(core_knowledge_dir or default_knowledge_dir(repo_root)).resolve())]
        if target_manifest and target_manifest.knowledge_dir is not None:
            if target_manifest.root is None:
                raise ValueError("target knowledge_dir requires a manifest root")
            root = target_manifest.root.resolve()
            directory = (root / _relative(target_manifest.knowledge_dir)).resolve()
            if not directory.is_relative_to(root):
                raise ValueError("knowledge_dir escapes the target root")
            self._roots.append((self._target, directory))
        if extra_dirs is None:
            extra_dirs = filter(None, os.environ.get("TILELANG_HARNESS_KB_DIRS", "").split(os.pathsep))
        self._roots.extend((f"extra/{i}", Path(d).expanduser().resolve()) for i, d in enumerate(extra_dirs))

    def search(self, query="", *, target=None, limit=20):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        tokens = query.casefold().split()
        items = []
        for prefix, root in self._roots:
            for card in root.rglob("*.md"):
                if not card.is_file() or not card.resolve().is_relative_to(root):
                    continue
                card_id = f"{prefix}/{card.relative_to(root).as_posix()}"
                if "\\" in card_id:
                    continue
                body = card.read_text(encoding="utf-8")
                searchable = f"{card_id}\n{body}".casefold()
                if all(token in searchable for token in tokens):
                    items.append({"id": card_id, "source": prefix, "title": _title(body, card.stem)})
        return sorted(items, key=lambda item: item["id"])[:limit]

    def read(self, card_id, *, target=None):
        relative = _relative(card_id)
        if card_id.endswith(".md") and relative.as_posix() == card_id:
            for prefix, root in self._roots:
                if relative.is_relative_to(prefix):
                    card = root / relative.relative_to(prefix)
                    if card.is_file() and card.resolve().is_relative_to(root):
                        return card.read_text(encoding="utf-8")
        raise ValueError(f"knowledge card not found: {card_id!r}")

    def distill(self, entry, *, target=None):
        from tilelang_harness.core.history import RUNTIME_DIR, resolve_project, validate_slug

        if not isinstance(entry, Mapping):
            raise ValueError("distill must be an object")
        title, summary = entry.get("title"), entry.get("summary")
        if not _text(title) or not _text(summary):
            raise ValueError("title and summary must be non-empty strings")
        kind, body, tags = entry.get("kind", "note"), entry.get("body", ""), entry.get("tags", ())
        if kind not in ("pattern", "falsified", "playbook", "note") or not isinstance(body, str):
            raise ValueError("invalid card kind or body")
        if not isinstance(tags, (list, tuple)) or not all(_text(tag) for tag in tags):
            raise ValueError("tags must be a sequence of non-empty strings")
        slug = re.sub(r"[^\w]+", "-", title.lower()).strip("-") or "note"
        rel = _relative(entry.get("id", slug))
        if not rel.name:
            raise ValueError("card id must include a filename")
        card_id = rel.as_posix() if rel.name.endswith(".md") else rel.as_posix() + ".md"

        explicit_output = entry.get("output_dir") is not None
        if explicit_output:
            output_dir = entry["output_dir"]
            if isinstance(output_dir, str) and not output_dir.strip():
                raise ValueError("output_dir must be a non-empty path")
            dest = Path(output_dir).expanduser()
        elif override := os.environ.get("TILELANG_HARNESS_KB_DISTILL_DIR", "").strip():
            dest = Path(override).expanduser()
        else:
            scope = validate_slug(self._target if target is None else target, "target")
            dest = Path.cwd().resolve() / RUNTIME_DIR / resolve_project(self._project) / "kb-distilled" / scope
            if dest.resolve() != dest:
                raise ValueError("default distillation directory must not traverse symlinks")
        dest = dest.resolve()
        path = (dest / card_id).resolve()
        if not path.is_relative_to(dest):
            raise ValueError("card path escapes output directory")
        if path.is_relative_to(self._repo_cards) and not (explicit_output and dest.is_relative_to(self._repo_cards)):
            raise ValueError("writing repository knowledge requires an explicit output_dir")

        fields = {"id": card_id, "title": title.strip(), "kind": kind, "tags": tags}
        header = "\n".join(f"{key}: {json.dumps(value, ensure_ascii=False)}" for key, value in fields.items())
        content = f"---\n{header}\n---\n\n# {title.strip()}\n\n{summary.strip()}\n"
        if body.strip():
            content += f"\n{body.strip()}\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(content)
                stream.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        return {"written": True, "id": card_id, "path": str(path)}
