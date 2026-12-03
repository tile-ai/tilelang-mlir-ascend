import importlib.metadata
import json
import os
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from tilelang_harness.cli import main
from tilelang_harness.core import run_kb
from tilelang_harness.kb import KnowledgeBackend, LocalMarkdownKB, default_knowledge_dir, resolve_kb_backend


ENTRY = {"title": 'Try: "layout"', "summary": "Measure the memory layout.", "body": "Two passes."}
DISABLED = {"backend": "none", "disabled": True, "paths": [], "items": [], "content": None}


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("KNOWLEDGE_DIR", "KB_DIRS", "KB_DISTILL_DIR", "KB_BACKEND", "PROJECT", "RUN", "HISTORY"):
        monkeypatch.delenv("TILELANG_HARNESS_" + key, raising=False)


def test_sources_and_search(tmp_path, monkeypatch):
    shared = tmp_path / "knowledge"
    shared.mkdir()
    (shared / "shared.md").write_text("---\ntitle: 'User''s note'\n---\n# Other\nCafé layout")
    target_root = tmp_path / "device"
    cards = target_root / "cards"
    cards.mkdir(parents=True)
    (cards / "vector.md").write_text("# Vector\nLayout info.")
    manifest = SimpleNamespace(name="device", root=target_root, knowledge_dir="cards")
    extra = tmp_path / "more"
    extra.mkdir()
    (extra / "fallback.md").write_text("no heading")
    (extra / "skip.txt").write_text("skip")
    monkeypatch.setenv("TILELANG_HARNESS_KB_DIRS", os.pathsep.join(["", str(extra), "", str(cards), ""]))
    kb = LocalMarkdownKB(target_manifest=manifest, repo_root=tmp_path)
    assert isinstance(kb, KnowledgeBackend) and kb.name == "local"
    assert kb.search() == [
        {"id": "core/shared.md", "title": "User's note", "source": "core"},
        {"id": "device/vector.md", "title": "Vector", "source": "device"},
        {"id": "extra/0/fallback.md", "title": "fallback", "source": "extra/0"},
        {"id": "extra/1/vector.md", "title": "Vector", "source": "extra/1"},
    ]
    assert kb.search("  CORE  café   LAYOUT") == kb.search(limit=1)
    assert kb.search(limit=0) == []
    assert LocalMarkdownKB(extra_dirs=[], repo_root=tmp_path).search() == kb.search(limit=1)
    for row in kb.search():
        assert kb.read(row["id"])
    assert default_knowledge_dir(tmp_path) == shared
    monkeypatch.setenv("TILELANG_HARNESS_KNOWLEDGE_DIR", "more")
    assert default_knowledge_dir(tmp_path) == extra


@pytest.mark.parametrize("limit", [-1, True, "2", 1.2])
def test_invalid_limit(limit):
    with pytest.raises(ValueError, match="limit"):
        LocalMarkdownKB().search(limit=limit)


@pytest.mark.parametrize("card_id", ["../private", "x/../private", "/private", "C:private", "a\\b", "a\0b", ""])
def test_paths_rejected(tmp_path, card_id):
    kb = LocalMarkdownKB(repo_root=tmp_path)
    with pytest.raises(ValueError):
        kb.read(card_id)
    with pytest.raises(ValueError):
        kb.distill(dict(ENTRY, id=card_id))
    with pytest.raises(ValueError):
        LocalMarkdownKB(target_manifest=SimpleNamespace(root=tmp_path, knowledge_dir=card_id, name="dev"))
    assert not list(tmp_path.iterdir())


def test_symlink_boundaries(tmp_path):
    shared = tmp_path / "knowledge"
    shared.mkdir()
    internal = shared / "card.md"
    internal.write_text("ok")
    outside = tmp_path / "private.md"
    outside.write_text("private")
    (shared / "external.md").symlink_to(outside)
    (shared / "alias.md").symlink_to(internal)
    (shared / "broken.md").symlink_to(tmp_path / "missing")
    (shared / "directory.md").mkdir()
    kb = LocalMarkdownKB(repo_root=tmp_path)
    assert [item["id"] for item in kb.search()] == ["core/alias.md", "core/card.md"]
    assert kb.read("core/alias.md") == "ok"
    for key in ("external.md", "broken.md", "directory.md", "missing.md", "./card.md"):
        with pytest.raises(ValueError, match="knowledge card not found"):
            kb.read("core/" + key)
    with pytest.raises(ValueError, match="escapes"):
        kb.distill(dict(ENTRY, output_dir=shared, id="external"))
    assert outside.read_text() == "private"
    (shared / "escape").symlink_to(tmp_path, target_is_directory=True)
    for root in (shared, None):
        with pytest.raises(ValueError):
            LocalMarkdownKB(target_manifest=SimpleNamespace(root=root, knowledge_dir="escape", name="dev"))


@pytest.mark.parametrize("change", [
    {"title": " "}, {"summary": None}, {"kind": []}, {"kind": "bad"}, {"body": None},
    {"tags": "tag"}, {"tags": ["ok", " "]}, {"tags": [2]}, {"id": "."}, {"output_dir": 10},
])
def test_invalid_entry(tmp_path, change):
    with pytest.raises((ValueError, TypeError)):
        LocalMarkdownKB().distill(dict(ENTRY, **change))
    assert not list(tmp_path.iterdir())


def test_distill_destinations_and_round_trip(tmp_path, monkeypatch):
    manifest = SimpleNamespace(name="dev", knowledge_dir=None)
    kb = LocalMarkdownKB(target_manifest=manifest, repo_root=tmp_path)
    monkeypatch.setenv("TILELANG_HARNESS_PROJECT", "demo")
    with pytest.raises(ValueError):
        kb.distill([])
    with pytest.raises(ValueError, match="target"):
        kb.distill(ENTRY, target="../invalid")
    result = kb.distill(MappingProxyType(dict(ENTRY, tags=("io", 'a: "b"'))))
    default_dest = tmp_path / ".tilelang-harness/demo/kb-distilled/dev"
    path = default_dest / "try-layout.md"
    assert result == {"written": True, "id": path.name, "path": str(path)}
    text = path.read_text()
    assert '\n# Try: "layout"\n\nMeasure the memory layout.\n\nTwo passes.\n' in text
    assert 'kind: "note"' in text and 'tags: ' + json.dumps(["io", 'a: "b"']) in text
    monkeypatch.setenv("TILELANG_HARNESS_KB_DIRS", str(default_dest))
    reader = LocalMarkdownKB(repo_root=tmp_path)
    card, = reader.search()
    assert card["title"] == ENTRY["title"] and reader.read(card["id"]) == text

    monkeypatch.setenv("TILELANG_HARNESS_KB_DISTILL_DIR", "override")
    entry = dict(ENTRY, id="nested/custom.md", kind="playbook")
    assert kb.distill(entry)["path"] == str(tmp_path / "override/nested/custom.md")
    assert kb.distill(dict(entry, output_dir=tmp_path / "explicit"))["path"] == str(tmp_path / "explicit/nested/custom.md")
    monkeypatch.setenv("TILELANG_HARNESS_KB_DISTILL_DIR", "knowledge")
    with pytest.raises(ValueError, match="output_dir"):
        kb.distill(entry)
    assert not (tmp_path / "knowledge").exists()
    assert Path(kb.distill(dict(entry, output_dir="knowledge"))["path"]).is_file()


def test_default_scope_and_explicit_project(tmp_path):
    kb = LocalMarkdownKB(project="mine", repo_root=tmp_path)
    for target in (None, "cpu"):
        path = Path(kb.distill(ENTRY, target=target)["path"])
        assert path.parent == tmp_path / ".tilelang-harness/mine/kb-distilled" / (target or "core")


PLUGIN = """
from tilelang_harness.kb import LocalMarkdownKB

class Factory:
    @staticmethod
    def build(*, project, **kwargs):
        kb = LocalMarkdownKB()
        kb.name = project
        kb.options = kwargs
        return kb
"""


def test_backend_resolution(tmp_path, monkeypatch):
    assert isinstance(resolve_kb_backend(), LocalMarkdownKB)
    monkeypatch.setenv("TILELANG_HARNESS_KB_BACKEND", "none")
    assert resolve_kb_backend() is None
    assert isinstance(resolve_kb_backend("local"), KnowledgeBackend)
    for spec in ("", "   ", ":", "unknown-kb"):
        with pytest.raises(ValueError):
            resolve_kb_backend(spec)

    repo = tmp_path / "repo"
    repo.mkdir()
    path = repo / "example_plugin.py"
    path.write_text(PLUGIN)
    monkeypatch.syspath_prepend(str(repo))
    manifest = object()
    for source in ("example_plugin", "example_plugin.py", str(path)):
        kb = resolve_kb_backend(source + ":Factory.build", repo_root=repo, target_manifest=manifest, project="mine")
        assert kb.name == "mine" and kb.options == {"target_manifest": manifest, "repo_root": repo}
    (tmp_path / path.name).write_text(PLUGIN.replace("kb.name = project", "kb.name = 'cwd'"))
    assert resolve_kb_backend("example_plugin.py:Factory.build", repo_root=repo).name == "cwd"


def test_entry_points_and_factory_signatures(tmp_path, monkeypatch):
    received = {}

    def keyword_factory(**kwargs):
        received.update(kwargs)
        return LocalMarkdownKB()

    def named_factory(*, repo_root):
        assert repo_root == tmp_path
        return LocalMarkdownKB()

    factories = {"all": keyword_factory, "named": named_factory, "zero": lambda: LocalMarkdownKB(),
                 "broken": lambda: object(), "blank": lambda: SimpleNamespace(
                     name=" ", search=lambda: [], read=lambda: "", distill=lambda: {})}

    def entry_points(*, group):
        assert group == "tilelang_harness.kb_backends"
        return [SimpleNamespace(name=k, load=lambda f=f: f) for k, f in factories.items()]

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)
    for spec in ("all", "named", "zero"):
        assert isinstance(resolve_kb_backend(spec, repo_root=tmp_path, project="x"), KnowledgeBackend)
    assert received == {"target_manifest": None, "repo_root": tmp_path}
    for spec in ("broken", "blank"):
        with pytest.raises(TypeError, match="KnowledgeBackend"):
            resolve_kb_backend(spec)


def test_operation_backend_modes(tmp_path):
    def kb(**kwargs):
        return run_kb(None, history=None, **kwargs)

    assert kb(kb_backend="none")["result"] == DISABLED
    for args in (dict(read="core/X.md"), dict(distill=ENTRY)):
        assert kb(kb_backend="none", **args)["error"] == "knowledge backend is disabled (none)"
    assert kb(distill=[], read="x")["error"] == "distill and read are mutually exclusive"
    assert kb(distill=[])["error"] == "distill must be an object"
    entry = dict(ENTRY, output_dir=tmp_path / "out")
    report = run_kb(None, distill=entry, history=tmp_path / "history")
    assert report["result"]["distilled"]["written"]
    assert json.loads((tmp_path / "history").read_text())["arguments"]["distill"]["output_dir"] == str(tmp_path / "out")


def test_cli_distill_and_retrieve(tmp_path, monkeypatch, capsys):
    args = ["kb", "--project", "demo", "--run", "trial"]

    def cli(*flags, status=0):
        assert main([*args, *flags]) == status
        capture = capsys.readouterr()
        assert len(capture.out.splitlines()) == 1 and not capture.err
        return json.loads(capture.out)

    path = tmp_path / "entry.json"
    path.write_text(json.dumps(ENTRY))
    for raw in (json.dumps(ENTRY), "@" + str(path)):
        report = cli("--distill", raw, "--kb-backend", "local")["result"]
        assert report["backend"] == "local" and report["distilled"]["written"]
    dest = tmp_path / ".tilelang-harness/demo/kb-distilled/core"
    assert Path(report["distilled"]["path"]).parent == dest
    monkeypatch.setenv("TILELANG_HARNESS_KB_DIRS", str(dest))
    card_id = "extra/0/" + report["distilled"]["id"]
    report = cli("--query", "extra/0", "--limit", "0", "--read", card_id)["result"]
    assert report["paths"] == report["items"] == [] and ENTRY["summary"] in report["content"]
    assert cli("--kb-backend", "none")["result"] == DISABLED
    assert "mutually exclusive" in cli("--read", card_id, "--distill", "{}", status=1)["error"]
    history = tmp_path / ".tilelang-harness/demo/runs/trial/history.jsonl"
    assert len(history.read_text().splitlines()) == 5
    for raw in ("@missing", "{", "[]"):
        error = cli("--distill", raw, status=1)
        assert error == dict(operation="kb", target=None, ok=False, result=None, error=error["error"])
        assert error["error"] and "history" not in error["error"]
