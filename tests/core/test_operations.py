import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tilelang_harness.cli import main
from tilelang_harness.core import operations as ops
from tilelang_harness.core import (DEFAULT_PROJECT, HISTORY_SCHEMA, RUNTIME_DIR, append_history,
                                  dumps_json, resolve_history_path, resolve_project, resolve_run, validate_slug)


def test_strict_encoding():
    data = {"é": (float("nan"), [float("inf"), -float("inf"), 1.5, False, 7])}
    assert dumps_json(data) == '{"é": [null, [null, null, 1.5, false, 7]]}'


def test_append_only_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TILELANG_HARNESS_HISTORY", raising=False)
    monkeypatch.delenv("TILELANG_HARNESS_PROJECT", raising=False)
    monkeypatch.delenv("TILELANG_HARNESS_RUN", raising=False)
    path = resolve_history_path()
    assert resolve_project() == DEFAULT_PROJECT == "_adhoc"
    assert RUNTIME_DIR == ".tilelang-harness"
    assert re.fullmatch(rf"\d{{8}}T\d{{6}}Z-p{os.getpid()}", resolve_run())
    assert path == Path(RUNTIME_DIR, "_adhoc", "runs", resolve_run(), "history.jsonl")
    assert not path.parent.exists()
    path.parent.mkdir(parents=True)
    path.write_bytes(b'{"prior": true}\n')
    first = ops.run_kb(None, kb_backend="none")
    prior = path.read_bytes()
    assert prior.startswith(b'{"prior": true}\n')
    failure = ops.run_kb("missing")
    assert failure["error"] and failure["result"] is None
    assert path.read_bytes().startswith(prior)
    _, a, b = [json.loads(line) for line in path.read_text().splitlines()]
    for record, response in [(a, first), (b, failure)]:
        assert record.keys() == {"schema", "arguments", "response", "timestamp"}
        assert record["schema"] == HISTORY_SCHEMA == "tilelang-harness/history@1"
        stamp = record["timestamp"]
        assert stamp.endswith("Z")
        assert datetime.fromisoformat(stamp[:-1] + "+00:00").utcoffset() == timedelta()
        assert record["response"] == response
    assert a["arguments"] == {"target": None, "kb_backend": "none"}
    assert b["arguments"] == {"target": "missing"}
    assert not Path("history.jsonl").exists()
    with pytest.raises(OSError):
        ops.run_kb(None, kb_backend="none", history=tmp_path)


def test_history_project_and_run_precedence(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TILELANG_HARNESS_HISTORY", raising=False)
    monkeypatch.setenv("TILELANG_HARNESS_PROJECT", "from-env")
    monkeypatch.setenv("TILELANG_HARNESS_RUN", "run.1")
    for project, run, subpath in [(None, None, "from-env/runs/run.1"), ("other", None, "other/runs/run.1"),
                                  ("other", "run_2", "other/runs/run_2")]:
        path = append_history({}, {}, project=project, run=run)
        assert path == Path(RUNTIME_DIR, subpath, "history.jsonl")
        assert len(path.read_text().splitlines()) == 1
    monkeypatch.setenv("TILELANG_HARNESS_HISTORY", "")
    monkeypatch.setenv("TILELANG_HARNESS_RUN", "../escape")
    report = ops.run_kb(None, kb_backend="none")
    assert not report["ok"] and "invalid run" in report["error"]
    assert resolve_history_path(None) is None
    assert resolve_history_path("explicit") == Path("explicit")


@pytest.mark.parametrize("value", ["", "../x", "ab..cd", "a/b", ".dot", "-first", "a"*65, "a\n", True, 1])
def test_invalid_slug(value):
    with pytest.raises(ValueError, match="invalid slug"):
        validate_slug(value)


@pytest.fixture
def knowledge(tmp_path, monkeypatch):
    core = tmp_path / "shared"
    core.mkdir()
    (core / "Intro.md").write_text("Café layout", encoding="utf-8")
    target = tmp_path / "targets" / "example"
    cards = target / "cards" / "nested"
    cards.mkdir(parents=True)
    (cards / "layout.md").write_text("Vector\nloads", encoding="utf-8")
    (cards / "trace.txt").write_text("ignore")
    manifest = dict(schema="tilelang-harness/target@1", name="example", display_name="Example",
                    status="active", adapter="adapter.py:create", knowledge_dir="cards")
    (target / "target.json").write_text(json.dumps(manifest))
    (target / "adapter.py").write_text("raise AssertionError('adapter executed')")
    monkeypatch.setenv("TILELANG_HARNESS_TARGETS_DIR", str(target.parent))
    monkeypatch.setenv("TILELANG_HARNESS_KNOWLEDGE_DIR", str(core))
    (tmp_path / "private.md").write_text("private")
    (cards / "escape.md").symlink_to(tmp_path / "private.md")
    return target


def test_kb_cards(knowledge, tmp_path):
    def kb(**kwargs):
        return ops.run_kb("example", history=None, **kwargs)["result"]

    cards = ["core/Intro.md", "example/nested/layout.md"]
    assert kb() == {"backend": "local", "paths": cards, "content": None, "items": [
        {"id": cards[0], "source": "core", "title": "Intro"},
        {"id": cards[1], "source": "example", "title": "layout"},
    ]}
    assert kb(query="  INTRO  café")["paths"] == cards[:1]
    assert kb(query="layOUT vEc")["paths"] == cards[1:]
    assert kb(read=cards[1])["content"] == "Vector\nloads"
    assert kb(query="private")["paths"] == []
    log = tmp_path / "history"
    ops.run_kb("example", history=log, core_knowledge_dir=tmp_path / "absent",
               targets_dir=knowledge.parent)
    record = json.loads(log.read_text())
    assert record["arguments"] == {"target": "example"}
    assert record["response"]["result"]["paths"] == cards[1:]


@pytest.mark.parametrize("read", ["../private.md", "example/../core/Intro.md", "/etc/card.md",
                                  "C:/card.md", "core\\Intro.md", "core/a\0b.md",
                                  "example/nested/escape.md", "core/missing.md"])
def test_invalid_card(knowledge, read):
    report = ops.run_kb("example", read=read, history=None)
    assert report["ok"] is False and report["result"] is None and report["error"]


def test_kb_cli_flags(knowledge, capsys):
    args = ["kb", "--target", "example", "--no-history"]
    assert main(args + ["--query", "iNTrO layout", "--read", "core/Intro.md"]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == {
        "backend": "local", "paths": ["core/Intro.md"], "content": "Café layout",
        "items": [{"id": "core/Intro.md", "source": "core", "title": "Intro"}],
    }
    assert main(args + ["--read", "../private.md"]) == 1
    assert json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("directory", ["cards/../cards", "escape", "/outside"])
def test_invalid_manifest_directory(knowledge, directory):
    (knowledge / "escape").symlink_to(knowledge.parent, target_is_directory=True)
    path = knowledge / "target.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "knowledge_dir": directory}))
    assert ops.run_kb("example", history=None)["error"]
