import json
import subprocess

import pytest

from tilelang_harness.autopilot import Invalid, Workspace, records


def test_project_lifecycle(tmp_path, module_cli):
    def cli(*args):
        return json.loads(module_cli("project", "--workspace", str(tmp_path), *args).stdout)

    created = cli("--project", "demo", "--owner", "one", "create", "--title", "Demo")
    assert created["status"] == "active"
    assert cli("list")["projects"] == [{"id": "demo", "owner": "one", "title": "Demo", "status": "active"}]
    ws = Workspace(tmp_path)
    assert ws.directory == tmp_path / ".tilelang-harness"
    base = ws.project("demo")
    with pytest.raises(Invalid, match="owner conflict"):
        ws.claim("demo", "two")
    checkpoint = {"schema": "operator-harness/project-checkpoint@1", "project_id": "demo", "summary": "handoff",
                  "previous_owner_stopped": True, "writers_stopped": True, "jobs": [], "unsettled_resources": [],
                  "open_runs": []}
    (base / "handoff.json").write_text(json.dumps(checkpoint))
    assert ws.claim("demo", "two", "one", "handoff.json")["owner"] == "two"
    source = tmp_path / "origin"
    source.mkdir()
    for args in (["init"], ["-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                            "commit", "--allow-empty", "-m", "fixture"]):
        subprocess.run(["git", *args], cwd=source, check=True, capture_output=True)
    repo = cli("--project", "demo", "--owner", "two", "add-repo", "--name", "code",
               "--source", str(source), "--revision", "HEAD")
    assert repo["state"] == "ready"
    (base / repo["path"] / "local-edit").write_text("keep")
    ws.begin_close("demo", "two", "frozen")
    snapshot = ws.finish_close("demo", "two", "handoff.json")["closed_snapshot"]["repositories"]["code"]
    assert snapshot["head"] == repo["base"] and "local-edit" in snapshot["untracked"]
    assert ws.list() == [] and ws.list(all_projects=True)[0]["status"] == "frozen"
    (base / "restore.json").write_text(json.dumps(dict(checkpoint, reviewed_changes=True)))
    assert ws.restore("demo", "two", "restore.json")["status"] == "active"
    assert (base / repo["path"] / "local-edit").read_text() == "keep"


def test_legacy_search_and_list(ledger, module_cli):
    root = ledger.store.root
    legacy = root / ".workspace"
    (legacy / "search").mkdir(parents=True)
    (legacy / "STATE.md").touch()
    tree = dict(ledger.store.load(), operator="legacy-example")
    (legacy / "search/tree.json").write_text(json.dumps(tree))
    listed = json.loads(module_cli("project", "--workspace", str(root), "list").stdout)
    assert listed["legacy_present"] and len(listed["projects"]) == 1
    args = ["search", "--workspace", str(root)]
    assert json.loads(module_cli(*args, "--legacy", "show").stdout)["operator"] == "legacy-example"
    assert json.loads(module_cli(*args, "--project", "demo", "show").stdout)["operator"] == "operator"


def test_metadata_is_bounded():
    doc = records.render("Task", {"run_id": "first"}, "- run_id: body\n")
    assert records.metadata(doc) == {"run_id": "first"}
    with pytest.raises(Invalid, match="duplicate"):
        records.metadata(doc.replace("- run_id: first", "- run_id: first\n- run_id: second"))
