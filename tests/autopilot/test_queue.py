import json

import pytest

from tilelang_harness.autopilot import Invalid, scheduler


def enqueue(ledger, key, **fields):
    spec = dict(stage="analysis", operation="analyze", search_node_id="N0", candidate_id="C0", reason=key)
    return ledger.apply("enqueue", id=key, spec={**spec, **fields})


def admit(ledger, key):
    task = ledger.md(f"runs/{key}/TASK.md", contract="operator-harness/node-task@4", run_id=key,
                     node="analysis", search_node_id="N0", queue_item_id=key, operation="analyze")
    return ledger.apply("queue-admit", id=key, revision=1, run_id=key, request_id="dispatch-" + key,
                        task=task, reason="ready")


def test_dependencies_and_leases(ledger, module_cli):
    root = ledger.store.root
    ledger.apply("queue-enable", authority=ledger.authority, max_parallel=2)

    def states():
        return {row["id"]: row["state"] for row in scheduler.view(ledger.store, ledger.store.load())["items"]}

    def space(name):
        return [{"domain": "local", "path": ".tilelang-harness/demo/builds/" + name}]

    enqueue(ledger, "first", workspaces=space("shared"))
    enqueue(ledger, "overlap", workspaces=space("shared/child"))
    for condition in ("accepted", "settled"):
        enqueue(ledger, condition, requires=[{"queue_item_id": "first", "condition": condition}])
    assert states() == {"first": "ready", "overlap": "ready", "accepted": "blocked", "settled": "blocked"}
    admit(ledger, "first")
    with pytest.raises(Invalid, match="held"):
        admit(ledger, "overlap")
    result = ledger.md("runs/first/RESULT.md", contract="operator-harness/node-result@4", run_id="first",
                       node="analysis", search_node_id="N0", queue_item_id="first", status="completed")
    ledger.apply("accept", id="first", result=result)
    assert states() == {"first": "accepted", "overlap": "blocked", "accepted": "ready", "settled": "ready"}
    admit(ledger, "accepted")
    with pytest.raises(Invalid, match="parallel slots"):
        admit(ledger, "settled")
    lease = ledger.store.load()["scheduling"]["leases"]["first"]
    release = ledger.json("release.json", {
        "schema": "operator-harness/workspace-release@1", "project_id": "demo", "run_id": "first",
        "generation": lease["generation"], "writers_stopped": True, "jobs": [], "unsettled_resources": [],
        "evidence": [ledger.store.reference(ledger.authority)]})
    ledger.apply("release-workspace", id="first", generation=lease["generation"], evidence=release)
    admit(ledger, "overlap")
    view = json.loads(module_cli("search", "--workspace", str(root), "--project", "demo", "ready").stdout)
    assert view["enabled"] and set(view["held_workspaces"]) == {"overlap", "accepted"}


def test_cancelled_dependency_only_unblocks_settled(ledger):
    ledger.apply("queue-enable", authority=ledger.authority, max_parallel=1)
    enqueue(ledger, "first")
    for condition in ("settled", "accepted"):
        enqueue(ledger, condition, requires=[{"condition": condition, "queue_item_id": "first"}])
    ledger.apply("queue-cancel", id="first", revision=1, reason="cancelled")
    states = {row["id"]: row["state"] for row in scheduler.view(ledger.store, ledger.store.load())["items"]}
    assert states == {"first": "cancelled", "settled": "ready", "accepted": "blocked"}
