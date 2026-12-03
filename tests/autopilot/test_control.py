import pytest

from tilelang_harness.autopilot import Invalid, control


def test_step_budget_job_observations_and_settlement(ledger):
    def admit(run):
        task = ledger.md(f"{run}.md", contract="operator-harness/node-task@4", node="analysis",
                         search_node_id="N0", run_id=run)
        return ledger.apply("run", id=run, stage="analysis", task=task, search_node_id="N0", candidate_id="C0")

    budget = {"unit": "seconds", "limit": 8, "exclusive_resource": "device-0"}
    ledger.apply("control-init", budgets={"measure": budget, "profile": budget},
                 step_limit=1, authority=ledger.authority)
    ledger.apply("control-pause", authority=ledger.authority)
    with pytest.raises(Invalid, match="paused"):
        admit("r1")
    ledger.apply("control-resume", authority=ledger.authority)
    admit("r1")
    with pytest.raises(Invalid, match="step budget exhausted"):
        admit("r2")
    ledger.apply("control-extend", step_limit=2, limits={"measure": 8, "profile": 8}, authority=ledger.authority)
    admit("r2")
    ledger.apply("control-reserve", id="res", run_id="r1", pool="measure", amount=4)
    with pytest.raises(Invalid, match="physical resource"):
        ledger.apply("control-reserve", id="second", run_id="r2", pool="profile", amount=1)
    with pytest.raises(Invalid, match="timezone"):
        ledger.job("intent", "2026-01-01T00:00:00")
    ledger.job("intent")
    ledger.job("submitted")
    ledger.job("running")
    with pytest.raises(Invalid, match="outstanding job"):
        ledger.apply("control-settle", id="res", used=1, evidence=ledger.authority)
    with pytest.raises(Invalid, match="stale"):
        ledger.job("exited", "2025-01-01T00:00:00+00:00")
    ledger.job("exited")
    tree = ledger.apply("control-settle", id="res", used=3, evidence=ledger.authority)
    assert control.snapshot(tree)["available"]["measure"] == 5
    control.receipts(ledger.store, tree, "r1", {"requests": ["req"]})
    with pytest.raises(Invalid, match="matching exited"):
        control.receipts(ledger.store, tree, "r2", {"requests": ["req"]})
    ledger.apply("control-reserve", id="second", run_id="r2", pool="profile", amount=1)
    ledger.store.local(tree["control"]["jobs"]["req"]["evidence"]["path"]).write_text("{}")
    with pytest.raises(Invalid, match="artifact changed"):
        control.receipts(ledger.store, tree, "r1", {"requests": ["req"]})
