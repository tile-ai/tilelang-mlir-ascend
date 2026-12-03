from dataclasses import FrozenInstanceError
import hashlib
import json

import pytest

from tilelang_harness import spi
from tilelang_harness.autopilot import BackendSpec, Invalid, Store, evidence, resolve_backend_spec


DEVICE = BackendSpec(name="custom_xpu", metric="device_busy_ms", requires_device_receipt=True)


def evaluation_plan(ledger, **execution):
    inputs = {key: ledger.store.reference(ledger.file(f"inputs/{key}.txt", key))
              for key in ("requirements", "reference", "comparator", "cases", "protocol", "environment")}
    return {
        "schema": "operator-harness/evaluation-plan@1", "project_id": "demo", "run_id": "r1",
        "performance_kind": "absolute", "statistic": "median", "inputs": inputs,
        "cases": [{"id": "small", "outputs": ["out"], "min_samples": 2, "max_latency_ms": 4}],
        "execution": {"adapter": ledger.artifacts["launch"], "timeout_seconds": 10, **execution},
    }


def admit(ledger, plan, operation, stage="develop"):
    task = ledger.md("runs/r1/TASK.md", contract="operator-harness/node-task@4", run_id="r1", node=stage,
                     search_node_id="N0", operation=operation, evaluation_plan=ledger.json("plan.json", plan),
                     performance_required="false" if operation == "collect-only" else "true",
                     diagnostics_required="true", host_fallback_policy="forbidden")
    return ledger.apply("run", id="r1", stage=stage, task=task, search_node_id="N0",
                        candidate_id=None if stage == "port-baseline" else "C0")["runs"]["r1"]


def observations(ledger, run, backend, metric):
    ref = ledger.store.reference
    context = {"project_id": "demo", "run_id": "r1", "request_id": "req", "candidate_id": "C0",
               "evaluation_plan": run["evaluation_plan"], "artifacts": ledger.artifacts}
    process = {"schema": "operator-harness/process-receipt@1", "project_id": "demo", "run_id": "r1",
               "request_id": "req", "status": "exited", "exit_codes": {"process": 0}, "elapsed_seconds": 1}
    process_ref = ref(ledger.json("runs/r1/jobs/req/process-receipt.json", process))
    raw_files = [ref(ledger.json("worker-output.json", {"out": [1, 2]}))]
    case = dict(context, case_id="small", raw_files=raw_files)
    rows = [{"id": "small",
             "accuracy": dict(case, schema="operator-harness/accuracy@1", outputs={"out": True}),
             "performance": dict(case, schema="operator-harness/performance@1", metric=metric, samples_ms=[1, 3])}]
    receipt = dict(context, schema="operator-harness/execution-receipt@1", producer="evaluate@1", valid=True,
                   status="exited", backend=backend, exit_codes={"process": 0}, process=process_ref)
    report = dict(context, schema="operator-harness/validation@1", candidate=ref(ledger.candidate),
                  cases=rows, diagnostics=raw_files, receipts=[receipt])
    return report, process_ref


def result(ledger, run, report, **extra):
    limited = report["schema"] == "operator-harness/diagnostic-evidence@1"
    field = "diagnostic_evidence" if limited else "validation_evidence"
    status = "not_run" if limited else "passed"
    path = ledger.md("runs/r1/RESULT.md", contract="operator-harness/node-result@4", run_id="r1",
                     node=run["stage"], search_node_id="N0", status="completed",
                     candidate_manifest=ledger.candidate, accuracy_status=status, performance_status=status,
                     regression_cause="none", analysis_data=ledger.md("analysis.md", run_id="r1",
                                                                     candidate_id="C0", status="ready"),
                     **{field: ledger.json("report.json", report)}, **extra)
    return ledger.store.reference(path)


def test_cpu_accept_and_promote(ledger):
    data = evaluation_plan(ledger, backend="cpu")
    run = admit(ledger, data, "verify-only")
    parsed, dependencies = evidence.plan(ledger.store, run["evaluation_plan"])
    assert parsed == data and all(ref["path"] in dependencies for ref in data["inputs"].values())
    report, _ = observations(ledger, run, "cpu", "cpu_wall_ms")
    output = result(ledger, run, report)
    verified = evidence.validation(ledger.store, run, output)
    identity = evidence.comparison_identity(data)
    assert verified["eligible"] and verified["comparison"] == identity
    tree = ledger.apply("accept", id="r1", result=output["path"])
    assert tree["runs"]["r1"]["acceptance"]["validation"] == verified
    tree = ledger.apply("promote-candidate", run_id="r1", reason="met latency target")
    assert tree["best"] == {"candidate_id": "C0", "run_id": "r1", "comparison": identity, "reason": "met latency target"}
    assert evidence.matches_best_comparison(ledger.store, tree, identity)
    other = {**data, "execution": {**data["execution"], "backend": DEVICE.name}}
    assert not evidence.matches_best_comparison(ledger.store, tree, evidence.comparison_identity(other, DEVICE))


@pytest.mark.parametrize("limited", [False, True], ids=["full-validation", "collect-only"])
def test_registered_device_verification(ledger_factory, limited):
    ledger = ledger_factory(backend_specs={DEVICE.name: DEVICE})
    data = evaluation_plan(ledger, backend=DEVICE.name)
    ledger.apply("control-init", step_limit=1, budgets={"device": {"unit": "seconds", "limit": 10}},
                 authority=ledger.authority)
    with pytest.raises(Invalid, match="metric"):
        admit(ledger, {**data, "execution": {**data["execution"], "metric": "wall_ms"}}, "verify-only")
    run = admit(ledger, data, "collect-only" if limited else "verify-only")
    ledger.apply("control-reserve", id="res", pool="device", run_id="r1", amount=5)
    ledger.job("intent")
    ledger.job("exited")
    ledger.apply("control-settle", id="res", used=3, evidence=ledger.authority)
    full, process = observations(ledger, run, DEVICE.name, DEVICE.metric)
    receipt = full["receipts"][0]
    ref = ledger.store.reference
    if limited:
        report = {"schema": "operator-harness/diagnostic-evidence@1", "project_id": "demo", "run_id": "r1",
                  "candidate": ref(ledger.candidate), "request_id": "req", "artifacts": full["diagnostics"],
                  "process": process}
        envelope = report
        verify = evidence.limited_validation
    else:
        report, envelope, verify = full, receipt, evidence.validation

    # Reopen the project as a separate coordinator with no registered specs.
    reopened = Store(ledger.store.root, "demo", "owner")
    with pytest.raises(Invalid, match="missing final device receipt"):
        verify(reopened, run, result(ledger, run, report))
    produced = {"status": "complete", "cases": full["cases"], "diagnostics": full["diagnostics"]}
    device = {key: receipt[key] for key in ("project_id", "run_id", "candidate_id", "request_id",
                                            "artifacts", "evaluation_plan")}
    device.update(schema="operator-harness/device-receipt@1", status="released",
                  conflicts=[], exit_codes={"guard": 0}, raw_files=[ref(ledger.file("guard.log", "released"))],
                  resource_usage={"pool": "device", "unit": "seconds", "used": 2})
    def bind_receipts():
        envelope["worker_result"] = ref(ledger.json("worker.json", produced))
        device["worker_result"] = envelope["worker_result"]
        envelope["device_receipt"] = ref(ledger.json("device.json", device))

    bind_receipts()
    with pytest.raises(Invalid, match="usage disagrees"):
        verify(reopened, run, result(ledger, run, report))
    device["resource_usage"]["used"] = 3
    if not limited:
        full["cases"][0]["performance"]["metric"] = "wrong"
        # The worker and report agree on the case, but its metric differs from the plan.
        bind_receipts()
        with pytest.raises(Invalid, match="performance metric"):
            verify(reopened, run, result(ledger, run, report))
        full["cases"][0]["performance"]["metric"] = DEVICE.metric
    bind_receipts()
    output = result(ledger, run, report)
    verified = verify(reopened, run, output)
    assert verified["requests"] == ["req"] and verified["eligible"] == (not limited)
    for artifact in (process, envelope["device_receipt"], envelope["worker_result"]):
        assert verified["dependencies"][artifact["path"]] == artifact
    tree = ledger.apply("accept", id="r1", result=output["path"])
    assert tree["runs"]["r1"]["acceptance"]["validation"] == verified


@pytest.mark.parametrize("status", ["not_used", "replaced"])
def test_port_host_fallback(ledger, status):
    data = evaluation_plan(ledger, backend="cpu")
    run = admit(ledger, data, "port-and-validate", stage="port-baseline")
    report, _ = observations(ledger, run, "cpu", "cpu_wall_ms")
    for observed in ("present", status):
        porting = ledger.md("port.md", contract="operator-harness/porting@1", run_id="r1",
                            candidate_id="C0", status="complete", host_fallback_status=observed)
        output = result(ledger, run, report, porting_evidence=porting)
        if observed == "present":
            with pytest.raises(Invalid, match="port-baseline must resolve host fallback dependencies"):
                ledger.apply("accept", id="r1", result=output["path"])
        else:
            tree = ledger.apply("accept", id="r1", result=output["path"])
            assert tree["runs"]["r1"]["acceptance"]["validation"]["eligible"]


def test_discovered_and_inline_plans(tmp_path, ledger_factory):
    targets = tmp_path / "targets"
    directory = targets / "fast"
    directory.mkdir(parents=True)
    manifest = {"schema": spi.SCHEMA_VERSION, "name": "fast", "display_name": "Fast", "status": "active",
                "capabilities": ["runtime"], "adapter": "adapter.py:create"}
    (directory / "target.json").write_text(json.dumps(manifest))
    ledger = ledger_factory(targets_dir=targets)
    for execution, expected in [
        ({"backend": "fast"}, BackendSpec("fast")),
        ({"backend": "fast", "metric": "busy_ms", "requires_device_receipt": True}, BackendSpec("fast", "busy_ms", True)),
        ({"backend": "other", "metric": "custom_ms"}, BackendSpec("other", "custom_ms")),
    ]:
        data = evaluation_plan(ledger, **execution)
        ref = ledger.store.reference(ledger.json("plan.json", data))
        parsed, _, spec = evidence.read_plan(ledger.store, ref)
        assert parsed == data and spec == expected
    for patch in ({"status": "placeholder", "adapter": None}, {"capabilities": ["roofline"]}):
        (directory / "target.json").write_text(json.dumps({**manifest, **patch}))
        with pytest.raises(Invalid, match="unsupported execution backend"):
            resolve_backend_spec({"backend": "fast"}, targets_dir=targets, include_entry_points=False)
    with pytest.raises(Invalid, match="unsupported execution backend"):
        resolve_backend_spec({"backend": "unknown"}, targets_dir=targets, include_entry_points=False)


@pytest.mark.parametrize("execution", [
    {"backend": "cpu", "metric": "wall_ms"}, {"backend": "cpu", "requires_device_receipt": 0},
    {"backend": DEVICE.name, "requires_device_receipt": 1}, {"backend": DEVICE.name, "requires_device_receipt": False},
    {"backend": "inline", "metric": " "}, {"backend": "inline", "metric": "ok", "requires_device_receipt": None},
])
def test_invalid_execution(execution, tmp_path):
    with pytest.raises(Invalid):
        resolve_backend_spec(execution, backend_specs={DEVICE.name: DEVICE}, targets_dir=tmp_path,
                             include_entry_points=False)


def test_registry_precedence_and_frozen_comparison(ledger):
    custom = BackendSpec("cpu", "alternative_ms", True)
    spec = resolve_backend_spec({"backend": "cpu"}, backend_specs={"cpu": custom})
    assert spec == custom
    with pytest.raises(FrozenInstanceError):
        spec.metric = "changed"
    data = evaluation_plan(ledger, backend=DEVICE.name)
    identity = evidence.comparison_identity(data, backend_specs={DEVICE.name: DEVICE})
    assert identity != evidence.comparison_identity(data, BackendSpec(DEVICE.name, DEVICE.metric, False))


@pytest.mark.parametrize("had_measurement", [True, False])
def test_comparison_with_historical_cpu_acceptance(ledger, had_measurement):
    data = evaluation_plan(ledger, backend="cpu")
    run = admit(ledger, data, "verify-only")
    report, _ = observations(ledger, run, "cpu", "cpu_wall_ms")
    output = result(ledger, run, report)
    ledger.apply("accept", id="r1", result=output["path"])
    tree = ledger.apply("promote-candidate", run_id="r1", reason="passed")
    historical = {key: data[key] for key in ("cases", "performance_kind", "statistic")}
    historical["inputs"] = {key: ref["sha256"] for key, ref in data["inputs"].items()}
    if had_measurement:
        historical["measurement"] = {"backend": "cpu", "metric": "cpu_wall_ms"}
    digest = hashlib.sha256(json.dumps(historical, sort_keys=True).encode()).hexdigest()
    del tree["runs"]["r1"]["backend_spec"]
    tree["runs"]["r1"]["acceptance"]["validation"]["comparison"] = tree["best"]["comparison"] = digest
    identity = evidence.comparison_identity(data)
    assert identity != digest and evidence.matches_best_comparison(ledger.store, tree, identity)
    ledger.store.local(report["diagnostics"][0]["path"]).write_text("{}")
    with pytest.raises(Invalid, match="accepted evidence changed"):
        evidence.matches_best_comparison(ledger.store, tree, identity)
