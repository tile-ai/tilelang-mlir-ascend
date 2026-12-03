import json
import os
import subprocess
import sys
from itertools import count
from pathlib import Path

import pytest

from tilelang_harness.autopilot import Store, Workspace, records, scheduler


class Ledger:
    def __init__(self, root, **options):
        Workspace(root).create("demo", "Demo", "owner")
        self.store = Store(root, "demo", "owner", **options)
        self.store.init("operator", "contract", "hypothesis", "scope")
        self.events = count()
        self.authority = self.file("authority.md", "Approved for test.")
        self.artifacts = {}
        for key in ("source", "build", "launch"):
            ref = self.store.reference(self.file(f"{key}.txt", key))
            self.artifacts[key] = scheduler.frozen_blob(self.store, ref)
        identity = {key: ref["path"] for key, ref in self.artifacts.items()}
        identity.update({key + "_sha256": ref["sha256"] for key, ref in self.artifacts.items()})
        self.candidate = self.md("candidate.md", contract="operator-harness/candidate@2",
                                 candidate_id="C0", parent_candidate="not_applicable",
                                 search_node_id="N0", **identity)
        self.apply("candidate", id="C0", parent_candidate=None, search_node_id="N0", manifest=self.candidate)

    def file(self, name, content):
        path = self.store.records / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path.relative_to(self.store.root).as_posix()

    def md(self, name, **fields):
        return self.file(name, records.render(name, {"project_id": "demo", **fields}))

    def json(self, name, data):
        return self.file(name, json.dumps(data))

    def apply(self, action, **fields):
        return self.store.apply({"op": action, "event_id": f"event-{next(self.events)}", **fields})

    def job(self, status, observed_at="2026-01-01T00:00:00+00:00"):
        path = self.json(f"observations/{status}.json", {
            "schema": "operator-harness/job-observation@1", "project_id": "demo", "run_id": "r1",
            "request_id": "req", "status": status, "source": "test-worker", "observed_at": observed_at})
        return self.apply("control-job", id="req", reservation_id="res", status=status, evidence=path)


@pytest.fixture
def ledger_factory(tmp_path):
    return lambda **options: Ledger(tmp_path, **options)


@pytest.fixture
def ledger(ledger_factory):
    return ledger_factory()


@pytest.fixture
def module_cli(tmp_path):
    def invoke(*args):
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / "python"))
        return subprocess.run([sys.executable, "-m", "tilelang_harness.autopilot", *args],
                              cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    return invoke
