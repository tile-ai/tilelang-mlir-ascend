"""Offline checks for the Ascend skill pack and its standalone commands."""

import gzip
import json
import runpy
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SKILLS = ROOT / "targets/ascend/skills"
PROFILING = Path("ascend950-device-profiling/scripts")
SIMULATION = Path("ascend950-simulation/scripts")


@pytest.fixture
def trace(tmp_path):
    def event(pipe, name, ts, dur, **args):
        return dict(ph="X", pid="core0.cubecore", tid=pipe, name=name, ts=ts, dur=dur, args=args)

    events = [
        event("SCALAR", "Region1", 1, 0.01),
        event("CUBE", "Region1", 1.5, 0.25),
        event("MTE2", "MarkStamp1026", 2, 0.001),
        event("CUBE", "WAIT_FLAG", 3, 0.5, code="kernel.asc:10", pc_addr="0x10"),
    ]
    with gzip.open(tmp_path / "trace.json.gz", "wt", encoding="utf-8") as stream:
        json.dump({"traceEvents": events}, stream)
    return tmp_path


def test_profiling_parsers(trace):
    mark = runpy.run_path(str(SKILLS / PROFILING / "parse_mark_stamp.py"))
    report = mark["analyze_trace"](mark["resolve_trace_path"](trace))
    region, = report["regions"]
    assert (region["exec_pipe"], region["mean_us"], region["issue_to_exec_lag_mean_us"]) == ("CUBE", 0.25, 0.5)
    warnings = "\n".join(report["warnings"])
    assert "Unbalanced" in warnings and "MTE pipe barrier" in warnings

    instr = runpy.run_path(str(SKILLS / PROFILING / "parse_instr_timeline.py"))
    log = trace / "profiler.log"
    log.write_text("InstrTimeline of pipes[CUBE] is incomplete because of the instruction limit\n")
    report = instr["analyze_instr_trace"](instr["resolve_trace_path"](trace), log_path=log)
    wait, = report["top_waits"]
    assert (wait["source_loc"], wait["total_us"]) == ("kernel.asc:10", 0.5)
    assert any("incomplete" in warning for warning in report["warnings"])


def test_installed_profiling_scripts(trace, tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    subprocess.run(["node", ROOT / "bin/tilelang-harness.js", "init", "--local", "--dir", workspace,
                    "--target", "ascend"], cwd=workspace, check=True, capture_output=True)
    installed = workspace / ".agents/skills"
    assert {p.name for p in installed.iterdir()} == {
        "ascend950-device-profiling", "ascend950-simulation", "tilelang-ascend-generation",
        "tilelang-distill", "tilelang-optimize",
    }
    for script, key in (("parse_mark_stamp.py", "regions"), ("parse_instr_timeline.py", "top_waits")):
        result = subprocess.run([sys.executable, "-I", installed / PROFILING / script, "--trace", trace, "--json"],
                                cwd=workspace, check=True, capture_output=True, text=True)
        assert len(json.loads(result.stdout)[key]) == 1


def test_completion_dump_and_enhancement(tmp_path):
    script = SKILLS / SIMULATION / "enhance_msprof_trace.py"
    enhance = runpy.run_path(str(script))
    core = "CORE0.AIC"
    (tmp_path / "dump").mkdir()
    dump = tmp_path / "dump" / f"{core}.instr_log.dump"
    params = dict(target_pipe="MTE1", instr_type="MTE1", buf_id=2, buf_mode=0, buf_cnt=3)
    dump.write_text("".join(f"[info] [{tick}] (PC: 0x10) (ID: {tick}) {name} {json.dumps(params)}\n"
                            for tick, name in [(1, "GET_BUF"), (2, "LOAD"), (3, "RLS_BUF")]))
    get, load, release = enhance["read_dump"](dump, core)
    assert (load["tick"], load["pc"], load["source_line"]) == (2, 16, 2)
    pairs, unlinked = enhance["pair_buffers"]([get, release])
    assert len(pairs) == 1 and pairs[0][1:] == (get, release) and not unlinked
    assert enhance["pair_buffers"]([get])[1][0]["source_line"] == 1

    (tmp_path / "simulator").mkdir()
    native = dict(ph="X", name="LOAD", ts=0, dur=0.002, pid=core, tid="MTE1", args={"pc_addr": "0x10"})
    (tmp_path / "simulator/trace.json").write_text(json.dumps({"profilingType": "op", "traceEvents": [native]}))
    output = tmp_path / "enhanced.json"
    subprocess.run([sys.executable, "-I", script, tmp_path, output, "--frequency-ghz", "1"], check=True)
    trace = json.loads(output.read_text())
    assert trace["traceEvents"][0] == native
    assert trace["otherData"]["msprof_buffer_enhancement"]["buffer_pairs"] == 1


def test_export_sync_channels_and_buffer_epochs():
    export = runpy.run_path(str(SKILLS / SIMULATION / "export_pipe_trace.py"))

    def record(name, tick, **params):
        return dict(name=name, start=tick, core="CORE0.AIC", pipe="MTE1", args=dict(instr_id=tick, **params))

    flag = dict(flag_id=0, target_pipe="MTE1", consumer_pipe="SIMD")
    signal = record("SET_FLAG", 1, **flag)
    wait = record("WAIT_FLAG", 2, **flag)
    assert export["sync_channel"](wait) == ("flags", "CORE0.AIC", "MTE1", "VECTOR", 0)
    pairs, unlinked = export["build_sync_pairs"]([wait, signal])
    assert not unlinked and (pairs[0]["set"], pairs[0]["wait"]) == (signal, wait)
    wait["args"]["consumer_pipe"] = "CUBE"
    pairs, unlinked = export["build_sync_pairs"]([signal, wait])
    assert not pairs and len(unlinked) == 2

    slot = dict(buf_id=0, buf_cnt=1, buf_mode=0)
    get, release = record("GET_BUF", 1, **slot), record("RLS_BUF", 2, **slot)
    pairs, unlinked = export["build_buffer_pairs"]([release, get])
    assert not unlinked and (pairs[0]["set"], pairs[0]["wait"]) == (get, release)
    release["args"]["buf_cnt"] += 1
    pairs, unlinked = export["build_buffer_pairs"]([get, release])
    assert not pairs and len(unlinked) == 2


def test_pipe_trace_cli(tmp_path):
    database, output = tmp_path / "simulation.db", tmp_path / "trace.json"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE KernelInfo (key, value);
            INSERT INTO KernelInfo VALUES ('frequency_ghz', '1');
            CREATE TABLE ExecutedInstructions (ExecInstrId, SourceInstrAddr, ExecInstrTickStart,
                ExecInstrTickEnd, ExecInstrName, ExecInstrCoreId, ExtendParams);
        """)
        db.execute("INSERT INTO ExecutedInstructions VALUES (1, 16, 0, 2, 'LOAD', 0, ?)",
                   (json.dumps({"core_type": "AIC", "instr_type": "MTE1"}),))
    subprocess.run([sys.executable, "-I", SKILLS / SIMULATION / "export_pipe_trace.py", database, output], check=True)
    event, = (e for e in json.loads(output.read_text())["traceEvents"] if e["name"] == "LOAD")
    assert (event["pid"], event["tid"], event["dur"]) == ("CORE0.AIC", "MTE1", 0.002)
