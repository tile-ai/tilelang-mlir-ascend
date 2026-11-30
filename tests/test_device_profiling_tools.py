"""Unit and standalone installation tests for ascend950-device-profiling offline parsers."""

import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SKILL_ROOT = ROOT / "assets" / "skills" / "ascend950-device-profiling"
SCRIPTS_DIR = SKILL_ROOT / "scripts"

sys.path.insert(0, str(SCRIPTS_DIR))
import parse_instr_timeline as pit  # noqa: E402
import parse_mark_stamp as pms  # noqa: E402


class MarkStampParserTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _write_trace(self, events, subdir="OPPROF_20261128_TEST"):
        out_dir = self.root / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "trace.json"
        path.write_text(
            json.dumps({
                "displayTimeUnit": "ns",
                "profilingType": "op",
                "schemaVersion": 1,
                "traceEvents": events,
            }),
            encoding="utf-8",
        )
        return out_dir, path

    def test_regions_lag_point_stride_and_stamp_map(self):
        events = [
            # Native busy spans (overlapping to verify interval union)
            {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "CUBE", "ts": 10.0, "dur": 4.0},
            {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "CUBE", "ts": 12.0, "dur": 4.0},
            # Region 1 on SCALAR (issue) and CUBE (exec), 2 occurrences with 1.0 us and 1.5 us lag
            {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp1025", "ts": 9.0, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp3073", "ts": 9.01, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "Region1", "ts": 9.0, "dur": 0.01},
            {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "MarkStamp1025", "ts": 10.0, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "MarkStamp3073", "ts": 10.31, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "Region1", "ts": 10.0, "dur": 0.31},
            {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp1025", "ts": 11.0, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp3073", "ts": 11.01, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "Region1", "ts": 11.0, "dur": 0.01},
            {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "MarkStamp1025", "ts": 12.5, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "MarkStamp3073", "ts": 12.85, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "Region1", "ts": 12.5, "dur": 0.35},
            # Point marker 30 on SCALAR with 2.0 us stride
            {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp30", "ts": 9.0, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp30", "ts": 11.0, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp30", "ts": 13.0, "dur": 0.001},
        ]
        self._write_trace(events)
        stamp_map_path = self.root / "stamp_map.json"
        stamp_map_path.write_text(
            json.dumps({
                "schema": "operator-harness/stamp-map@1",
                "tags": {
                    "1": {"name": "QK_GEMM", "pipe": "PIPE_M", "kind": "region", "source": "k.py:42"},
                    "30": {"name": "ITER_TICK", "pipe": "PIPE_S", "kind": "point", "source": "k.py:20"},
                },
            }),
            encoding="utf-8",
        )

        trace_path = pms.resolve_trace_path(self.root)
        smap = pms.load_stamp_map(stamp_map_path)
        report = pms.analyze_trace(trace_path, stamp_map=smap)

        self.assertEqual(report["schema"], "operator-harness/mark-stamp-summary@1")
        self.assertEqual(report["warnings"], [])
        self.assertAlmostEqual(report["pipe_busy_summary"]["CUBE"]["mean_busy_us"], 6.0, places=4)
        self.assertEqual(len(report["regions"]), 1)
        r1 = report["regions"][0]
        self.assertEqual(r1["name"], "QK_GEMM")
        self.assertEqual(r1["exec_pipe"], "CUBE")
        self.assertEqual(r1["source"], "k.py:42")
        self.assertEqual(r1["count"], 2)
        self.assertAlmostEqual(r1["mean_us"], 0.33, places=4)
        self.assertAlmostEqual(r1["issue_to_exec_lag_mean_us"], 1.25, places=4)

        self.assertEqual(len(report["point_markers"]), 1)
        p30 = report["point_markers"][0]
        self.assertEqual(p30["name"], "ITER_TICK")
        self.assertEqual(p30["count"], 3)
        self.assertAlmostEqual(p30["mean_stride_us"], 2.0, places=4)

    def test_detects_mte_barrier_unbalanced_and_missing_tags(self):
        events = [
            # Unbalanced start/stop on MTE2 (should trigger BOTH MTE barrier warning and unbalanced warning)
            {"ph": "X", "pid": "core0.cubecore", "tid": "MTE2", "name": "MarkStamp1026", "ts": 1.0, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "MTE2", "name": "MarkStamp1026", "ts": 2.0, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "MTE2", "name": "MarkStamp3074", "ts": 2.5, "dur": 0.001},
            {"ph": "X", "pid": "core0.cubecore", "tid": "MTE2", "name": "Region2", "ts": 2.0, "dur": 0.5},
        ]
        _, trace_path = self._write_trace(events)
        smap = {
            2: {"name": "BAD_MTE_STAMP", "pipe": "CUBE", "kind": "region", "source": "k.py:55"},
            4: {"name": "MISSED_DQ", "pipe": "CUBE", "kind": "region", "source": "k.py:88"},
        }
        report = pms.analyze_trace(trace_path, stamp_map=smap)
        joined = "\n".join(report["warnings"])
        self.assertIn("MTE pipe barrier warning", joined)
        self.assertIn("Unbalanced start/stop/Region counts", joined)
        self.assertIn("Declared region tag 4", joined)
        self.assertIn("expected on CUBE", joined)


class InstrTimelineParserTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_ranks_top_waits_resolves_asc_lines_and_parses_log(self):
        asc_path = self.root / "tl_kernel.asc"
        asc_path.write_text(
            "line1\n"
            "asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0 | 1));\n"
            "asc_mmad(c, a, b);\n",
            encoding="utf-8",
        )
        log_path = self.root / "msprof.log"
        log_path.write_text(
            "[WARNING] InstrTimeline of pipes[CUBE,MTE1] is incomplete because these pipes have more than 1024 instructions\n",
            encoding="utf-8",
        )
        events = [
            {
                "ph": "X", "pid": "core0.veccore0", "tid": "MTE3", "name": "WAIT_FLAG",
                "ts": 10.0, "dur": 4.5,
                "args": {
                    "code": "/sdk/sync_intf_impl.h:125\n/tmp/build/tl_kernel.asc:2",
                    "pc_addr": "0x100020",
                },
            },
            {
                "ph": "X", "pid": "core0.veccore0", "tid": "MTE3", "name": "WAIT_FLAG",
                "ts": 20.0, "dur": 5.5,
                "args": {
                    "code": "/sdk/sync_intf_impl.h:125\n/tmp/build/tl_kernel.asc:2",
                    "pc_addr": "0x100020",
                },
            },
            {
                "ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "MMAD",
                "ts": 10.0, "dur": 0.31,
                "args": {
                    "code": "/sdk/cube_compute_intf_impl.h:303\n/tmp/build/tl_kernel.asc:3",
                    "pc_addr": "0x100040",
                },
            },
        ]
        trace_path = self.root / "trace.json"
        trace_path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

        report = pit.analyze_instr_trace(trace_path, asc_path=asc_path, log_path=log_path, top_n=5)
        self.assertEqual(report["schema"], "operator-harness/instr-timeline-summary@1")
        self.assertEqual(len(report["top_waits"]), 1)
        top_w = report["top_waits"][0]
        self.assertEqual(top_w["source_loc"], "tl_kernel.asc:2")
        self.assertIn("asc_sync_wait", top_w["asc_code"])
        self.assertAlmostEqual(top_w["total_us"], 10.0, places=4)
        self.assertEqual(top_w["share_of_total_wait_pct"], 100.0)

        self.assertEqual(len(report["top_execs"]), 1)
        self.assertEqual(report["top_execs"][0]["source_loc"], "tl_kernel.asc:3")
        self.assertIn("asc_mmad", report["top_execs"][0]["asc_code"])

        # Pipe '|' in asc_code must be escaped in Markdown table
        md = pit.render_markdown(report)
        self.assertIn(r"0 \| 1", md)
        self.assertIn("more than 1024 instructions", "\n".join(report["warnings"]))

    def test_warns_when_debug_info_missing(self):
        trace_path = self.root / "trace.json"
        trace_path.write_text(
            json.dumps({
                "traceEvents": [
                    {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "MMAD", "ts": 1.0, "dur": 0.3}
                ]
            }),
            encoding="utf-8",
        )
        report = pit.analyze_instr_trace(trace_path)
        self.assertIn("No source locations", "\n".join(report["warnings"]))

    def test_parsers_read_gzipped_trace_json(self):
        payload = {
            "traceEvents": [
                {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp1025", "ts": 1.0, "dur": 0.001},
                {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp3073", "ts": 1.01, "dur": 0.001},
                {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "Region1", "ts": 1.0, "dur": 0.01},
                {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "MarkStamp1025", "ts": 1.5, "dur": 0.001},
                {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "MarkStamp3073", "ts": 1.81, "dur": 0.001},
                {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "Region1", "ts": 1.5, "dur": 0.31},
                {
                    "ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "WAIT_FLAG",
                    "ts": 2.0, "dur": 0.5, "args": {"code": "/tmp/k.asc:10", "pc_addr": "0x10"},
                },
            ]
        }
        gz_dir = self.root / "OPPROF_GZ"
        gz_dir.mkdir(parents=True, exist_ok=True)
        gz_path = gz_dir / "trace.json.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
            json.dump(payload, fh)

        ms_report = pms.analyze_trace(pms.resolve_trace_path(gz_dir))
        self.assertEqual(ms_report["regions"][0]["count"], 1)
        instr_report = pit.analyze_instr_trace(pit.resolve_trace_path(gz_dir))
        self.assertEqual(instr_report["top_waits"][0]["source_loc"], "k.asc:10")


class InstalledDeviceProfilingSkillTest(unittest.TestCase):
    def test_cli_installs_skill_and_scripts_run_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            proc = subprocess.run(
                ["node", str(ROOT / "bin" / "tilelang-harness.js"), "init", "--local", "--dir", str(workspace)],
                cwd=workspace,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

            installed = workspace / ".agents" / "skills" / "ascend950-device-profiling"
            self.assertTrue((installed / "SKILL.md").is_file())
            self.assertTrue((installed / "references" / "mark-stamp-macros.md").is_file())

            trace_path = workspace / "trace.json"
            trace_path.write_text(
                json.dumps({
                    "traceEvents": [
                        {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp1025", "ts": 1.0, "dur": 0.001},
                        {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "MarkStamp3073", "ts": 1.01, "dur": 0.001},
                        {"ph": "X", "pid": "core0.cubecore", "tid": "SCALAR", "name": "Region1", "ts": 1.0, "dur": 0.01},
                        {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "MarkStamp1025", "ts": 1.5, "dur": 0.001},
                        {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "MarkStamp3073", "ts": 1.81, "dur": 0.001},
                        {"ph": "X", "pid": "core0.cubecore", "tid": "CUBE", "name": "Region1", "ts": 1.5, "dur": 0.31},
                    ]
                }),
                encoding="utf-8",
            )
            out_json = workspace / "out" / "ms.json"
            out_md = workspace / "out" / "ms.md"
            r1 = subprocess.run(
                [
                    sys.executable,
                    str(installed / "scripts" / "parse_mark_stamp.py"),
                    "--trace", str(trace_path),
                    "--output-json", str(out_json),
                    "--output-md", str(out_md),
                ],
                cwd=workspace,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            self.assertTrue(out_json.is_file() and out_md.is_file())
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["regions"][0]["count"], 1)

            r2 = subprocess.run(
                [
                    sys.executable,
                    str(installed / "scripts" / "parse_instr_timeline.py"),
                    "--trace", str(trace_path),
                    "--json",
                ],
                cwd=workspace,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
            self.assertEqual(json.loads(r2.stdout)["schema"], "operator-harness/instr-timeline-summary@1")


if __name__ == "__main__":
    unittest.main()
