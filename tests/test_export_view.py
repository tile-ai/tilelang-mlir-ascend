from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
EXPORTER = ROOT / "analysis-replay" / "flashmask-prefill-bwd" / "export_view.py"


def find_harness_repo() -> Path | None:
    env_repo = os.environ.get("TILELANG_HARNESS_REPO")
    if env_repo:
        p = Path(env_repo).expanduser().resolve()
        if (p / "bin" / "tilelang-harness.js").is_file():
            return p
    sibling = ROOT.parent / "tilelang-mlir-ascend"
    if (sibling / "bin" / "tilelang-harness.js").is_file():
        return sibling
    return None


class ExportViewTest(unittest.TestCase):
    def test_export_baseline_strips_attribution_and_decompresses_p1(self):
        self.assertTrue(EXPORTER.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            base_out = Path(tmp) / "baseline"
            attr_out = Path(tmp) / "attributed"
            r_base = subprocess.run(
                [sys.executable, str(EXPORTER), "--case", "all", "--profile", "baseline", "--out", str(base_out)],
                capture_output=True, text=True,
            )
            self.assertEqual(r_base.returncode, 0, r_base.stderr + r_base.stdout)
            r_attr = subprocess.run(
                [sys.executable, str(EXPORTER), "--case", "E5", "--profile", "attributed", "--out", str(attr_out)],
                capture_output=True, text=True,
            )
            self.assertEqual(r_attr.returncode, 0, r_attr.stderr + r_attr.stdout)

            exported_cases = sorted(p for p in base_out.iterdir() if p.is_dir())
            self.assertEqual(len(exported_cases), 5)
            for cdir in exported_cases:
                self.assertTrue((cdir / "evidence" / "csv" / "PipeUtilization.csv").is_file())
                self.assertTrue((cdir / "evidence" / "traces" / "p1_base_pipetimeline.trace.json").is_file())
                self.assertFalse((cdir / "evidence" / "mark_stamp_summary.md").exists())
                self.assertFalse((cdir / "evidence" / "instr_timeline_summary.md").exists())
                self.assertFalse((cdir / "evidence" / "stamp_map.json").exists())
                for doc in (cdir / "TASK.md", cdir / "evidence" / "ANALYSIS_DATA.md"):
                    txt = doc.read_text(encoding="utf-8")
                    self.assertNotIn("mark_stamp", txt)
                    self.assertNotIn("InstrTimeline", txt)
                    self.assertNotIn("instr_timeline_summary", txt)

            self.assertTrue((attr_out / "evidence" / "mark_stamp_summary.md").is_file())
            self.assertTrue((attr_out / "evidence" / "instr_timeline_summary.md").is_file())

    def test_export_blind_sandbox_masks_attention_bwd_cards_and_validates_kb(self):
        harness_repo = find_harness_repo()
        if harness_repo is None and shutil.which("tilelang-harness") is None:
            self.skipTest("tilelang-harness CLI not available in sibling repo or PATH")
        with tempfile.TemporaryDirectory() as tmp:
            blind_out = Path(tmp) / "E5-blind"
            cmd = [
                sys.executable, str(EXPORTER),
                "--case", "E5", "--profile", "attributed",
                "--install-skills", "blind", "--out", str(blind_out),
            ]
            if harness_repo is not None:
                cmd.extend(["--harness-repo", str(harness_repo)])
            proc = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

            kb = blind_out / ".agents" / "skills" / "tilelang-ascend-knowledge"
            self.assertTrue((kb / "INDEX.md").is_file())
            self.assertFalse((kb / "families" / "attention" / "PLAYBOOK.md").exists())
            self.assertFalse((kb / "patterns" / "l0c-pingpong-dq-first-128x128-bwd.md").exists())
            self.assertFalse((kb / "patterns" / "simd-vf-256b-fusion.md").exists())
            self.assertFalse((kb / "patterns" / "l2-adaptive-sectioning.md").exists())
            self.assertFalse((kb / "patterns" / "cv-explicit-ring-pipeline.md").exists())
            self.assertFalse((kb / "patterns" / "falsified" / "non-resident-dkdv-atomic-writeback.md").exists())
            self.assertTrue((kb / "patterns" / "ascend950-pipeline-source-attribution.md").is_file())
            self.assertTrue((kb / "foundations" / "roofline-sim-workflow.md").is_file())

            check = subprocess.run(
                [sys.executable, str(kb / "scripts" / "validate_kb.py")],
                capture_output=True, text=True,
            )
            self.assertEqual(check.returncode, 0, check.stderr + check.stdout)
            index_txt = (kb / "INDEX.md").read_text(encoding="utf-8")
            self.assertNotIn("l0c-pingpong", index_txt)
            self.assertNotIn("attention/PLAYBOOK.md", index_txt)
            state_txt = (blind_out / "STATE.md").read_text(encoding="utf-8")
            self.assertNotIn("non-resident-dkdv-atomic-writeback.md", state_txt)


if __name__ == "__main__":
    unittest.main()
