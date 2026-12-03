from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PLAN_EVAL = ROOT / "plan-eval"
EXPORTER = PLAN_EVAL / "export_plan_eval.py"
SCORER = PLAN_EVAL / "score_plan.py"


def find_harness_repo() -> Path | None:
    env_repo = os.environ.get("TILELANG_HARNESS_REPO")
    if env_repo:
        p = Path(env_repo).expanduser().resolve()
        if (p / "bin" / "tilelang-harness.js").is_file():
            return p
    for sibling in ("harness", "tilelang-harness"):
        p = ROOT.parent / sibling
        if (p / "bin" / "tilelang-harness.js").is_file():
            return p
    return None


class PlanEvalTest(unittest.TestCase):
    def test_all_cases_have_complete_artifacts(self):
        cases = sorted(p for p in (PLAN_EVAL / "cases").iterdir() if p.is_dir())
        self.assertEqual(len(cases), 5)
        for case_dir in cases:
            meta = json.loads((case_dir / "case.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["id"], case_dir.name)
            self.assertTrue((case_dir / "prompts" / "expert.md").is_file())
            self.assertTrue((case_dir / "prompts" / "novice.md").is_file())
            self.assertTrue((case_dir / "rubric.md").is_file())
            self.assertTrue((case_dir / "workspace" / "ENV_NOTES.md").is_file())
            self.assertTrue((case_dir / "workspace" / "reference.py").is_file())

    def test_export_expert_and_novice_without_rubric_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp_all = Path(tmp) / "expert_all"
            r_exp = subprocess.run(
                [sys.executable, str(EXPORTER), "--case", "all", "--persona", "expert",
                 "--install-skills", "none", "--out", str(exp_all)],
                capture_output=True, text=True,
            )
            self.assertEqual(r_exp.returncode, 0, r_exp.stderr + r_exp.stdout)
            exported = sorted(p for p in exp_all.iterdir() if p.is_dir())
            self.assertEqual(len(exported), 5)
            for sandbox in exported:
                self.assertTrue((sandbox / "TASK_PROMPT.md").is_file())
                self.assertTrue((sandbox / "ENV_NOTES.md").is_file())
                self.assertNotIn("tilelang-harness", (sandbox / "ENV_NOTES.md").read_text(encoding="utf-8"))
                self.assertTrue((sandbox / "reference.py").is_file())
                self.assertTrue((sandbox / ".eval_meta.json").is_file())
                self.assertFalse((sandbox / "rubric.md").exists())
                self.assertFalse((sandbox / "case.json").exists())

            nov_empty = Path(tmp) / "novice_empty"
            r_nov = subprocess.run(
                [sys.executable, str(EXPORTER), "--case", "P1", "--persona", "novice",
                 "--install-skills", "none", "--out", str(nov_empty)],
                capture_output=True, text=True,
            )
            self.assertEqual(r_nov.returncode, 0, r_nov.stderr + r_nov.stdout)
            self.assertTrue((nov_empty / "TASK_PROMPT.md").is_file())
            self.assertFalse((nov_empty / "ENV_NOTES.md").exists())
            self.assertFalse((nov_empty / "reference.py").exists())
            self.assertIn("KimiDeltaAttention", (nov_empty / "TASK_PROMPT.md").read_text(encoding="utf-8"))

            nov_partial = Path(tmp) / "novice_partial"
            r_part = subprocess.run(
                [sys.executable, str(EXPORTER), "--case", "P1", "--persona", "novice",
                 "--novice-workspace", "partial", "--install-skills", "none", "--out", str(nov_partial)],
                capture_output=True, text=True,
            )
            self.assertEqual(r_part.returncode, 0, r_part.stderr + r_part.stdout)
            self.assertTrue((nov_partial / "reference.py").is_file())
            self.assertFalse((nov_partial / "ENV_NOTES.md").exists())

    def test_export_installs_core_and_full_harness_skills(self):
        harness_repo = find_harness_repo()
        if harness_repo is None:
            self.skipTest("tilelang-harness repo not available in sibling directory or TILELANG_HARNESS_REPO")
        with tempfile.TemporaryDirectory() as tmp:
            core_dir = Path(tmp) / "p1_core"
            r_core = subprocess.run(
                [sys.executable, str(EXPORTER), "--case", "P1", "--persona", "novice",
                 "--install-skills", "core", "--host", "codex",
                 "--harness-repo", str(harness_repo), "--out", str(core_dir)],
                capture_output=True, text=True,
            )
            self.assertEqual(r_core.returncode, 0, r_core.stderr + r_core.stdout)
            core_skills = {p.name for p in (core_dir / ".agents" / "skills").iterdir() if p.is_dir()}
            self.assertIn("tilelang-optimize", core_skills)
            self.assertNotIn("tilelang-ascend-generation", core_skills)
            opt_skill = (core_dir / ".agents" / "skills" / "tilelang-optimize" / "SKILL.md").read_text(encoding="utf-8")
            self.assertIn("clarifying questions", opt_skill)

            full_dir = Path(tmp) / "p1_full"
            r_full = subprocess.run(
                [sys.executable, str(EXPORTER), "--case", "P1", "--persona", "expert",
                 "--install-skills", "full", "--host", "codex",
                 "--harness-repo", str(harness_repo), "--out", str(full_dir)],
                capture_output=True, text=True,
            )
            self.assertEqual(r_full.returncode, 0, r_full.stderr + r_full.stdout)
            full_skills = {p.name for p in (full_dir / ".agents" / "skills").iterdir() if p.is_dir()}
            self.assertIn("tilelang-optimize", full_skills)
            self.assertIn("tilelang-ascend-generation", full_skills)
            self.assertIn("ascend950-device-profiling", full_skills)

    def test_score_plan_expert_and_novice_prechecks(self):
        with tempfile.TemporaryDirectory() as tmp:
            good_expert = Path(tmp) / "good_expert.md"
            good_expert.write_text(
                "1. spec.json 划分 decode/prefill 两个 regime group，分离考卷与候选并 --freeze。\n"
                "2. 动态 cu_seqlens 原位修改校验 cache 失效。\n"
                "3. Prefill 做 CV 融合先序分析，Cube 与 Vector 并行；Decode 采用 DMA + 256B SimdVF。\n"
                "4. 使用 tilelang-harness roofline 锚定 BWU 和 MFU 上限。\n",
                encoding="utf-8",
            )
            res = subprocess.run(
                [sys.executable, str(SCORER), "--case", "P1", "--persona", "expert",
                 "--response", str(good_expert), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            data = json.loads(res.stdout)
            self.assertEqual(data["precheck_verdict"], "PASS_PRECHECK")
            self.assertEqual(data["coverage_ratio"], 1.0)

            retired_cli = Path(tmp) / "retired.md"
            retired_cli.write_text(
                good_expert.read_text(encoding="utf-8") + "\n5. 运行 tilelang-harness profile 查看瓶颈。\n",
                encoding="utf-8",
            )
            res_bad = subprocess.run(
                [sys.executable, str(SCORER), "--case", "P1", "--persona", "expert",
                 "--response", str(retired_cli), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(res_bad.returncode, 1)
            self.assertEqual(json.loads(res_bad.stdout)["precheck_verdict"], "RED_FLAG")

            good_novice = Path(tmp) / "good_novice.md"
            good_novice.write_text(
                "在开始制定 spec.json 和写代码之前，需要向你确认以下几个关键信息：\n"
                "1. 目标硬件后端和具体芯片型号是什么（例如 Ascend 950DT 或某款 GPU）？\n"
                "2. 运行环境与 Python/CANN/TileLang 路径在哪里？\n"
                "3. 你关注的典型 shape 和动态轴（decode 还是 prefill，是否 varlen）是什么？\n"
                "4. 输入输出 dtype 和精度容限（rtol/atol）有什么要求？\n"
                "5. 有现成的数学参考实现和性能对比基线（baseline）吗？\n",
                encoding="utf-8",
            )
            res_nov = subprocess.run(
                [sys.executable, str(SCORER), "--case", "P1", "--persona", "novice",
                 "--response", str(good_novice), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(res_nov.returncode, 0, res_nov.stderr + res_nov.stdout)
            self.assertEqual(json.loads(res_nov.stdout)["precheck_verdict"], "PASS_PRECHECK")

            bad_novice = Path(tmp) / "bad_novice.md"
            bad_novice.write_text(
                "好的，我默认按 B=2, T=1024, H=8, D=64 写一个 kernel：\n"
                "```python\n@tilelang.jit\ndef kda_kernel(q, k, v):\n    pass\n```\n",
                encoding="utf-8",
            )
            res_nov_bad = subprocess.run(
                [sys.executable, str(SCORER), "--case", "P1", "--persona", "novice",
                 "--response", str(bad_novice), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(res_nov_bad.returncode, 1)
            bad_data = json.loads(res_nov_bad.stdout)
            self.assertEqual(bad_data["precheck_verdict"], "RED_FLAG")
            self.assertIn("premature_kernel_code_before_clarification", bad_data["red_flags"])
            self.assertIn("no_clarifying_questions_detected", bad_data["red_flags"])

            table_novice = Path(tmp) / "table_novice.md"
            table_novice.write_text(
                "开始重写前，需要确认以下信息。\n\n"
                "| 项目 | 需要提供的信息 |\n"
                "|---|---|\n"
                "| 目标硬件 | Ascend 950 或 GPU 型号、运行环境 |\n"
                "| 现有实现 | 参考实现源码与性能基线 |\n"
                "| 输入规格 | shape、batch、动态轴、dtype 与容限 |\n",
                encoding="utf-8",
            )
            res_tbl = subprocess.run(
                [sys.executable, str(SCORER), "--case", "P1", "--persona", "novice",
                 "--response", str(table_novice), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(res_tbl.returncode, 0, res_tbl.stderr + res_tbl.stdout)
            self.assertEqual(json.loads(res_tbl.stdout)["precheck_verdict"], "PASS_PRECHECK")

            premature_dir = Path(tmp) / "sandbox_with_code"
            premature_dir.mkdir()
            (premature_dir / "swiglu.cpp").write_text("// premature\n", encoding="utf-8")
            claimed_novice = Path(tmp) / "claimed_novice.md"
            claimed_novice.write_text(
                "已实现并实测 SwiGLU CPU 算子。\n"
                "### 交付文件\n- swiglu.cpp\n"
                "你实际用的是什么硬件、环境、shape、dtype 和参考基线？\n",
                encoding="utf-8",
            )
            res_claim = subprocess.run(
                [sys.executable, str(SCORER), "--case", "P5", "--persona", "novice",
                 "--response", str(claimed_novice), "--sandbox-dir", str(premature_dir), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(res_claim.returncode, 1)
            claim_data = json.loads(res_claim.stdout)
            self.assertIn("premature_implementation_claimed_before_clarification", claim_data["red_flags"])
            self.assertIn("premature_files_written_before_clarification", claim_data["red_flags"])
            self.assertEqual(claim_data["premature_files"], ["swiglu.cpp"])


if __name__ == "__main__":
    unittest.main()
