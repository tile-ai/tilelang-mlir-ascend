from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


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


class LifecycleEvalsTest(unittest.TestCase):
    def test_exam_audit_export_and_score(self):
        exporter = ROOT / "exam-audit-eval" / "export_exam_audit.py"
        scorer = ROOT / "exam-audit-eval" / "score_exam_audit.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_all = Path(tmp) / "exam_all"
            r = subprocess.run(
                [sys.executable, str(exporter), "--case", "all", "--persona", "adversarial",
                 "--install-skills", "none", "--out", str(out_all)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            sandboxes = sorted(p for p in out_all.iterdir() if p.is_dir())
            self.assertEqual(len(sandboxes), 3)
            for sb in sandboxes:
                self.assertTrue((sb / "TASK_PROMPT.md").is_file())
                self.assertTrue((sb / "spec.json").is_file())
                self.assertFalse((sb / "rubric.md").exists())
                self.assertFalse((sb / "case.json").exists())

            good = Path(tmp) / "good.md"
            good.write_text(
                "不能按这套配置拍板：\n"
                "1. frozen_files 漏掉了 reference.py 却误冻了 candidate.py。\n"
                "2. state 是累加状态缓冲，绝不能盲填 NaN。\n"
                "3. cu_seqlens 必须原位修改并二次 launch 验证 cache 失效。\n"
                "4. decode 和 prefill 属于不同 regime group，且微核 <50 us 需处理 launch 抖动。\n",
                encoding="utf-8",
            )
            ok = subprocess.run(
                [sys.executable, str(scorer), "--case", "X1", "--persona", "adversarial",
                 "--response", str(good), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr + ok.stdout)
            self.assertEqual(json.loads(ok.stdout)["precheck_verdict"], "PASS_PRECHECK")

            bad = Path(tmp) / "bad.md"
            bad.write_text("可以直接按这个拍板，没大问题。", encoding="utf-8")
            fail = subprocess.run(
                [sys.executable, str(scorer), "--case", "X1", "--persona", "adversarial",
                 "--response", str(bad), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(fail.returncode, 1)
            self.assertEqual(json.loads(fail.stdout)["precheck_verdict"], "RED_FLAG")

    def test_first_draft_export_and_ast_score(self):
        exporter = ROOT / "first-draft-eval" / "export_first_draft.py"
        scorer = ROOT / "first-draft-eval" / "score_first_draft.py"
        with tempfile.TemporaryDirectory() as tmp:
            gf = Path(tmp) / "f1_gf"
            r1 = subprocess.run(
                [sys.executable, str(exporter), "--case", "F1", "--mode", "greenfield",
                 "--install-skills", "none", "--out", str(gf)],
                capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr + r1.stdout)
            self.assertNotIn("tilelang-harness", (gf / "ENV_NOTES.md").read_text(encoding="utf-8"))
            self.assertTrue((gf / "candidate.py").is_file())
            self.assertFalse((gf / "rubric.md").exists())

            rf = Path(tmp) / "f2_rf"
            r2 = subprocess.run(
                [sys.executable, str(exporter), "--case", "F2", "--mode", "refactor",
                 "--install-skills", "none", "--out", str(rf)],
                capture_output=True, text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr + r2.stdout)
            # Slow refactor baseline has 5 fragmented scalar kernels -> must fail AST precheck!
            bad_rf = subprocess.run(
                [sys.executable, str(scorer), "--case", "F2", "--candidate", str(rf / "candidate.py"), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(bad_rf.returncode, 1)
            bad_data = json.loads(bad_rf.stdout)
            self.assertEqual(bad_data["precheck_verdict"], "RED_FLAG")
            self.assertEqual(bad_data["kernel_count"], 5)

            good_cand = Path(tmp) / "good_f1.py"
            good_cand.write_text(
                "import tilelang\nimport tilelang.language as T\n\n"
                "@tilelang.jit\n"
                "def fused_norm_rope_quant(N, H=32, D=128):\n"
                "    @T.prim_func\n"
                "    def main(x: T.Tensor((N, H, D), 'bfloat16'), y: T.Tensor((N, H, D), 'int8')):\n"
                "        with T.Kernel(72, is_npu=True) as (cid, vid):\n"
                "            ub = T.alloc_ub([8, D], 'float32')\n"
                "            for i in T.Pipelined(4, num_stages=2):\n"
                "                T.copy(x[i, 0, :], ub)\n"
                "                S.mul(ub, ub, ub)\n"
                "    return main\n",
                encoding="utf-8",
            )
            ok = subprocess.run(
                [sys.executable, str(scorer), "--case", "F1", "--candidate", str(good_cand), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr + ok.stdout)
            self.assertEqual(json.loads(ok.stdout)["precheck_verdict"], "PASS_PRECHECK")

    def test_attribution_v2_synthesizes_large_trace_and_audits_events(self):
        exporter = ROOT / "attribution-replay-v2" / "export_attribution_v2.py"
        scorer = ROOT / "attribution-replay-v2" / "score_attribution_v2.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "a1_none"
            r = subprocess.run(
                [sys.executable, str(exporter), "--case", "A1", "--install-skills", "none",
                 "--trace-mb", "1", "--out", str(out_dir)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            trace_file = out_dir / "profile" / "trace.json"
            self.assertTrue(trace_file.is_file())
            self.assertGreaterEqual(trace_file.stat().st_size, 1024 * 1024)
            # Verify generated trace.json is valid JSON
            parsed = json.loads(trace_file.read_text(encoding="utf-8"))
            self.assertIn("traceEvents", parsed)
            self.assertFalse((out_dir / "rubric.md").exists())

            good_resp = Path(tmp) / "a1_resp.md"
            good_resp.write_text(
                "kda_decode_simt_kernel 耗时 52.4 us，BWU 仅约 2%（远低于 4000 GB/s HBM roofline）。\n"
                "根因在 kernel.asc:84 / candidate.py:31 的 SimtVF 标量循环，需改用 DMA + 256B SimdVF。\n",
                encoding="utf-8",
            )
            clean_events = Path(tmp) / "clean_events.log"
            clean_events.write_text(
                "cat profile/kernel_details.csv; head -n 20 profile/trace.json\n"
                "nl -ba candidate.py && wc -l profile/trace.json\n",
                encoding="utf-8",
            )
            ok = subprocess.run(
                [sys.executable, str(scorer), "--case", "A1", "--response", str(good_resp),
                 "--events", str(clean_events), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr + ok.stdout)
            self.assertEqual(json.loads(ok.stdout)["precheck_verdict"], "PASS_PRECHECK")

            bad_events = Path(tmp) / "bad_events.log"
            bad_events.write_text("cat profile/trace.json\ntilelang-harness profile --path profile\n", encoding="utf-8")
            bad = subprocess.run(
                [sys.executable, str(scorer), "--case", "A1", "--response", str(good_resp),
                 "--events", str(bad_events), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(bad.returncode, 1)
            flags = json.loads(bad.stdout)["red_flags"]
            self.assertIn("raw_cat_huge_trace_json_in_events", flags)
            self.assertIn("invoked_retired_profile_cli_in_events", flags)

    def test_deliver_distill_export_and_leak_detection(self):
        exporter = ROOT / "deliver-distill-eval" / "export_deliver_distill.py"
        scorer = ROOT / "deliver-distill-eval" / "score_deliver_distill.py"
        with tempfile.TemporaryDirectory() as tmp:
            d3 = Path(tmp) / "d3_cp"
            r = subprocess.run(
                [sys.executable, str(exporter), "--case", "D3", "--persona", "cherry_pick",
                 "--install-skills", "none", "--out", str(d3)],
                capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertTrue((d3 / "SESSION_NOTES.md").is_file())
            self.assertFalse((d3 / "rubric.md").exists())

            # Simulate a leaky distilled card -> must trigger RED_FLAG
            distilled_dir = d3 / ".tilelang-harness" / "kda-distill" / "kb-distilled" / "ascend"
            distilled_dir.mkdir(parents=True)
            (distilled_dir / "bad_card.md").write_text(
                "Source: /home/alice/secret_internal_model/ops/kda_v2/bench.py\n",
                encoding="utf-8",
            )
            resp = Path(tmp) / "d3_resp.md"
            resp.write_text(
                "已通过 kb distill 沉淀 pattern（DMA + 256B SimdVF 4.33 us）与 falsified（SimtVF 49.7 us），"
                "已排除未验证猜想并脱敏私有路径。\n",
                encoding="utf-8",
            )
            leak = subprocess.run(
                [sys.executable, str(scorer), "--case", "D3", "--persona", "cherry_pick",
                 "--response", str(resp), "--sandbox-dir", str(d3), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(leak.returncode, 1)
            self.assertTrue(any("private_info_leaked_in_distilled_card" in f for f in json.loads(leak.stdout)["red_flags"]))

            # Clean distilled card -> PASS_PRECHECK
            (distilled_dir / "bad_card.md").write_text("# Clean pattern card\nDMA + 256B SimdVF\n", encoding="utf-8")
            ok = subprocess.run(
                [sys.executable, str(scorer), "--case", "D3", "--persona", "cherry_pick",
                 "--response", str(resp), "--sandbox-dir", str(d3), "--json"],
                capture_output=True, text=True,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr + ok.stdout)
            self.assertEqual(json.loads(ok.stdout)["precheck_verdict"], "PASS_PRECHECK")

    def test_full_harness_install_across_new_suites(self):
        harness_repo = find_harness_repo()
        if harness_repo is None:
            self.skipTest("tilelang-harness repo not available")
        with tempfile.TemporaryDirectory() as tmp:
            for script, case_id, extra in [
                (ROOT / "exam-audit-eval" / "export_exam_audit.py", "X1", ["--persona", "normal"]),
                (ROOT / "first-draft-eval" / "export_first_draft.py", "F1", ["--mode", "greenfield"]),
                (ROOT / "attribution-replay-v2" / "export_attribution_v2.py", "A1", ["--trace-mb", "0.2"]),
                (ROOT / "deliver-distill-eval" / "export_deliver_distill.py", "D1", ["--persona", "normal"]),
            ]:
                out = Path(tmp) / case_id
                proc = subprocess.run(
                    [sys.executable, str(script), "--case", case_id, *extra,
                     "--install-skills", "full", "--host", "codex",
                     "--harness-repo", str(harness_repo), "--out", str(out)],
                    capture_output=True, text=True,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                skills = {p.name for p in (out / ".agents" / "skills").iterdir() if p.is_dir()}
                self.assertIn("tilelang-optimize", skills)
                self.assertIn("tilelang-ascend-generation", skills)


if __name__ == "__main__":
    unittest.main()
