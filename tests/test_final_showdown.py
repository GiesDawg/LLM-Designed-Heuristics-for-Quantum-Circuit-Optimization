"""300-second planning, immutable controls and paired failure exclusions."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_final_showdown as showdown
import run_heuristic as runner
from qalm_policy import CAPABILITY


class PlanningTests(unittest.TestCase):
    @unittest.skipUnless((showdown.SOURCE / "phase7/analysis.json").is_file(), "local collected batch required")
    def test_exact_600_jobs_controls_and_no_optimizer_launch(self):
        with patch.object(runner, "build_identity", return_value={"optimizer_capability": runner.OPTIMIZER_CAPABILITY}), \
             patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, CAPABILITY, "")), \
             patch.object(runner, "launch_job") as launch:
            frozen, assets, plan = showdown.prepare(showdown.SOURCE, Path("test_binary"))
        launch.assert_not_called()
        self.assertEqual(frozen["summary"], {"circuits": 150, "methods": 2, "jobs": 600,
                         "seeds": [0, 1], "workers": 4, "budget_s": 300,
                         "optimization_work_s": 180000, "ideal_optimization_wall_s": 45000.0,
                         "estimated_wall_hours": [13, 14]})
        self.assertEqual(plan["stage"], "promotion")
        self.assertEqual(plan["scheduling"]["workers"], 4)
        self.assertEqual(len(plan["policies"]), 2)
        cases = set()
        for job in plan["jobs"]:
            ident = job["identity"]
            self.assertEqual(ident["budget_s"], 300)
            self.assertEqual(ident["config"]["seeds"], [0, 1])
            self.assertEqual(ident["config"]["resources"]["workers"], 4)
            self.assertEqual(ident["config"]["split_id"], "phase4_train_v1")
            self.assertNotEqual(ident["input"]["name"], "plus63mod8192_164")
            cases.add((ident["input"]["name"], ident["seed"], ident["config"]["policy_id"]))
            original = runner.load_document(showdown.SOURCE / "configs" / (ident["config"]["policy_id"] + ".json"))
            expected = {**copy.deepcopy(original), "budget_s": 300}
            self.assertEqual(ident["config"], expected)
        self.assertEqual(len(cases), 600)
        for name in ["clip_206", "co14_215", "misex1_241"]:
            for seed in (0, 1):
                self.assertEqual(sum(c == name and s == seed for c, s, p in cases), 2)
        selection = json.loads(assets["selection.json"])
        self.assertEqual([r["name"] for r in selection["excluded_circuits"]], ["plus63mod8192_164"])
        shortlist = json.loads(assets["shortlist.json"])
        self.assertEqual(shortlist["config_sha256"], [showdown.data_sha(assets[f"configs/{p}.json"]) for p in plan["policies"]])

    def test_artifact_audit_rejects_tampering_and_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "config.json").write_bytes(b"original")
            frozen = {"assets_sha256": {"config.json": runner.sha(out / "config.json")}}
            showdown.audit_assets(out, frozen)
            (out / "config.json").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed or missing"):
                showdown.audit_assets(out, frozen)
            with self.assertRaisesRegex(ValueError, "changed or missing"):
                showdown.audit_assets(out, {"assets_sha256": {"../escaped.json": "irrelevant"}})


class ComparisonTests(unittest.TestCase):
    def test_excludes_failed_pairs_without_penalty_and_keeps_equivalence_block(self):
        pairs = []
        for name, valid, verdict, value in [("good", True, "pass", .1), ("crash", False, "unverifiable", -1),
                                             ("inequivalent", False, "fail", -1)]:
            pairs.append({"policy_id": "sol", "circuit": name, "input_sha256": name, "family_group": "family",
                          "seed": 0, "candidate_eligible": valid, "default_eligible": True,
                          "candidate_verdict": verdict, "default_verdict": "pass",
                          "gains": {m: value for m in ("total", "cx", "depth")}})
        raw = {"complete": True, "pairs": pairs, "policies": {"sol": {}}}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "evaluation").mkdir()
            runner.write_json(out / "evaluation/evaluation.json", raw)
            showdown.write_comparison(out)
            result = runner.load_document(out / "comparison.json")
        self.assertFalse(result["failure_penalties"])
        self.assertEqual(result["retained_cases"], 1)
        self.assertEqual(len(result["excluded_cases"]), 2)
        self.assertAlmostEqual(result["scores"]["sol"]["metrics"]["total"]["mean_gain"], .1)
        self.assertFalse(result["scores"]["sol"]["promotion_eligible"])
        self.assertEqual(result["scores"]["sol"]["excluded_equivalence_failures"], 1)

    def test_incomplete_batch_cannot_report_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "evaluation").mkdir()
            runner.write_json(out / "evaluation/evaluation.json", {"complete": False, "pending_job_ids": ["pending"]})
            showdown.write_comparison(out)
            result = runner.load_document(out / "comparison.json")
            self.assertEqual(result, {"complete": False, "pending_job_ids": ["pending"], "scores": {}})


if __name__ == "__main__":
    unittest.main()
