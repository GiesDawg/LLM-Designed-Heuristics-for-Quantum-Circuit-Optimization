"""Additional 300-second methods must reuse, never relaunch, QALM/Sol."""
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_showdown_extension as extension
import run_heuristic as runner
from qalm_policy import CAPABILITY


def fixture():
    jobs, reused_jobs, results = [], [], {}
    for circuit in ("a", "b"):
        for seed in (0, 1):
            for policy in ("qalm", "sol", "new1", "new2", "new3", "new4"):
                identity = {"input": {"name": circuit, "sha256": circuit, "family_group": "f"},
                            "seed": seed, "budget_s": 300, "config": {"policy_id": policy}}
                job = {"job_id": runner.digest(identity), "identity": identity}
                (reused_jobs if policy in {"qalm", "sol"} else jobs).append(job)
                results[job["job_id"]] = {"status": "ok", "scoring_eligible": True,
                    "verification": {"verdict": "pass"},
                    "output_metrics": {m: 100 if policy == "qalm" else 90
                                       for m in ("total", "cx", "depth")}}
    plan = {"jobs": jobs, "reused_jobs": reused_jobs,
            "policies": ["qalm", "sol", "new1", "new2", "new3", "new4"],
            "prior_campaign": "previous",
            "resources": {"workers": 4}, "scheduling": {"workers": 4}}
    reused = {j["job_id"]: results[j["job_id"]] for j in reused_jobs}
    new = {j["job_id"]: results[j["job_id"]] for j in jobs}
    return plan, reused, new


class ReuseTests(unittest.TestCase):
    def tearDown(self):
        runner.STOP.clear()

    @unittest.skipUnless(sys.platform == "linux" and (extension.PRIOR / "comparison.json").is_file(),
                         "completed local WSL showdown required")
    def test_1200_new_jobs_exact_cohort_configs_and_600_original_identities(self):
        prior = extension.PRIOR
        old = runner.load_document(prior / "evaluation/evaluation_plan.json")
        raw = runner.load_document(prior / "evaluation/evaluation.json")
        with patch.object(extension, "audit_prior", return_value=(
                 old, raw["runs"], {"observed_wall_hours": 12.75})), \
             patch.object(runner, "build_identity", return_value=old["jobs"][0]["identity"]["build"]), \
             patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, CAPABILITY, "")), \
             patch.object(runner, "launch_job") as launch:
            frozen, assets, plan = extension.prepare(extension.SOURCE, prior, extension.showdown.BINARY)
        launch.assert_not_called()
        self.assertEqual(len(plan["jobs"]), 1200)
        self.assertEqual(len(plan["reused_jobs"]), 600)
        self.assertEqual({j["job_id"] for j in plan["reused_jobs"]}, set(raw["runs"]))
        new_ids = {j["identity"]["config"]["policy_id"] for j in plan["jobs"]}
        self.assertEqual(len(new_ids), 4)
        self.assertFalse(new_ids.intersection(old["policies"]))
        selection = json.loads(assets["selection.json"])
        self.assertEqual([r["proposal"] for r in selection["new_methods"]], list(extension.PROPOSALS))
        counts = {}
        for job in plan["jobs"]:
            config = job["identity"]["config"]
            original = runner.load_document(extension.SOURCE / "configs" / f"{config['policy_id']}.json")
            self.assertEqual(config, {**copy.deepcopy(original), "budget_s": 300})
            self.assertEqual(job["identity"]["seed"] in (0, 1), True)
            key = job["identity"]["input"]["sha256"], job["identity"]["seed"]
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(len(counts), 300)
        self.assertEqual(set(counts.values()), {4})
        self.assertEqual(frozen["summary"]["ideal_new_wall_hours"], 25)

    def test_shared_exclusions_and_equivalence_failure_block(self):
        plan, reused, new = fixture()
        bad = next(j for j in plan["jobs"] if j["identity"]["config"]["policy_id"] == "new2")
        new[bad["job_id"]].update(scoring_eligible=False, status="verification_failed",
                                 verification={"verdict": "fail"})
        report = extension.combine(plan, reused, new, bootstrap_samples=10)
        self.assertTrue(report["complete"])
        self.assertEqual(report["retained_cases"], 3)
        self.assertEqual(len(report["excluded_cases"]), 5)
        self.assertEqual(len(report["paired_results"]), 15)
        for policy, score in report["scores"].items():
            self.assertEqual(score["scheduled_pairs"], 3)
            self.assertAlmostEqual(score["metrics"]["total"]["mean_gain"], .1)
            self.assertEqual(score["promotion_eligible"], policy != "new2")
        self.assertEqual(report["scores"]["new2"]["excluded_equivalence_failures"], 1)

    def test_incomplete_batch_cannot_publish_scores(self):
        plan, reused, new = fixture()
        new.pop(next(iter(new)))
        report = extension.combine(plan, reused, new)
        self.assertFalse(report["complete"])
        self.assertEqual(len(report["pending_job_ids"]), 1)
        self.assertEqual(report["scores"], {})

    def test_execute_dispatches_only_new_jobs_and_preserves_source(self):
        plan, reused, new = fixture()
        selection = {"reused_methods": [{"policy_id": p, "proposal": p} for p in ("qalm", "sol")],
                     "new_methods": [{"policy_id": p, "proposal": p} for p in plan["policies"][2:]]}
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "evaluation").mkdir()
            runner.write_json(out / "evaluation/evaluation_plan.json", plan)
            runner.write_json(out / "reused_results.json", reused)
            runner.write_json(out / "selection.json", selection)
            before = (out / "reused_results.json").read_bytes()
            with patch.object(extension.evaluator, "execute_cases", return_value={}) as scheduler, \
                 patch.object(runner, "campaign_lock", return_value=nullcontext()), \
                 patch.object(runner, "resource_observation", return_value={}):
                code = extension.execute(out, plan)
            self.assertEqual(code, 130)
            scheduler.assert_called_once_with(out / "evaluation", plan["jobs"], 4)
            self.assertEqual((out / "reused_results.json").read_bytes(), before)
            self.assertFalse(runner.load_document(out / "comparison.json")["complete"])

    def test_reused_method_cannot_enter_execution_plan(self):
        plan, reused, new = fixture()
        plan["jobs"].append(plan["reused_jobs"][0])
        with patch.object(extension.evaluator, "execute_cases") as scheduler:
            with self.assertRaisesRegex(ValueError, "refusing to schedule"):
                extension.execute(Path("unused"), plan)
        scheduler.assert_not_called()

    def test_missing_cached_results_cannot_be_silently_replaced(self):
        plan, reused, new = fixture()
        reused.pop(next(iter(reused)))
        with self.assertRaisesRegex(ValueError, "partition"):
            extension.combine(plan, reused, new)

    def test_reopen_checks_original_marker_and_result_against_frozen_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            prior = Path(directory).resolve()
            jobdir = prior / "jobs/job"
            attempt = jobdir / "attempts/one"
            attempt.mkdir(parents=True)
            result = attempt / "result.json"
            runner.write_json(result, {"status": "ok"})
            marker = jobdir / "done.json"
            runner.write_json(marker, {"job_id": "job", "attempt": "attempts/one"})
            reference = {"done_path": str(marker.relative_to(prior)),
                         "result_path": str(result.relative_to(prior)),
                         "done_sha256": runner.sha(marker), "result_sha256": runner.sha(result)}
            with patch.object(runner, "completed_result") as full_audit:
                done = extension.reused_completion(prior, jobdir, {"job_id": "job"}, reference)
            full_audit.assert_not_called()
            self.assertEqual(done["job_id"], "job")
            original = result.read_bytes()
            result.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "result changed"):
                extension.reused_completion(prior, jobdir, {"job_id": "job"}, reference)
            result.write_bytes(original)
            marker.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "marker changed"):
                extension.reused_completion(prior, jobdir, {"job_id": "job"}, reference)


if __name__ == "__main__":
    unittest.main()
