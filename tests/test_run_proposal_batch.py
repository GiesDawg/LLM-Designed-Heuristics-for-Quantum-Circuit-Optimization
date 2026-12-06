"""Batch import, training boundaries, immutable plans and execution resume."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_heuristic as evaluator
import run_heuristic as runner
import run_proposal_batch as driver
import validate_proposal_batch as collection
from qalm_policy import CAPABILITY


def batch_bytes(*, duplicate=False, rejected=False, baseline_only=False):
    examples = collection.load_batch(ROOT / "tests/fixtures/proposals/heuristic_batch_v2.json")
    entries = [next(p for p in examples["proposals"] if p.get("optimizer", "qalm") == "bandit")]
    baseline = copy.deepcopy(examples["proposals"][0])
    baseline.update(params={}, optimizer="qalm", optimizer_params={})
    entries.insert(0, baseline)
    if baseline_only:
        entries = entries[:1]
    if duplicate:
        alias = copy.deepcopy(entries[-1])
        alias["proposal_id"] = "same-settings-another-model"
        alias["raw_response"] = "Original attribution remains preserved."
        entries.append(alias)
    if rejected:
        bad = copy.deepcopy(entries[-1])
        bad.update(proposal_id="rejected", params={"n_pool": 999})
        entries.append(bad)
    return driver.json_bytes({"schema_version": 2, "batch_id": "execution_test", "proposals": entries})


@contextlib.contextmanager
def fake_build():
    """Keep real manifests/validators/job planning, replace native capability queries."""
    with patch.object(runner, "build_identity", return_value={
        "optimizer_capability": runner.OPTIMIZER_CAPABILITY,
    }), patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, CAPABILITY, "")):
        yield


class BatchPlanningTests(unittest.TestCase):
    def test_inputs_are_audited_once_per_width_and_again_on_next_invocation(self):
        with fake_build(), patch.object(runner, 'select_inputs', wraps=runner.select_inputs) as select:
            driver.prepare_batch(batch_bytes(), Path('binary'), 'pilot', 1)
            self.assertEqual(select.call_count, 1)
            driver.prepare_batch(batch_bytes(), Path('binary'), 'pilot', 1)
            self.assertEqual(select.call_count, 2)

    def test_input_audit_cache_does_not_hide_a_smaller_qubit_limit(self):
        base = runner.load_document(ROOT / 'configs/experiments/phase3_default_v1.json')
        small = copy.deepcopy(base)
        small.update(policy_id='small_width', max_qubits=1)
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / 'a.json', Path(directory) / 'b.json'
            runner.write_json(first, base)
            runner.write_json(second, small)
            with fake_build(), patch.object(runner, 'select_inputs', wraps=runner.select_inputs) as select:
                with self.assertRaises(ValueError):
                    evaluator.prepare([first, second], ROOT / 'benchmarks/manifests/phase4_screen_v1.json',
                                      Path('binary'), 'batch', 60, [0, 1])
                self.assertEqual(select.call_count, 2)

    def test_import_preserves_rejections_duplicates_and_exact_bytes(self):
        raw = batch_bytes(duplicate=True, rejected=True)
        with fake_build(), patch.object(runner, "launch_job") as launch:
            frozen, assets, plan = driver.prepare_batch(raw, Path("binary"), "pilot", 4)
        launch.assert_not_called()
        self.assertEqual(assets["batch.json"], raw)
        audit = json.loads(assets["collection_audit.json"])
        self.assertEqual(audit["summary"]["accepted"], 3)
        self.assertEqual(audit["summary"]["rejected"], 1)
        self.assertEqual(audit["summary"]["equivalent_submissions"], 1)
        self.assertIn("raw_response", audit["submissions"][2]["submission"])
        self.assertTrue(frozen["execution_plan_frozen"])
        self.assertFalse(audit["execution_plan_frozen"])
        self.assertEqual(len(plan["jobs"]), 28)
        self.assertEqual(frozen["summary"]["optimization_work_s"], 1680)
        self.assertEqual(frozen["summary"]["ideal_optimization_wall_s"], 420)
        mapping = json.loads(assets["proposal_jobs.json"])
        self.assertEqual(len(mapping["heuristics"]), 2)
        self.assertEqual(mapping["heuristics"][1]["proposal_indices"], [1, 2])
        baseline = mapping["heuristics"][0]
        self.assertEqual(baseline["job_ids"], mapping["baseline_job_ids"])
        self.assertEqual(len({j["job_id"] for j in plan["jobs"]}), 28)
        for group in mapping["heuristics"]:
            config = json.loads(assets[group["config_file"]])
            self.assertEqual(runner.digest(config), group["config_sha256"])
            self.assertEqual(config["resources"]["workers"], 4)
            self.assertEqual(config["seeds"], [0, 1])
            self.assertEqual(config["split_id"], "phase4_screen_v1")
            self.assertTrue(all(j["identity"]["config"] == config for j in plan["jobs"]
                                if j["job_id"] in group["job_ids"]))

    def test_training_plan_keeps_all_151_circuits_and_both_seeds(self):
        with fake_build():
            frozen, _, plan = driver.prepare_batch(batch_bytes(), Path("binary"), "train", 1)
        self.assertEqual(frozen["summary"]["circuits"], 151)
        self.assertEqual(len(plan["jobs"]), 604)
        self.assertEqual(frozen["summary"]["optimization_work_s"], 36240)
        self.assertEqual({j["identity"]["seed"] for j in plan["jobs"]}, {0, 1})
        self.assertEqual({j["identity"]["config"]["split_id"] for j in plan["jobs"]},
                         {"phase4_train_v1"})

    def test_baseline_only_batch_shares_reference_execution(self):
        with fake_build():
            frozen, assets, plan = driver.prepare_batch(batch_bytes(baseline_only=True), Path("binary"), "pilot", 1)
        self.assertEqual(len(plan["jobs"]), 14)
        self.assertEqual(len(plan["policies"]), 1)
        self.assertEqual(frozen["summary"]["distinct_candidates"], 0)
        mapping = json.loads(assets["proposal_jobs.json"])
        self.assertEqual(mapping["heuristics"][0]["job_ids"], mapping["baseline_job_ids"])

    def test_invalid_or_empty_batches_never_query_or_launch_native_code(self):
        invalid = json.loads(batch_bytes())
        for entry in invalid["proposals"]:
            entry["params"] = {"n_pool": 999}
        for raw in (driver.json_bytes(invalid), b'{"schema_version":2,"schema_version":2}', b'{}'):
            with patch.object(runner, "build_identity") as build, self.assertRaises(ValueError):
                driver.prepare_batch(raw, Path("binary"), "pilot", 1)
            build.assert_not_called()

    def test_batch_stage_seals_validation_test_and_fixed_protocol(self):
        for split in ("validation", "test"):
            with patch.object(runner, "build_identity") as build, self.assertRaisesRegex(ValueError, "sealed"):
                evaluator.prepare([], ROOT / f"benchmarks/manifests/phase4_{split}_v1.json",
                                  Path("binary"), "batch", 60, [0, 1])
            build.assert_not_called()
        for budget, seeds in ((10, [0, 1]), (300, [0, 1]), (60, [0]), (60, [0, 1, 2])):
            with patch.object(runner, "build_identity") as build, self.assertRaisesRegex(ValueError, "60 seconds"):
                evaluator.prepare([], ROOT / "benchmarks/manifests/phase4_screen_v1.json",
                                  Path("binary"), "batch", budget, seeds)
            build.assert_not_called()


class BatchCampaignTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.out = self.root / "campaign"
        self.source = self.root / "collected.json"
        self.source.write_bytes(batch_bytes(duplicate=True, rejected=True))
        self.stack.enter_context(patch.object(runner, "RESULTS", self.root))
        if sys.platform != "linux":
            self.stack.enter_context(patch.object(runner, "campaign_lock", side_effect=lambda p: contextlib.nullcontext()))
        self.stack.enter_context(fake_build())
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.argv = [str(self.source), "--out", str(self.out), "--binary", str(self.root / "binary"), "--workers", "4"]
        self.addCleanup(runner.STOP.clear)

    def fail_cli(self, args):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            driver.main(args)
        self.assertEqual(caught.exception.code, 2)

    def fake_cases(self, out, jobs, workers, **kwargs):
        """Persist completion artifacts through the real resume-integrity reader."""
        results = {}
        for job in jobs:
            directory = out / "jobs" / job["job_id"]
            done = runner.completed_result(directory, job)
            if done is not None:
                result = runner.load_document(directory / done["attempt"] / "result.json")
                resumed = True
            else:
                result = {"status": "ok", "scoring_eligible": True,
                          "verification": {"verdict": "pass"},
                          "output_metrics": {"total": 10, "cx": 5, "depth": 8}}
                attempt = directory / "attempt_1"
                attempt.mkdir(parents=True)
                runner.write_json(attempt / "result.json", result)
                runner.write_json(directory / "done.json", {
                    "job_id": job["job_id"], "attempt": "attempt_1",
                    "files": {"attempt_1/result.json": runner.sha(attempt / "result.json")},
                })
                resumed = False
            results[job["job_id"]] = {**result, "retry_history": [{"resumed": resumed}]}
        return results

    def test_dry_run_freezes_exports_and_resume_executes_then_reuses_all_jobs(self):
        with patch.object(runner, "launch_job") as launch, patch.object(evaluator, "execute_cases") as execute:
            self.assertEqual(driver.main(self.argv + ["--dry-run"]), 0)
        launch.assert_not_called()
        execute.assert_not_called()
        frozen = (self.out / "batch_plan.json").read_bytes()
        with patch.object(evaluator, "execute_cases", side_effect=self.fake_cases):
            self.assertEqual(driver.main(["--out", str(self.out), "--resume"]), 0)
            first = runner.load_document(self.out / "evaluation/evaluation.json")
            self.assertTrue(first["complete"])
            self.assertEqual(driver.main(["--out", str(self.out), "--resume"]), 0)
        history = sorted((self.out / "evaluation/invocations").glob("*.json"))
        resumed = runner.load_document(history[-1])
        self.assertEqual(resumed["executed"], 0)
        self.assertEqual(resumed["resumed"], 28)
        self.assertEqual((self.out / "batch_plan.json").read_bytes(), frozen)
        report = runner.load_document(self.out / "batch_results.json")
        self.assertTrue(report["complete"])
        self.assertEqual(len(report["submissions"]), 4)
        self.assertEqual(report["submissions"][-1]["status"], "rejected")
        self.assertEqual(report["heuristics"][1]["eligible_runs"], 14)
        self.assertFalse(report["ranking_exported"])

    def test_interruption_exports_pending_groups_without_scores_then_resumes(self):
        self.assertEqual(driver.main(self.argv + ["--dry-run"]), 0)

        def interrupted(out, jobs, workers, **kwargs):
            results = self.fake_cases(out, jobs[:2], workers)
            runner.STOP.set()
            return results

        with patch.object(evaluator, "execute_cases", side_effect=interrupted):
            self.assertEqual(driver.main(["--out", str(self.out), "--resume"]), 130)
        report = runner.load_document(self.out / "batch_results.json")
        self.assertFalse(report["complete"])
        self.assertEqual(len(report["pending_job_ids"]), 26)
        self.assertEqual(runner.load_document(self.out / "evaluation/evaluation.json")["policies"], {})
        runner.STOP.clear()
        with patch.object(evaluator, "execute_cases", side_effect=self.fake_cases):
            self.assertEqual(driver.main(["--out", str(self.out), "--resume"]), 0)
        self.assertTrue(runner.load_document(self.out / "batch_results.json")["complete"])

    def test_changed_batch_resources_suite_or_driver_cannot_resume(self):
        self.assertEqual(driver.main(self.argv + ["--dry-run"]), 0)
        with patch.object(evaluator, "execute_cases") as execute:
            for extra in (["--workers", "1"], ["--suite", "train"], ["--binary", str(self.root / "other")]):
                self.fail_cli(["--out", str(self.out), "--resume", *extra])
            self.source.write_bytes(self.source.read_bytes() + b"\n")
            self.fail_cli([str(self.source), "--out", str(self.out), "--resume"])
            saved = runner.load_document(self.out / "batch_plan.json")
            saved["driver_source_sha256"] = "changed"
            runner.write_json(self.out / "batch_plan.json", saved)
            self.fail_cli(["--out", str(self.out), "--resume"])
        execute.assert_not_called()

    def test_all_frozen_assets_are_audited_before_execution(self):
        self.assertEqual(driver.main(self.argv + ["--dry-run"]), 0)
        frozen = runner.load_document(self.out / "batch_plan.json")
        with patch.object(evaluator, "execute_cases") as execute:
            for name in frozen["assets_sha256"]:
                path = self.out / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                self.fail_cli(["--out", str(self.out), "--resume"])
                path.write_bytes(original)
        execute.assert_not_called()

    def test_capacity_and_driver_changes_fail_before_expensive_replanning(self):
        self.assertEqual(driver.main(self.argv + ['--dry-run']), 0)
        capacity = runner.resource_capacity()
        capacity['memory_total_bytes'] = (capacity.get('memory_total_bytes') or 0) + 1024**3
        with patch.object(driver, 'prepare_batch') as prepare:
            with patch.object(runner, 'resource_capacity', return_value=capacity):
                self.fail_cli(['--out', str(self.out), '--resume'])
            saved = runner.load_document(self.out / 'batch_plan.json')
            saved['driver_source_sha256'] = 'changed'
            runner.write_json(self.out / 'batch_plan.json', saved)
            self.fail_cli(['--out', str(self.out), '--resume'])
        prepare.assert_not_called()

    def test_corrupt_completed_result_blocks_all_new_jobs(self):
        with patch.object(evaluator, "execute_cases", side_effect=self.fake_cases):
            self.assertEqual(driver.main(self.argv), 0)
        result = next((self.out / "evaluation/jobs").glob("*/attempt_1/result.json"))
        result.write_text("{}", encoding="utf-8")
        with patch.object(evaluator, "execute_cases") as execute:
            self.fail_cli(["--out", str(self.out), "--resume"])
        execute.assert_not_called()

    def test_reuse_requires_resume_and_output_must_stay_under_results(self):
        self.assertEqual(driver.main(self.argv + ["--dry-run"]), 0)
        with patch.object(evaluator, "execute_cases") as execute:
            self.fail_cli(self.argv)
            self.fail_cli([str(self.source), "--out", str(self.root)])
            self.fail_cli([str(self.source), "--out", str(self.root.parent / "outside")])
            self.fail_cli(["--out", str(self.root / "missing"), "--resume"])
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
