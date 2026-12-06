"""Phase 2 contract tests; Linux subprocess tests use a tiny fake optimizer.

The fake only tests supervision/resume/failure accounting, never QALM quality.
Real frozen-build pilots are recorded separately in the Phase 2 report.
"""
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_heuristic as runner


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.config = runner.load_document(
            ROOT / "tests/fixtures/configs/phase2_default_v1.json"
        )

    def test_default_parity_and_two_variants(self):
        frozen = runner.load_document(ROOT / "configs/heuristics/qalm_default_v1.json")
        config = runner.validate_config(self.config)
        self.assertEqual(config["params"], frozen["params"])
        rows = [{"name": "probe", "input_path": "input.qasm"}]
        job = runner.make_jobs(
            config, rows, {}, {}, "manifest", Path("binary"), Path("source")
        )[0]
        self.assertEqual(
            job["argv"],
            [
                "binary",
                "input.qasm",
                "probe",
                "60",
                "2",
                "1",
                "3",
                "1.5",
                "0",
                "0",
                "1",
                "0",
                runner.ECC,
                "0",
                "0",
                "0",
                "0",
            ],
        )
        for name in ("phase2_no_greedy_v1.yaml", "phase2_fixed_k3_v1.json"):
            candidate = runner.validate_config(
                runner.load_document(ROOT / "tests/fixtures/configs" / name)
            )
            self.assertNotEqual(candidate["params"], config["params"])

    def test_reject_invalid_types_fields_bounds_and_reserved_flags(self):
        changes = [
            ("extra", 1),
            ("schema_version", True),
            ("budget_s", 0),
            ("budget_s", 1.5),
            ("max_qubits", 21),
            ("seeds", [0, 0]),
            ("seeds", [True]),
            ("seeds", [-1]),
            ("seeds", [2**32]),
            ("policy_id", "../bad"),
            ("params.n_pool", 0),
            ("params.n_branch", 6),
            ("params.greedy_k", 4),
            ("params.fixed_k", 6),
            ("params.repeat_tol", float("nan")),
            ("params.repeat_tol", float("inf")),
            ("params.repeat_tol", 0.1),
            ("params.exp_increase", 2),
            ("params.two_way", 2),
            ("params.strictly_reducing", 2),
            ("params.local_only", True),
            ("params.unknown", 1),
            ("resources.workers", 5),
            ("resources.optimizer_threads", 2),
            ("resources.memory_limit_gib", 0),
            ("resources.unknown", 0),
        ]
        for key, value in changes:
            with self.subTest(key=key, value=value):
                config = copy.deepcopy(self.config)
                obj = config
                parts = key.split(".")
                for part in parts[:-1]:
                    obj = obj[part]
                obj[parts[-1]] = value
                with self.assertRaises(ValueError):
                    runner.validate_config(config)

    def test_default_name_is_immutable(self):
        self.config["params"]["n_pool"] = 2
        with self.assertRaisesRegex(ValueError, "immutable"):
            runner.validate_config(self.config)

    def test_missing_params_and_duplicate_document_fields(self):
        del self.config["params"]["enqueue"]
        with self.assertRaises(ValueError):
            runner.validate_config(self.config)
        with tempfile.TemporaryDirectory() as d:
            for suffix, content in (
                (".json", '{"a": 1, "a": 2}'),
                (".yaml", "a: 1\na: 2\n"),
            ):
                path = Path(d) / ("config" + suffix)
                path.write_text(content)
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    runner.load_document(path)

    def test_job_identity_covers_all_provenance(self):
        config = runner.validate_config(self.config)
        row = {"name": "probe", "input_path": "a.qasm", "sha256": "input"}
        base = [
            config,
            [row],
            {"binary": "a", "library": "b", "ecc": "c"},
            {"verifier": "v1"},
            "manifest",
            Path("binary"),
            Path("artifact"),
        ]
        identity = runner.make_jobs(*base)[0]["job_id"]
        changes = [
            (0, "budget_s", 10),
            (0, "policy_id", "another"),
            (0, "split_id", "other"),
            (2, "binary", "changed"),
            (2, "library", "changed"),
            (2, "ecc", "changed"),
            (3, "verifier", "v2"),
        ]
        for index, key, value in changes:
            args = copy.deepcopy(base)
            args[index][key] = value
            self.assertNotEqual(identity, runner.make_jobs(*args)[0]["job_id"])
        for key, value in (
            ("workers", 2),
            ("memory_limit_gib", 4),
            ("watchdog_allowance_s", 30),
        ):
            args = copy.deepcopy(base)
            args[0]["resources"][key] = value
            self.assertNotEqual(identity, runner.make_jobs(*args)[0]["job_id"])
        args = copy.deepcopy(base)
        args[0]["seeds"] = [1]
        self.assertNotEqual(identity, runner.make_jobs(*args)[0]["job_id"])
        args = copy.deepcopy(base)
        args[1][0]["sha256"] = "changed"
        self.assertNotEqual(identity, runner.make_jobs(*args)[0]["job_id"])


class InputAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "input.qasm"

    def audit(self, source):
        self.path.write_text('OPENQASM 2.0; include "qelib1.inc"; ' + source)
        return runner.audit_qasm(self.path)

    def test_declared_idle_qubits_are_not_removed(self):
        self.assertEqual(self.audit("qreg a[19]; qreg b[1]; x b[0];")["n_qubits"], 20)
        with self.assertRaisesRegex(ValueError, "declared qubits"):
            self.audit("qreg q[21]; h q[0];")

    def test_bad_and_nonunitary_inputs_are_rejected(self):
        for source in (
            "qreg q[2]; measure q[0] -> c[0];",
            "qreg q[2]; reset q[0];",
            "qreg q[2]; cx q[0],q[0];",
            "qreg q[2]; cx q[0],q[00];",
            "qreg q[2]; h q[2];",
            "qreg q[2]; h unknown[0];",
            "qreg q[2]; qreg q[1];",
            "qreg q[2]; swap q[0],q[1];",
            "qreg q[2]; rz(1e999) q[0];",
            "qreg q[2]; rz(1/0) q[0];",
            "qreg q[2]; h(1) q[0];",
            "qreg q[2]; rz q[0];",
            "qreg q[1]; h q[0]; qreg r[1];",
        ):
            with self.subTest(source=source), self.assertRaises(
                (ValueError, ArithmeticError)
            ):
                self.audit(source)

    def test_manifest_hash_counts_split_and_path_audits(self):
        config = runner.validate_config(
            runner.load_document(ROOT / "tests/fixtures/configs/phase2_default_v1.json")
        )
        manifest = runner.load_document(
            ROOT / "benchmarks/manifests/phase1_development_v1.json"
        )
        rows = runner.select_inputs(
            manifest, config, runner.ARTIFACT, ["S26:barenco_tof_3"]
        )
        self.assertEqual(len(rows), 1)
        for key, value in (
            ("sha256", "0" * 64),
            ("total", "999"),
            ("path", "../README.md"),
        ):
            bad = copy.deepcopy(manifest)
            bad["circuits"][2][key] = value
            with self.assertRaises(ValueError):
                runner.select_inputs(bad, config, runner.ARTIFACT, ["barenco_tof_3"])
        with self.assertRaises(ValueError):
            runner.select_inputs(
                manifest, {**config, "split_id": "wrong"}, runner.ARTIFACT, []
            )
        with self.assertRaises(ValueError):
            runner.select_inputs(manifest, config, runner.ARTIFACT, ["unknown"])


@unittest.skipUnless(
    sys.platform == "linux", "Linux process supervision/resource policy"
)
class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "local_results")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / "input.qasm"
        self.input.write_text(
            'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; h q[0];\n'
        )
        self.binary = self.root / "optimizer"
        # This small executable isolates supervisor failures from the optimizer:
        # each mode produces one controlled exit, resource or output condition.
        self.binary.write_text(
            "#!/usr/bin/env python3\nimport sys,time,pathlib,json\n"
            "mode = sys.argv[1]\n"
            "if mode == 'sleep': time.sleep(10)\n"
            "if mode == 'memory': bytearray(2*1024**3)\n"
            "if mode == 'delay':\n"
            " with open(sys.argv[3], 'a') as f: f.write(json.dumps([time.time(),1])+'\\n')\n"
            " time.sleep(0.5)\n"
            " with open(sys.argv[3], 'a') as f: f.write(json.dumps([time.time(),-1])+'\\n')\n"
            "print('Seed: 0', flush=True)\n"
            "if mode == 'crash': sys.exit(3)\n"
            "if mode == 'missing': sys.exit(0)\n"
            "print(pathlib.Path(sys.argv[2]).read_text(), flush=True)\n"
            "if mode == 'wrong': print('x q[0];', flush=True)\n"
            "if mode == 'invalid': print('z q[0];', flush=True)\n"
        )
        self.binary.chmod(0o755)
        (self.root / "libquartz_runtime.so").write_text("fake")
        (self.root / runner.ECC).parent.mkdir()
        (self.root / runner.ECC).write_text("{}")
        self.config = runner.validate_config(
            runner.load_document(ROOT / "tests/fixtures/configs/phase2_default_v1.json")
        )
        self.config.update(budget_s=1, seeds=[0])
        self.config["resources"]["watchdog_allowance_s"] = 1

    def job(self, mode="ok"):
        return {
            "job_id": runner.digest({"mode": mode, "config": self.config}),
            "binary": str(self.binary),
            "input_path": str(self.input),
            "cwd": str(self.root),
            "argv": [str(self.binary), mode, str(self.input)],
            "identity": {
                "config": self.config,
                "seed": 0,
                "ecc": runner.ECC,
                "input": {
                    "name": "fake",
                    "sha256": runner.sha(self.input),
                    "counts": runner.audit_qasm(self.input),
                },
                "build": {
                    "binary_sha256": runner.sha(self.binary),
                    "library_sha256": runner.sha(self.root / "libquartz_runtime.so"),
                    "ecc_sha256": runner.sha(self.root / runner.ECC),
                },
            },
        }

    def test_success_resume_and_tamper_detection(self):
        runner.STOP.clear()
        job = self.job()
        first = runner.launch_job(self.root / "campaign", job)
        self.assertEqual(first["status"], "ok")
        self.assertFalse(first["resumed"])
        second = runner.launch_job(self.root / "campaign", job)
        self.assertTrue(second["resumed"])
        jobdir = self.root / "campaign/jobs" / job["job_id"]
        attempt = next((jobdir / "attempts").iterdir())
        result = runner.load_document(attempt / "result.json")
        self.assertGreater(result["process"]["peak_rss_kib"], 0)
        self.assertIn("cpu_user_s", result["process"])
        self.assertEqual(result["verification"]["verdict"], "pass")
        self.assertFalse(result["scoring_eligible"])
        (attempt / "final.qasm").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "changed or missing"):
            runner.launch_job(self.root / "campaign", job)

    def test_crash_timeout_missing_and_invalid_output_are_retained(self):
        runner.STOP.clear()
        expected = {
            "crash": "optimizer_failed",
            "sleep": "timeout",
            "wrong": "verification_failed",
            "missing": "verification_failed",
            "invalid": "verification_failed",
        }
        for mode, status in expected.items():
            with self.subTest(mode=mode):
                job = self.job(mode)
                result = runner.launch_job(self.root / "campaign", job)
                self.assertEqual(result["status"], status)
                self.assertTrue(
                    runner.launch_job(self.root / "campaign", job)["resumed"]
                )
                if mode == "wrong":
                    done = runner.load_document(
                        self.root / "campaign/jobs" / job["job_id"] / "done.json"
                    )
                    saved = runner.load_document(
                        self.root
                        / "campaign/jobs"
                        / job["job_id"]
                        / done["attempt"]
                        / "result.json"
                    )
                    self.assertEqual(saved["verification"]["verdict"], "fail")

    def test_bounded_concurrency_and_campaign_resume_identity(self):
        self.config["resources"]["workers"] = 2
        jobs = []
        events = self.root / "events.jsonl"
        for i in range(4):
            job = self.job("delay")
            job["job_id"] = runner.digest([job["job_id"], i])
            job["argv"].append(str(events))
            jobs.append(job)
        config_path = ROOT / "tests/fixtures/configs/phase2_default_v1.json"
        manifest_path = ROOT / "benchmarks/manifests/phase1_development_v1.json"
        campaign = self.root / "bounded"
        with patch.object(runner, "RESULTS", self.root):
            self.assertEqual(
                runner.execute_campaign(
                    campaign, self.config, jobs, False, config_path, manifest_path
                ),
                0,
            )
            count, peak = 0, 0
            for _, delta in sorted(
                json.loads(s) for s in events.read_text().splitlines()
            ):
                count += delta
                peak = max(peak, count)
            self.assertEqual(count, 0)
            self.assertEqual(peak, 2)
            self.assertEqual(
                runner.execute_campaign(
                    campaign, self.config, jobs, True, config_path, manifest_path
                ),
                0,
            )
            summary = runner.load_document(campaign / "summary.json")
            self.assertEqual((summary["executed"], summary["resumed"]), (0, 4))
            changed = copy.deepcopy(self.config)
            changed["budget_s"] = 2
            with self.assertRaisesRegex(ValueError, "identity changed"):
                runner.execute_campaign(
                    campaign, changed, jobs, True, config_path, manifest_path
                )
            (campaign / "plan.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                runner.execute_campaign(
                    campaign, self.config, jobs, True, config_path, manifest_path
                )

    def test_campaign_lock_excludes_another_coordinator(self):
        with runner.campaign_lock(self.root):
            with self.assertRaisesRegex(ValueError, "already running"):
                with runner.campaign_lock(self.root):
                    self.fail("must not acquire a second lock")

    def test_partial_attempt_is_preserved_and_rerun(self):
        runner.STOP.clear()
        job = self.job()
        old = self.root / "campaign/jobs" / job["job_id"] / "attempts/0001_interrupted"
        old.mkdir(parents=True)
        (old / "optimizer.stdout.log").write_text("partial evidence")
        self.assertEqual(runner.launch_job(self.root / "campaign", job)["status"], "ok")
        self.assertEqual((old / "optimizer.stdout.log").read_text(), "partial evidence")
        self.assertEqual(len(list(old.parent.iterdir())), 2)

    def test_memory_limit_is_enforced_without_allocating_two_gib(self):
        runner.STOP.clear()
        self.config["resources"]["memory_limit_gib"] = 1
        job = self.job("memory")
        self.assertEqual(
            runner.launch_job(self.root / "campaign", job)["status"], "optimizer_failed"
        )
        attempt = next(
            (self.root / "campaign/jobs" / job["job_id"] / "attempts").iterdir()
        )
        self.assertIn("MemoryError", (attempt / "optimizer.stderr.log").read_text())

    def test_worker_terminates_child_when_coordinator_disappears(self):
        # Parent-death handling is tested using a sacrificial coordinator process.
        request = self.job("sleep")
        dest = self.root / "orphan_attempt"
        dest.mkdir()
        request["attempt_dir"] = str(dest)
        request_path = dest / "request.json"
        request_path.write_text(json.dumps(request))
        code = (
            "import json,os,pathlib,subprocess,sys,time; "
            "p=pathlib.Path(sys.argv[1]); r=json.loads(p.read_text()); "
            "r['parent_pid']=os.getpid(); p.write_text(json.dumps(r)); "
            "w=subprocess.Popen([sys.executable,sys.argv[2],str(p)]); "
            "print(w.pid,flush=True); time.sleep(30)"
        )
        parent = subprocess.Popen(
            [
                sys.executable,
                "-c",
                code,
                str(request_path),
                str(ROOT / "scripts/heuristic_worker.py"),
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            worker_pid = int(parent.stdout.readline())
            children = Path(f"/proc/{worker_pid}/task/{worker_pid}/children")
            deadline = time.monotonic() + 5
            child_pids = []
            while time.monotonic() < deadline:
                if children.exists():
                    child_pids = children.read_text().split()
                    if child_pids:
                        break
                time.sleep(0.05)
            self.assertTrue(child_pids)
            parent.kill()
            parent.wait(timeout=5)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and any(
                Path(f"/proc/{p}").exists() for p in child_pids
            ):
                time.sleep(0.05)
            self.assertFalse(any(Path(f"/proc/{p}").exists() for p in child_pids))
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait()
            parent.stdout.close()


if __name__ == "__main__":
    unittest.main()
