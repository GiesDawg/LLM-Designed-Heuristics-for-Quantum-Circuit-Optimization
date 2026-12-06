"""Policy boundaries, checkpoint integrity and optional real C++ engine tests."""
import copy
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import sysconfig
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_heuristic as runner
from qalm_policy import DEFAULT, audit_checkpoints, compile_policy, qasm_depth
from experiment_support import verify_final, write_json


class PolicyContractTests(unittest.TestCase):
    def setUp(self):
        self.config = runner.load_document(
            ROOT / "tests/fixtures/configs/phase2_default_v1.json"
        )
        self.config.update(
            schema_version=2, policy_id="phase3_test", policy={"kind": "default"}
        )

    def test_default_policy_and_static_arguments(self):
        config = runner.validate_config(self.config)
        self.assertEqual(config["policy"], DEFAULT)
        old = {**config, "schema_version": 1}
        old.pop("policy")
        args = (
            [{"name": "probe", "input_path": "input"}],
            {},
            {},
            "hash",
            Path("binary"),
            Path("artifact"),
        )
        self.assertEqual(
            runner.make_jobs(config, *args)[0]["argv"],
            runner.make_jobs(old, *args)[0]["argv"],
        )
        self.assertNotEqual(runner.timing_protocol(config), runner.timing_protocol(old))

    def test_invalid_fields_values_caps_and_default_edits(self):
        cases = [
            {"kind": "code"},
            {"kind": "random", "objective": "cx"},
            {"kind": "random", "gate_weight": float("nan")},
            {"kind": "stall", "stall_s": 0},
            {"kind": "stall", "max_k": 2},
            {"kind": "stall", "max_pool": True},
            {"kind": "random", "growth": 0.06},
            {"kind": "random", "growing_weight": 0},
            {"kind": "random", "exploit_every": 9},
            {"kind": "default", "cx_weight": 1},
            {"kind": "default", "stall_s": 3},
        ]
        for policy in cases:
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                runner.validate_config({**self.config, "policy": policy})
        with self.assertRaises(ValueError):
            runner.validate_config({**self.config, "schema_version": 1})

    def test_policy_and_timing_are_in_job_identity(self):
        config = runner.validate_config(self.config)
        args = (
            [{"name": "probe", "input_path": "input"}],
            {},
            {},
            "hash",
            Path("binary"),
            Path("artifact"),
        )
        job = runner.make_jobs(config, *args)[0]
        changed = copy.deepcopy(config)
        changed["policy"] = {**DEFAULT, "kind": "random", "random_weight": 1}
        other = runner.make_jobs(changed, *args)[0]
        self.assertNotEqual(job["job_id"], other["job_id"])
        self.assertEqual(job["argv"], other["argv"])

    def test_canonical_numeric_wire_format(self):
        compiled = compile_policy(DEFAULT)
        self.assertEqual(
            compiled, compile_policy(dict(reversed(list(DEFAULT.items()))))
        )
        self.assertIn("kind 0\n", compiled)
        self.assertIn("version 1\n", compiled)
        self.assertNotIn("default", compiled)


class CheckpointAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.config = runner.load_document(
            ROOT / "tests/fixtures/configs/phase2_default_v1.json"
        )
        self.config["budget_s"] = 1
        self.text = (
            'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\nh q[0];\n'
        )
        (self.directory / "checkpoint_0.qasm").write_text(self.text)
        (self.directory / "checkpoint_1.qasm").write_text(
            self.text[: self.text.index("h q")]
        )
        self.counts = runner.audit_qasm(self.directory / "checkpoint_0.qasm")
        self.rows = [
            {
                "version": 1,
                "sequence": 0,
                "path": "checkpoint_0.qasm",
                "elapsed_s": 0,
                "budget_s": 1,
                "objective": 2,
                "total": 2,
                "cx": 0,
                "depth": 2,
                "phase": "input",
            },
            {
                "version": 1,
                "sequence": 1,
                "path": "checkpoint_1.qasm",
                "elapsed_s": 0.5,
                "budget_s": 1,
                "objective": 0,
                "total": 0,
                "cx": 0,
                "depth": 0,
                "phase": "walk",
            },
        ]

    def audit(self):
        (self.directory / "checkpoints.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in self.rows)
        )
        return audit_checkpoints(
            self.directory, self.config, self.counts, runner.audit_qasm
        )

    def test_exact_snapshot_selection_and_orphan_ignored(self):
        (self.directory / "checkpoint_2.qasm").write_text("uncommitted late write")
        rows, chosen = self.audit()
        self.assertEqual(chosen.name, "checkpoint_1.qasm")
        self.assertEqual(len(rows), 2)
        self.assertEqual(qasm_depth(self.text + "x q[1]; cx q[0],q[1];"), 3)

    def test_late_nonfinite_out_of_order_and_missing_records(self):
        for value in (1, 1.1, -0.1, float("nan")):
            self.rows[1]["elapsed_s"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.audit()
        self.rows.clear()
        with self.assertRaises(ValueError):
            self.audit()

    def test_metrics_paths_budget_and_sequence_are_not_trusted(self):
        for key, value in (
            ("path", "../outside.qasm"),
            ("sequence", 8),
            ("depth", 1),
            ("total", 3),
            ("objective", 4),
            ("budget_s", 2),
            ("version", 2),
            ("version", True),
            ("budget_s", True),
        ):
            original = self.rows[1][key]
            self.rows[1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.audit()
            self.rows[1][key] = original

    def test_weighted_objective_is_recomputed_from_the_snapshot(self):
        self.config["params"]["cost_mode"] = 1
        (self.directory / "checkpoint_0.qasm").write_text(
            self.text + "cx q[0],q[1]; cx q[0],q[1];\n"
        )
        self.counts = runner.audit_qasm(self.directory / "checkpoint_0.qasm")
        self.rows[0].update(total=4, cx=2, depth=4, objective=22)
        self.assertEqual(self.audit()[0][0]["objective"], 22)
        self.rows[0]["objective"] = 4
        with self.assertRaises(ValueError):
            self.audit()


@unittest.skipUnless(
    sys.platform == "linux" and os.environ.get("QALM_PHASE3_BUILD"),
    "requires preserved phase 3 Linux build",
)
class PolicyEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.out = Path(os.environ.get("QALM_PHASE3_RESULTS", cls.temp.name)).resolve()
        cls.out.mkdir(parents=True, exist_ok=True)
        cls.bundle = Path(os.environ["QALM_PHASE3_BUILD"]).resolve()
        cls.env = runner.runtime_environment(cls.bundle / "test_greedy_k_ablation")
        cls.ecc = ROOT / "qalm-course-artifact" / runner.ECC
        cls.probe = cls.out / "probe"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                str(ROOT / "tests/qalm_phase3_probe.cpp"),
                "-I" + str(ROOT / "qalm-course-artifact/src"),
                "-I" + str(ROOT / "qalm-course-artifact/src/quartz"),
                "-I" + sysconfig.get_path("include"),
                "-L" + str(cls.bundle),
                "-lquartz_runtime",
                "-L" + sysconfig.get_config_var("LIBDIR"),
                "-lpython3.11",
                "-o",
                str(cls.probe),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cls.empty = cls.out / "empty.qasm"
        cls.empty.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n')
        cls.tiny = cls.out / "tiny.qasm"
        cls.tiny.write_text(
            cls.empty.read_text() + "h q[0]; h q[0]; cx q[0],q[1]; cx q[0],q[1];\n"
        )
        cls.single = cls.out / "single.qasm"
        cls.single.write_text(cls.empty.read_text() + "h q[0];\n")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def probe_run(self, circuit, mode, label):
        dest = self.out / label
        dest.mkdir()
        env = dict(self.env, QALM_TELEMETRY=str(dest / "telemetry.jsonl"))
        result = subprocess.run(
            [str(self.probe), str(circuit), str(self.ecc), mode, str(dest)],
            env=env,
            capture_output=True,
            text=True,
            timeout=40,
        )
        (dest / "stdout.log").write_text(result.stdout)
        (dest / "stderr.log").write_text(result.stderr)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout, dest

    def test_default_fixed_work_parity_duplicates_and_equivalence(self):
        legacy, _ = self.probe_run(self.tiny, "legacy", "legacy")
        current, dest = self.probe_run(self.tiny, "default", "default")
        self.assertEqual(
            legacy[legacy.index("OPENQASM") :], current[current.index("OPENQASM") :]
        )
        events = [
            json.loads(s) for s in (dest / "telemetry.jsonl").read_text().splitlines()
        ]
        end = events[-1]
        self.assertGreater(end["duplicates"], 0)
        self.assertEqual(end["attempted"], 9011)
        self.assertEqual(end["accepted_rewrites"], 4)
        self.verify_snapshots(self.tiny, dest)

    def verify_snapshots(self, circuit, dest):
        for line in (dest / "checkpoints.jsonl").read_text().splitlines():
            record = json.loads(line)
            verdict = verify_final(circuit, dest / record["path"], 1708)
            self.assertIn(verdict["verdict"], {"pass", "pass_rounding"})

    def test_seeded_decision_sequences(self):
        a, _ = self.probe_run(self.tiny, "decisions", "decisions_a")
        b, _ = self.probe_run(self.tiny, "decisions", "decisions_b")
        self.assertEqual(
            re.findall(r"ACTION \d+ \d+", a), re.findall(r"ACTION \d+ \d+", b)
        )
        self.assertEqual(len(re.findall("ACTION", a)), 100)
        c, _ = self.probe_run(self.tiny, "decisions_other", "decisions_c")
        self.assertNotEqual(
            re.findall(r"ACTION \d+ \d+", a), re.findall(r"ACTION \d+ \d+", c)
        )

    def test_empty_queue_no_rules_and_no_applicable_rewrite(self):
        for circuit, mode in (
            (self.empty, "default"),
            (self.single, "no_rules"),
            (self.single, "inapplicable"),
        ):
            _, dest = self.probe_run(circuit, mode, mode + "_edge")
            self.verify_snapshots(circuit, dest)

    def test_random_policy_transforms_with_same_engine(self):
        _, dest = self.probe_run(self.tiny, "random", "random")
        self.verify_snapshots(self.tiny, dest)

    def test_deferred_exploitation_and_empty_queue_restart(self):
        for mode in ("deferred", "restart"):
            _, dest = self.probe_run(self.tiny, mode, mode)
            self.verify_snapshots(self.tiny, dest)
            if mode == "deferred":
                events = [
                    json.loads(s)
                    for s in (dest / "telemetry.jsonl").read_text().splitlines()
                ]
                self.assertEqual(events[-1]["roqc_calls"], 0)

    def test_stall_schedule_acceptance_and_persistent_state(self):
        self.probe_run(self.tiny, "schedule", "schedule")

    def test_priority_ties_and_shrink(self):
        self.probe_run(self.tiny, "priority", "priority")

    def test_actual_late_roqc_is_discarded(self):
        circuit = ROOT / "qalm-course-artifact/circuit/nam_circs/mod_mult_55.qasm"
        _, dest = self.probe_run(circuit, "late_roqc", "late_roqc")
        events = [
            json.loads(s)
            for s in (dest / "policy_events.jsonl").read_text().splitlines()
        ]
        self.assertTrue(any(e.get("operation") == "after_roqc" for e in events))

    def test_invalid_native_policy_is_contained(self):
        compiled = compile_policy(DEFAULT)
        for index, bad in enumerate(
            (
                compiled + "unknown 1\n",
                compiled + "kind 1\n",
                compiled.replace("growth 0.05", "growth 0.06"),
                compiled.replace("gate_weight 1.0", "gate_weight nan"),
            )
        ):
            dest = self.out / f"invalid_{index}"
            dest.mkdir()
            path = dest / "policy.txt"
            path.write_text(bad)
            env = dict(self.env, QALM_POLICY=str(path), QALM_CHECKPOINT_DIR=str(dest))
            argv = [
                str(self.bundle / "test_greedy_k_ablation"),
                str(self.tiny),
                "probe",
                "1",
                "0",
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
                "7",
            ]
            result = subprocess.run(
                argv, env=env, capture_output=True, text=True, timeout=40
            )
            (dest / "stderr.log").write_text(result.stderr)
            self.assertEqual(result.returncode, 2)
            self.assertIn("QALM_POLICY_FAILURE", result.stderr)
            self.assertNotIn("Optimized graph:", result.stdout)

    def test_greedy_phase_checkpoint_equivalence(self):
        dest = self.out / "greedy_boundaries"
        dest.mkdir()
        policy = dest / "policy.txt"
        policy.write_text(compile_policy(DEFAULT))
        circuit = ROOT / "qalm-course-artifact/circuit/nam_circs/barenco_tof_3.qasm"
        env = dict(self.env, QALM_POLICY=str(policy), QALM_CHECKPOINT_DIR=str(dest))
        argv = [
            str(self.bundle / "test_greedy_k_ablation"),
            str(circuit),
            "probe",
            "1",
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
            "7",
        ]
        result = subprocess.run(
            argv, env=env, capture_output=True, text=True, timeout=40
        )
        (dest / "stdout.log").write_text(result.stdout)
        (dest / "stderr.log").write_text(result.stderr)
        self.assertEqual(result.returncode, 0, result.stderr)
        config = runner.load_document(
            ROOT / "configs/experiments/phase3_default_v1.json"
        )
        config["budget_s"] = 1
        records, _ = audit_checkpoints(
            dest, config, runner.audit_qasm(circuit), runner.audit_qasm
        )
        self.assertTrue(any(r["phase"].startswith("greedy") for r in records))
        self.verify_snapshots(circuit, dest)


if __name__ == "__main__":
    unittest.main()
