"""Exercise equivalence, phase handling, log extraction, and invalid-input failures."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/verify_qasm.py"


def qasm(gates="", qubits=1):
    return f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[{qubits}];\n{gates}\n'


class VerificationTests(unittest.TestCase):
    def run_check(self, original, optimized, *options):
        with tempfile.TemporaryDirectory() as directory:
            original_path = Path(directory) / "original.qasm"
            optimized_path = Path(directory) / "optimized.txt"
            original_path.write_text(original, encoding="utf-8")
            optimized_path.write_text(optimized, encoding="utf-8")
            return subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    str(original_path),
                    str(optimized_path),
                    *options,
                ],
                cwd=directory,
                text=True,
                capture_output=True,
                check=False,
            )

    def test_cancellation_with_entangling_gates(self):
        result = self.run_check(
            qasm("h q[0]; cx q[0],q[1]; cx q[0],q[1]; h q[0];", 2),
            qasm("", 2),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS", result.stdout)

    def test_global_phase_is_allowed(self):
        result = self.run_check(qasm(), qasm("x q[0]; z q[0]; x q[0]; z q[0];"))
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_relative_phase_is_rejected(self):
        # I and Z have identical basis-state probabilities but different computations.
        result = self.run_check(qasm(), qasm("z q[0];"))
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("FAIL", result.stdout)

    def test_qalm_log_extraction(self):
        result = self.run_check(
            qasm(), "Best cost: 0\nOptimized graph:\n" + qasm(), "--from-log"
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_log_without_a_circuit_is_an_error(self):
        result = self.run_check(
            qasm(), "Search terminated before printing QASM", "--from-log"
        )
        self.assertEqual(result.returncode, 2)

    def test_measurement_is_not_silently_ignored(self):
        result = self.run_check(qasm(), qasm("measure q[0] -> c[0];"))
        self.assertEqual(result.returncode, 2)

    def test_different_qubit_counts_fail(self):
        result = self.run_check(qasm(), qasm("", 2))
        self.assertEqual(result.returncode, 1)

    def test_size_limit_applies_before_simulation(self):
        result = self.run_check(qasm("", 9), qasm("", 9))
        self.assertEqual(result.returncode, 2)
        self.assertIn("--max-qubits", result.stderr)

    def test_invalid_tolerance_is_rejected(self):
        result = self.run_check(qasm(), qasm(), "--tolerance", "nan")
        self.assertEqual(result.returncode, 2)

    def test_parameter_attributes_are_not_evaluated(self):
        result = self.run_check(qasm(), qasm("rz((1).__class__) q[0];"))
        self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
