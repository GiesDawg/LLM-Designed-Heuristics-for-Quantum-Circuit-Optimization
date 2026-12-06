"""Numerically compare two small unitary OpenQASM 2 circuits up to global phase.

The optimized input may also be a QALM log when --from-log is supplied.
Uses the artifact's parser and simulator, comparing every computational basis
state with one shared phase. Exit codes: 0 = PASS, 1 = FAIL, 2 = input/setup error.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import re
import sys
import tempfile


def validate_expression(expression: str) -> None:
    """Restrict the expressions evaluated by the upstream parser to arithmetic."""
    tree = ast.parse(expression, mode="eval")
    allowed = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Name,
        ast.Load,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.UAdd,
        ast.USub,
        ast.Call,
    )
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"unsupported angle expression: {expression!r}")
        if isinstance(node, ast.Constant) and type(node.value) not in (int, float):
            raise ValueError("rotation angles must contain numeric constants")
        if isinstance(node, ast.Name) and node.id not in {"pi", "sqrt", "sin", "cos"}:
            raise ValueError(f"unknown angle name: {node.id}")
        if isinstance(node, ast.Call) and (
            not isinstance(node.func, ast.Name)
            or node.func.id not in {"sqrt", "sin", "cos"}
            or len(node.args) != 1
            or node.keywords
        ):
            raise ValueError("only sqrt, sin, and cos with one argument are supported")


def read_qasm(path: Path, from_log: bool = False) -> str:
    """Extract one circuit and reject unsupported statements before artifact parsing."""
    text = path.read_text(encoding="utf-8-sig")
    if from_log:
        headers = list(re.finditer(r"(?m)^\s*OPENQASM\s+2\.0\s*;", text))
        if len(headers) != 1:
            raise ValueError(f"{path}: expected one OPENQASM 2.0 circuit in the log")
        text = text[headers[0].start() :]
    text = re.sub(r"//[^\n]*", "", text)
    statements = text.split(";")
    if statements[-1].strip():
        raise ValueError(
            f"{path}: unterminated QASM statement or text after the circuit"
        )
    statements = [
        statement.strip() for statement in statements[:-1] if statement.strip()
    ]
    if not statements or not re.fullmatch(r"OPENQASM\s+2\.0", statements[0]):
        raise ValueError(
            f"{path}: expected OPENQASM 2.0; use --from-log for QALM output"
        )
    for statement in statements[1:]:
        if re.fullmatch(r'include\s+"qelib1\.inc"', statement):
            continue
        if re.fullmatch(r"[qc]reg\s+\w+\s*\[\s*\d+\s*\]", statement):
            continue
        gate = re.fullmatch(r"([a-z][a-z0-9_]*)\s*(?:\((.*)\))?\s+(.+)", statement)
        if gate is None or gate[1] in {
            "measure",
            "reset",
            "if",
            "gate",
            "opaque",
            "include",
        }:
            raise ValueError(
                f"{path}: unsupported unitary QASM statement: {statement!r}"
            )
        if not re.fullmatch(
            r"\w+\s*\[\s*\d+\s*\](?:\s*,\s*\w+\s*\[\s*\d+\s*\])*", gate[3]
        ):
            raise ValueError(f"{path}: expected indexed qubit arguments: {statement!r}")
        if gate[2] is not None:
            validate_expression(gate[2])
    return text


def load_circuit(text, parse, fixed_gates, np):
    # The artifact parser accepts a filename rather than QASM text.
    with tempfile.TemporaryDirectory(prefix="qalm-verify-") as directory:
        path = Path(directory) / "circuit.qasm"
        path.write_text(text, encoding="utf-8")
        n, operations = parse(str(path))
    if n < 1:
        raise ValueError("a circuit must declare at least one qubit")
    for op, params, qubits in operations:
        expected_qubits = 2 if op == "cx" else 1
        expected_params = 1 if op in {"rx", "ry", "rz", "u1", "p"} else 0
        if op not in fixed_gates and op not in {"cx", "rx", "ry", "rz", "u1", "p"}:
            raise ValueError(f"unsupported gate: {op}")
        if len(qubits) != expected_qubits or len(set(qubits)) != expected_qubits:
            raise ValueError(f"{op}: expected {expected_qubits} distinct qubits")
        if len(params) != expected_params or not all(np.isfinite(p) for p in params):
            raise ValueError(
                f"{op}: expected {expected_params} finite angle parameters"
            )
        if any(q < 0 or q >= n for q in qubits):
            raise ValueError(f"{op}: qubit index outside circuit")
    return n, operations


def full_basis_error(n, original, optimized, simulate, np):
    """Compare all columns with one shared phase; callers must bound n first."""
    size = 2**n

    def unitary(operations):
        matrix = np.empty((size, size), dtype=complex)
        for column in range(size):
            state = np.zeros(size, dtype=complex)
            state[column] = 1
            matrix[:, column] = simulate(n, operations, state)
        return matrix

    u, w = unitary(original), unitary(optimized)
    # One phase must align the entire unitary. Choosing a separate phase for
    # each column would hide relative-phase errors between computational states.
    overlap = np.vdot(u, w)
    phase = overlap / abs(overlap) if abs(overlap) else 1.0
    return float(np.max(np.abs(w - phase * u)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path, help="original OpenQASM 2 circuit")
    parser.add_argument("optimized", type=Path, help="optimized QASM file or QALM log")
    parser.add_argument(
        "--from-log", action="store_true", help="extract optimized QASM from a QALM log"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-8,
        help="maximum absolute matrix-entry error (default: 1e-8)",
    )
    parser.add_argument(
        "--max-qubits",
        type=int,
        default=8,
        help="full-matrix size limit, from 1 to 12 (default: 8)",
    )
    args = parser.parse_args(argv)
    if not 0 < args.tolerance < 1:
        parser.error("--tolerance must be finite and between 0 and 1")
    if not 1 <= args.max_qubits <= 12:
        parser.error("--max-qubits must be between 1 and 12")

    try:
        import numpy as np

        harness = (
            Path(__file__).resolve().parents[1] / "qalm-course-artifact/repro/harness"
        )
        if not (harness / "verify.py").is_file():
            raise ValueError(f"artifact verifier not found at {harness}")
        sys.path.insert(0, str(harness))
        from verify import FIXED, parse, simulate

        original_text = read_qasm(args.original)
        optimized_text = read_qasm(args.optimized, args.from_log)
        n, original = load_circuit(original_text, parse, FIXED, np)
        m, optimized = load_circuit(optimized_text, parse, FIXED, np)
        if n != m:
            print(f"FAIL: qubit counts differ ({n} versus {m})")
            return 1
        if n > args.max_qubits:
            raise ValueError(
                f"{n} qubits exceeds --max-qubits={args.max_qubits}; full matrices grow as 4**n. "
                "Use the artifact's statevector verifier for larger circuits."
            )

        size = 2**n

        error = full_basis_error(n, original, optimized, simulate, np)
        original_cx = sum(op == "cx" for op, _, _ in original)
        optimized_cx = sum(op == "cx" for op, _, _ in optimized)
        print(f"Original:  {len(original)} gates, {original_cx} CX, {n} qubits")
        print(f"Optimized: {len(optimized)} gates, {optimized_cx} CX, {n} qubits")
        print(f"Compared all {size} basis states with one shared global phase")
        print(
            f"Maximum matrix-entry error: {error:.3e} (tolerance {args.tolerance:.3e})"
        )
        if np.isfinite(error) and error <= args.tolerance:
            print("PASS: circuits are numerically equivalent up to global phase")
            return 0
        print("FAIL: circuits differ at the requested tolerance")
        return 1
    except ModuleNotFoundError as exc:
        print(
            f"ERROR: missing dependency {exc.name!r}; run: python -m pip install numpy pyyaml",
            file=sys.stderr,
        )
        return 2
    except (
        OSError,
        ValueError,
        SyntaxError,
        KeyError,
        AttributeError,
        IndexError,
        TypeError,
        ArithmeticError,
        MemoryError,
        RecursionError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
