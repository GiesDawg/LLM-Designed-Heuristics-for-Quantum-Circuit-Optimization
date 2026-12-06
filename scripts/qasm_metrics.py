"""Strict unitary Nam/OpenQASM 2 audit and shared logical DAG metrics.

Only indexed h/x/cx/rx/ry/rz, positive qreg/creg declarations before gates,
and qelib1.inc are accepted. No custom gates, broadcasts, barriers, conditions,
measurement or reset. Register order defines the simulator's flat wire order.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import sys

from verify_qasm import read_qasm

HARNESS = Path(__file__).resolve().parents[1] / "qalm-course-artifact/repro/harness"
sys.path.insert(0, str(HARNESS))
from qasm_count import count_text

VERSION = "nam_logical_dag_v1"


def analyze_text(text, max_qubits=20):
    """Validate supported QASM and count logical layers without simulating states."""
    # Validate each angle AST before evaluating it in the restricted namespace.
    from verify_qasm import validate_expression

    text = re.sub(r"//[^\n]*", "", text)
    statements = text.split(";")
    if statements[-1].strip() or not re.fullmatch(
        r"\s*OPENQASM\s+2\.0\s*", statements[0]
    ):
        raise ValueError("expected terminated OpenQASM 2.0")
    registers, classical, operations, active = {}, set(), [], set()
    last, cx_last, offsets = {}, {}, {}
    for statement in (s.strip() for s in statements[1:-1] if s.strip()):
        if re.fullmatch(r'include\s+"qelib1\.inc"', statement):
            continue
        decl = re.fullmatch(r"([qc])reg\s+(\w+)\s*\[\s*(\d+)\s*\]", statement)
        if decl:
            kind, name, size = decl.groups()
            size = int(size)
            if operations or name in registers or name in classical or size < 1:
                raise ValueError("late, duplicate or invalid register declaration")
            if kind == "c":
                classical.add(name)
            else:
                offsets[name] = sum(registers.values())
                registers[name] = size
                # Check before allocating per-wire structures.
                if sum(registers.values()) > max_qubits:
                    raise ValueError("declared qubits exceed the supported limit")
                for index in range(size):
                    last[offsets[name] + index] = cx_last[offsets[name] + index] = 0
            continue
        gate = re.fullmatch(r"(h|x|cx|rz|rx|ry)\s*(?:\((.*)\))?\s+(.+)", statement)
        if gate is None:
            raise ValueError(f"unsupported unitary statement: {statement}")
        op, angle, operands = gate.groups()
        if not re.fullmatch(
            r"\w+\s*\[\s*\d+\s*\](?:\s*,\s*\w+\s*\[\s*\d+\s*\])*", operands
        ):
            raise ValueError("expected indexed qubit operands")
        args = [
            (r, int(i)) for r, i in re.findall(r"(\w+)\s*\[\s*(\d+)\s*\]", operands)
        ]
        if len(args) != (2 if op == "cx" else 1) or len(set(args)) != len(args):
            raise ValueError("invalid gate arity")
        if any(r not in registers or i >= registers[r] for r, i in args):
            raise ValueError("qubit outside declared register")
        if (angle is not None) != (op in {"rx", "ry", "rz"}):
            raise ValueError("invalid gate parameters")
        params = []
        if angle is not None:
            if len(angle) > 1024:
                raise ValueError("angle expression too long")
            validate_expression(angle)
            value = eval(
                angle,
                {"__builtins__": {}},
                {"pi": math.pi, "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos},
            )
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("angle must be finite and real")
            params = [float(value)]
        # Registers share one flat wire space in declaration order. A gate is
        # one layer after the latest gate touching any of its operand wires.
        wires = [offsets[r] + i for r, i in args]
        level = 1 + max(last[w] for w in wires)
        for wire in wires:
            last[wire] = level
        # CX depth layers the CX-only subsequence; single-qubit gates do not
        # advance these per-wire counters.
        if op == "cx":
            level2 = 1 + max(cx_last[w] for w in wires)
            for wire in wires:
                cx_last[wire] = level2
        active.update(wires)
        operations.append((op, params, wires))
    counts = count_text(text)
    if not 1 <= counts["n_qubits"] <= max_qubits:
        raise ValueError("declared qubits outside supported range")
    return {
        **counts,
        "active_qubits": len(active),
        "depth": max(last.values(), default=0),
        "cx_depth": max(cx_last.values(), default=0),
        "gate_set": sorted({o[0] for o in operations}),
        "registers": [list(item) for item in registers.items()],
        "operations": operations,
    }


def analyze_file(path, max_qubits=20):
    return analyze_text(read_qasm(Path(path)), max_qubits)


def counts_file(path, max_qubits=20):
    metrics = analyze_file(path, max_qubits)
    return {k: metrics[k] for k in ("total", "cx", "n_qubits")}
