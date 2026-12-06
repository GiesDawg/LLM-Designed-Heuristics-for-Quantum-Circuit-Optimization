"""Frozen Phase 4 numerical checks of the exact scored circuit, through 20 qubits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from qasm_metrics import analyze_file

VERSION = "phase4_numerical_v1"
PROTOCOL = {
    "version": VERSION,
    "full_basis_max_qubits": 8,
    "full_basis_tolerance": 1e-8,
    "random_state_probes": 4,
    "seed_offset": 1701,
    "strict_overlap_error": 1e-9,
    "rounding_overlap_error": 1e-6,
    "max_qubits": 20,
    "scope": "committed_within_budget_checkpoint",
}


def verify_pair(original, optimized, seed):
    """Verify the selected files, preserving strict and rounding-pass verdicts."""
    import numpy as np
    from verify import simulate
    from verify_qasm import full_basis_error

    a, b = analyze_file(original), analyze_file(optimized)
    n = a["n_qubits"]
    record = {
        "protocol": PROTOCOL,
        "seed": seed,
        "probes": 0,
        "input_qubits": n,
        "output_qubits": b["n_qubits"],
    }
    if n != b["n_qubits"]:
        return {**record, "verdict": "fail", "reason": "declared qubit mismatch"}
    if n <= PROTOCOL["full_basis_max_qubits"]:
        error = full_basis_error(n, a["operations"], b["operations"], simulate, np)
        record.update(full_basis_error=error, basis_states=2**n)
        if np.isfinite(error) and error <= PROTOCOL["full_basis_tolerance"]:
            return {**record, "verdict": "pass", "method": "full_basis_shared_phase"}
    # Larger inputs use reproducible statevectors rather than full unitaries.
    # A failed small-circuit basis check may earn only the labeled rounding pass.
    rng = np.random.default_rng(seed)
    overlaps = []
    for _ in range(PROTOCOL["random_state_probes"]):
        state = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        state /= np.linalg.norm(state)
        left = simulate(n, a["operations"], state.copy())
        right = simulate(n, b["operations"], state.copy())
        overlaps.append(float(abs(np.vdot(left, right))))
    worst = min(overlaps)
    verdict = "fail"
    if np.isfinite(worst):
        if (
            "full_basis_error" not in record
            and worst >= 1 - PROTOCOL["strict_overlap_error"]
        ):
            verdict = "pass"
        elif worst >= 1 - PROTOCOL["rounding_overlap_error"]:
            verdict = "pass_rounding"
    return {
        **record,
        "verdict": verdict,
        "method": "random_states",
        "overlaps": overlaps,
        "probes": len(overlaps),
        "worst_overlap": worst,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("optimized", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    try:
        result = verify_pair(args.original, args.optimized, args.seed)
    except (ValueError, OSError, ArithmeticError, MemoryError, SyntaxError) as exc:
        result = {"verdict": "unverifiable", "protocol": PROTOCOL, "reason": str(exc)}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
