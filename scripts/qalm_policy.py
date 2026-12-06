"""Restricted policy contract and independent within-budget checkpoint audit."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

CAPABILITY = "QALM_POLICY_V1_CHECKPOINT_V1"
TIMING = "shared_steady_clock_after_input_checkpoint_setup_v1"
DEFAULT = {
    "kind": "default",
    "stall_s": 2.0,
    "stop_after_stall_s": 0.0,
    "max_k": 8,
    "max_pool": 5,
    "max_branch": 5,
    "exploit_every": 1,
    "restart_on_empty": 0,
    "gate_weight": 1.0,
    "cx_weight": 0.0,
    "depth_weight": 0.0,
    "age_weight": 0.0,
    "gain_weight": 0.0,
    "random_weight": 0.0,
    "reducing_weight": 1.0,
    "neutral_weight": 1.0,
    "growing_weight": 1.0,
    "cx_site_weight": 1.0,
    "growth": 0.05,
}
BOUNDS = {
    "stall_s": (0.001, 300),
    "stop_after_stall_s": (0, 3600),
    "max_k": (1, 32),
    "max_pool": (1, 5),
    "max_branch": (1, 5),
    "exploit_every": (1, 8),
    "restart_on_empty": (0, 1),
    **{
        key: (-10, 10)
        for key in (
            "gate_weight",
            "cx_weight",
            "depth_weight",
            "age_weight",
            "gain_weight",
        )
    },
    "random_weight": (0, 10),
    **{
        key: (0.01, 100)
        for key in (
            "reducing_weight",
            "neutral_weight",
            "growing_weight",
            "cx_site_weight",
        )
    },
    "growth": (0, 0.05),
}
INTEGER = {"max_k", "max_pool", "max_branch", "exploit_every", "restart_on_empty"}


def validate_policy(policy, params):
    """Expand a policy and enforce immutable defaults, numeric bounds and caps."""
    if (
        not isinstance(policy, dict)
        or "kind" not in policy
        or set(policy) - DEFAULT.keys()
    ):
        raise ValueError("policy: expected kind and known declarative fields")
    if policy["kind"] not in ("default", "random", "stall"):
        raise ValueError("policy.kind must be default, random, or stall")
    effective = {**DEFAULT, **policy}
    for key, (low, high) in BOUNDS.items():
        value = effective[key]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"policy.{key}: expected finite number in {low}..{high}")
        if key in INTEGER and type(value) is not int:
            raise ValueError(f"policy.{key}: expected integer")
    if effective["kind"] == "default" and effective != DEFAULT:
        raise ValueError("DefaultPolicy is immutable")
    if (
        effective["max_pool"] < params["n_pool"]
        or effective["max_branch"] < params["n_branch"]
    ):
        raise ValueError("policy pool/branch caps below initial settings")
    if effective["kind"] != "default" and effective["max_k"] < (
        params["fixed_k"] or params["greedy_k"] + 1
    ):
        raise ValueError("policy max_k below initial k")
    return effective


def compile_policy(policy):
    """Serialize a validated policy into the native loader's sorted numeric format."""
    numeric = {
        **policy,
        "version": 1,
        "kind": {"default": 0, "random": 1, "stall": 2}[policy["kind"]],
    }
    return "".join(f"{key} {value}\n" for key, value in sorted(numeric.items()))


def qasm_depth(text):
    from qasm_metrics import analyze_text

    return analyze_text(text)["depth"]


def audit_checkpoints(
    directory, config, original_counts, audit_qasm, *, recover_partial=False
):
    """Reject invalid records; select the last strictly improving committed file.

    Uncommitted files (including a write crossing the deadline) are never scored.
    All committed records must be ordered, within budget and match their QASM.
    Numerical equivalence is checked separately by the bounded verifier process.
    """
    directory = Path(directory)
    path = directory / "checkpoints.jsonl"
    records = []
    previous_time, previous_cost = -1, math.inf
    # The append-only record list defines what is committed. Do not discover
    # snapshots by globbing: a write crossing the deadline may leave an orphan.
    lines = path.read_text().splitlines()
    if recover_partial and lines:
        # An interrupted final JSON append is uncommitted; complete malformed
        # records still fail the audit and cannot be silently discarded.
        try:
            json.loads(lines[-1])
        except json.JSONDecodeError:
            if not path.read_text().endswith("\n"):
                lines.pop()
    for index, line in enumerate(lines):
        # Use the runner's strict duplicate-key JSON loader for each record.
        from run_heuristic import unique_pairs

        record = json.loads(line, object_pairs_hook=unique_pairs)
        if set(record) != {
            "version",
            "sequence",
            "path",
            "elapsed_s",
            "budget_s",
            "objective",
            "total",
            "cx",
            "depth",
            "phase",
        }:
            raise ValueError("invalid checkpoint fields")
        if (
            type(record["version"]) is not int
            or record["version"] != 1
            or type(record["sequence"]) is not int
            or record["sequence"] != index
        ):
            raise ValueError("invalid checkpoint sequence/version")
        elapsed = record["elapsed_s"]
        if (
            type(elapsed) not in (int, float)
            or not math.isfinite(elapsed)
            or not previous_time <= elapsed < config["budget_s"]
        ):
            raise ValueError("late/nonmonotone checkpoint")
        if (
            type(record["budget_s"]) not in (int, float)
            or record["budget_s"] != config["budget_s"]
        ):
            raise ValueError("checkpoint budget mismatch")
        if record["path"] != f"checkpoint_{index}.qasm":
            raise ValueError("invalid checkpoint path")
        qasm = directory / record["path"]
        counts = audit_qasm(qasm, config["max_qubits"])
        if counts["n_qubits"] != original_counts["n_qubits"]:
            raise ValueError("checkpoint declared qubits changed")
        if any(
            type(record[key]) is not int or record[key] != counts[key]
            for key in ("total", "cx")
        ):
            raise ValueError("checkpoint counts differ from QASM")
        # audit_qasm/read_qasm has already removed comments and validated syntax.
        from verify_qasm import read_qasm

        if (
            type(record["depth"]) is not int
            or qasm_depth(read_qasm(qasm)) != record["depth"]
        ):
            raise ValueError("checkpoint depth differs from QASM")
        objective = counts["total"] + (
            9 * counts["cx"] if config["params"]["cost_mode"] == 1 else 0
        )
        if (
            type(record["objective"]) not in (int, float)
            or record["objective"] != objective
            or objective >= previous_cost
        ):
            raise ValueError("invalid/nonimproving checkpoint objective")
        if index == 0 and (
            record["phase"] != "input" or elapsed != 0 or counts != original_counts
        ):
            raise ValueError("invalid initial checkpoint")
        records.append(record)
        previous_time, previous_cost = elapsed, objective
    if not records:
        raise ValueError("no committed incumbent checkpoint")
    return records, directory / records[-1]["path"]
