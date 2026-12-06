"""Phase 5 collection contract: validate/expand/deduplicate without optimizer runs."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import sys

from jsonschema import Draft202012Validator, validators

import qalm_policy
import optimizer_config
import run_heuristic as runner

VERSION = "phase5_proposal_contract_v4"
SCHEMA = runner.PROJECT / "schemas/heuristic_batch_v2.schema.json"
LEGACY_SCHEMA = runner.PROJECT / "schemas/heuristic_batch_v1.schema.json"
FROZEN_DEFAULT = runner.PROJECT / "configs/heuristics/qalm_default_v1.json"

# JSON Schema regards 1.0 as an integer; the runner requires actual integers.
# Reject booleans and nonfinite numbers at the structural boundary as well.
STRICT_VALIDATOR = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
        "integer", lambda checker, value: type(value) is int
    ).redefine(
        "number",
        lambda checker, value: type(value) is int
        or (type(value) is float and math.isfinite(value)),
    ),
)


def reject_constant(value):
    raise ValueError(f"non-JSON numeric constant: {value}")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"numeric overflow: {value}")
    return number


def load_batch(path):
    """Keep ambiguous keys and nonstandard JSON from entering the contract."""
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig"),
        object_pairs_hook=runner.unique_pairs,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )


def schema_errors(validator, document):
    return sorted(
        f"{'.'.join(map(str, error.absolute_path)) or '$'}: {error.message}"
        for error in validator.iter_errors(document)
    )


def default_params():
    params = load_batch(FROZEN_DEFAULT)["params"]
    if params != runner.DEFAULTS["qalm"]:
        raise ValueError("runner parameters differ from frozen qalm_default_v1")
    return params


def runner_config(proposal, policy_id="proposal_contract_v1", *, schema_version=2):
    """Lower the uniform proposal surface to the existing trusted runner API.

    QALM settings travel through the runner's policy interpreter, not native
    --optimizer-param flags. Schema 1 alone accepts the old top-level policy.
    """
    params = {**default_params(), **proposal["params"]}
    optimizer = proposal.get("optimizer", "qalm")
    hyper = proposal.get("optimizer_params", {})
    if schema_version == 1:
        policy = proposal.get("policy", {"kind": "default"})
    else:
        policy = {"kind": "default", **hyper} if optimizer == "qalm" else {"kind": "default"}
    return runner.validate_config({
        "schema_version": 2,
        "policy_id": policy_id,
        "split_id": "phase4_train_v1",
        "max_qubits": 20,
        "budget_s": 60,
        "seeds": [0, 1],
        "params": params,
        "optimizer": optimizer,
        "optimizer_params": {} if optimizer == "qalm" else hyper,
        "policy": policy,
        "resources": dict(runner.RESOURCE_DEFAULTS),
    })


def expand_heuristic(proposal, *, schema_version=2):
    """Expand either batch version into one uniform canonical heuristic."""
    config = runner_config(proposal, schema_version=schema_version)
    for key in qalm_policy.BOUNDS.keys() - qalm_policy.INTEGER:
        # 1 and 1.0 (and signed zero) describe the same real-valued field.
        value = float(config["policy"][key])
        config["policy"][key] = value if value else 0.0
    for key, (_, _, _, integral) in optimizer_config.PARAMETERS[config["optimizer"]].items():
        if not integral:
            value = float(config["optimizer_params"][key])
            config["optimizer_params"][key] = value if value else 0.0
    return {
        "optimizer": config["optimizer"],
        "optimizer_params": (
            config["policy"] if config["optimizer"] == "qalm"
            else config["optimizer_params"]
        ),
        "params": config["params"],
    }


def effective_config(heuristic, heuristic_sha256, matches_baseline):
    policy_id = (
        "phase3_default_v1" if matches_baseline else "proposal_" + heuristic_sha256
    )
    return runner_config(copy.deepcopy(heuristic), policy_id)


def validate_batch(batch):
    """Preserve every submission; reject all occurrences of colliding IDs.

    Invalid envelopes raise ValueError. Invalid entries remain in the returned
    report, with reasons and no effective configuration. This collection audit
    is not a frozen execution plan: Phase 6 must additionally freeze build,
    exact training manifest, protocol, verifier, resources and ordered jobs.
    """
    # Also guard callers passing parsed objects rather than using load_batch.
    json.dumps(batch, allow_nan=False)
    version = batch.get("schema_version") if isinstance(batch, dict) else None
    if type(version) is not int or version not in (1, 2):
        raise ValueError("batch.schema_version must be integer 1 (legacy) or 2")
    schema_path = LEGACY_SCHEMA if version == 1 else SCHEMA
    schema = load_batch(schema_path)
    Draft202012Validator.check_schema(schema)
    envelope = copy.deepcopy(schema)
    envelope["properties"]["proposals"] = {"type": "array", "minItems": 1}
    errors = schema_errors(STRICT_VALIDATOR(envelope), batch)
    if errors:
        raise ValueError("invalid batch envelope: " + "; ".join(errors))
    entry_validator = STRICT_VALIDATOR({
        "$schema": schema["$schema"], "$defs": schema["$defs"],
        "$ref": "#/$defs/proposal",
    })
    counts = Counter(
        entry["proposal_id"] for entry in batch["proposals"]
        if isinstance(entry, dict) and isinstance(entry.get("proposal_id"), str)
    )
    baseline = expand_heuristic({"params": {}})
    baseline_sha = runner.digest(baseline)
    submissions, groups = [], {}
    for index, proposal in enumerate(batch["proposals"]):
        reasons = schema_errors(entry_validator, proposal)
        proposal_id = (
            proposal.get("proposal_id") if isinstance(proposal, dict) else None
        )
        if isinstance(proposal_id, str) and counts[proposal_id] > 1:
            reasons.append("duplicate proposal_id: all occurrences are rejected")
        heuristic = None
        if not reasons:
            try:
                heuristic = expand_heuristic(proposal, schema_version=version)
            except ValueError as exc:
                reasons.append(str(exc))
        record = {
            "index": index, "submission": copy.deepcopy(proposal),
            "status": "rejected" if reasons else "accepted", "reasons": reasons,
        }
        if heuristic is not None:
            digest = runner.digest(heuristic)
            record["heuristic_sha256"] = digest
            if digest not in groups:
                matches_baseline = digest == baseline_sha
                config = effective_config(heuristic, digest, matches_baseline)
                groups[digest] = {
                    "heuristic_sha256": digest, "heuristic": heuristic,
                    "matches_baseline": matches_baseline,
                    "effective_config": config, "config_sha256": runner.digest(config),
                    "proposal_indices": [], "proposal_ids": [],
                }
            groups[digest]["proposal_indices"].append(index)
            groups[digest]["proposal_ids"].append(proposal_id)
        submissions.append(record)
    accepted = sum(row["status"] == "accepted" for row in submissions)
    sources = [schema_path, FROZEN_DEFAULT, Path(__file__),
               runner.PROJECT / "scripts/run_heuristic.py",
               runner.PROJECT / "scripts/qalm_policy.py",
               runner.PROJECT / "scripts/optimizer_config.py"]
    return {
        "schema_version": 2, "contract_version": VERSION,
        "batch_schema_version": version,
        "batch_id": batch["batch_id"], "batch_canonical_sha256": runner.digest(batch),
        "contract_sources_sha256": {
            p.relative_to(runner.PROJECT).as_posix(): runner.sha(p) for p in sources
        },
        "execution_plan_frozen": False,
        "baseline_heuristic_sha256": baseline_sha,
        "summary": {
            "submitted": len(submissions), "accepted": accepted,
            "rejected": len(submissions) - accepted,
            "distinct_heuristics": len(groups),
            "equivalent_submissions": accepted - len(groups),
            "distinct_candidates": sum(
                not g["matches_baseline"] for g in groups.values()
            ),
        },
        "submissions": submissions, "heuristics": list(groups.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument(
        "--out", type=Path, help="save a new audit report; refuses overwrite"
    )
    args = parser.parse_args(argv)
    try:
        report = validate_batch(load_batch(args.batch))
        report["batch_file_sha256"] = runner.sha(args.batch)
        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out:
            # Exact raw bytes stay in the original file, covered by the file hash.
            with args.out.open("x", encoding="utf-8", newline="\n") as output:
                output.write(serialized)
        print(serialized, end="")
        return 1 if report["summary"]["rejected"] else 0
    except (OSError, ValueError) as exc:
        print(f"proposal validation error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
