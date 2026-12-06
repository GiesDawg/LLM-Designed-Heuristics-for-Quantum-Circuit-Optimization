"""Freeze and evaluate collected proposals at 60 seconds with paired seeds 0/1.

Run in Linux/WSL. --dry-run archives a complete execution plan without running
optimizers; --resume audits that plan and executes only outstanding jobs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import evaluate_heuristic as evaluator
import run_heuristic as runner
import validate_proposal_batch as collection

VERSION = "phase6_proposal_batch_v2"
SUITES = {"pilot": "phase4_screen_v1", "train": "phase4_train_v1"}
DEFAULT_BINARY = runner.PROJECT / "local_results/build/optimizer/test_greedy_k_ablation"


def json_bytes(document):
    return (json.dumps(document, indent=2, allow_nan=False) + "\n").encode("utf-8")


def bytes_sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare_batch(raw, binary, suite, workers):
    """Use the collection contract and evaluator to construct all frozen assets.

    Temporary files are trusted exports, never proposal-supplied paths. Only
    capability queries run here; no optimization or verification is launched.
    """
    evaluator.scheduling(workers)
    if suite not in SUITES:
        raise ValueError("suite must be pilot or train")
    split = SUITES[suite]
    manifest = runner.PROJECT / f"benchmarks/manifests/{split}.json"
    with tempfile.TemporaryDirectory(prefix="qalm_batch_") as directory:
        temporary = Path(directory)
        source = temporary / "batch.json"
        source.write_bytes(raw)
        audit = collection.validate_batch(collection.load_batch(source))
        audit["batch_file_sha256"] = bytes_sha(raw)
        if not audit["summary"]["accepted"]:
            raise ValueError("batch has no accepted submissions; use the collection checker for rejection details")
        baseline = collection.effective_config(
            collection.expand_heuristic({"params": {}}),
            audit["baseline_heuristic_sha256"], True,
        )
        configurations = [baseline] + [
            row["effective_config"] for row in audit["heuristics"]
            if not row["matches_baseline"]
        ]
        assets = {"batch.json": raw, "collection_audit.json": json_bytes(audit),
                  "manifest.json": manifest.read_bytes()}
        paths = []
        for config in configurations:
            config = runner.validate_config({
                **config, "split_id": split, "budget_s": 60, "seeds": [0, 1],
                "resources": {**runner.RESOURCE_DEFAULTS, "workers": workers},
            })
            name = "configs/" + config["policy_id"] + ".json"
            assets[name] = json_bytes(config)
            path = temporary / Path(name).name
            path.write_bytes(assets[name])
            paths.append(path)
        jobs, policies = evaluator.prepare(
            paths, manifest, Path(binary).resolve(), "batch", 60, [0, 1], workers=workers,
        )
    plan = evaluator.make_plan(jobs, policies, "batch", workers=workers)
    groups = []
    for group in audit["heuristics"]:
        policy = group["effective_config"]["policy_id"]
        config = next(j["identity"]["config"] for j in jobs
                      if j["identity"]["config"]["policy_id"] == policy)
        groups.append({
            "heuristic_sha256": group["heuristic_sha256"],
            "matches_baseline": group["matches_baseline"], "policy_id": policy,
            "config_sha256": runner.digest(config),
            "config_file": f"configs/{policy}.json",
            "proposal_indices": group["proposal_indices"],
            "proposal_ids": group["proposal_ids"],
            "job_ids": [j["job_id"] for j in jobs
                        if j["identity"]["config"]["policy_id"] == policy],
        })
    mapping = {"baseline_policy_id": policies[0],
               "baseline_job_ids": [j["job_id"] for j in jobs
                                    if j["identity"]["config"]["policy_id"] == policies[0]],
               "heuristics": groups}
    assets["proposal_jobs.json"] = json_bytes(mapping)
    assets["evaluation/evaluation_plan.json"] = json_bytes(plan)
    blocks = {(j["identity"]["input"]["sha256"], j["identity"]["seed"]) for j in jobs}
    summary = {
        **audit["summary"], "methods_including_baseline": len(policies),
        "circuits": len(blocks) // 2, "seeds": [0, 1], "budget_s": 60,
        "jobs": len(jobs), "workers": workers,
        "optimization_work_s": len(jobs) * 60,
        "ideal_optimization_wall_s": len(jobs) * 60 / workers,
        "estimate_excludes": "setup, verification, retries, contention and uneven block completion",
        "rejected_submissions": [
            {"index": row["index"], "reasons": row["reasons"]}
            for row in audit["submissions"] if row["status"] == "rejected"
        ],
    }
    frozen = {
        "schema_version": 1, "version": VERSION, "execution_plan_frozen": True,
        "driver_source_sha256": runner.sha(Path(__file__)),
        "batch_id": audit["batch_id"], "batch_file_sha256": bytes_sha(raw),
        "suite": suite, "workers": workers, "binary": str(Path(binary).resolve()),
        "objective": "mean_seed_averaged_circuit_total_gain",
        "summary": summary,
        "assets_sha256": {name: bytes_sha(data) for name, data in assets.items()},
    }
    return frozen, assets, plan


def audit_assets(out, frozen):
    """Check all immutable batch exports before any optimizer may be admitted."""
    for name, expected in frozen["assets_sha256"].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out) or not path.is_file() or runner.sha(path) != expected:
            raise ValueError(f"frozen batch artifact changed or missing: {name}")


def audit_resume_environment(out, frozen):
    """Explain cheap identity mismatches before rebuilding thousands of jobs."""
    if frozen['driver_source_sha256'] != runner.sha(Path(__file__)):
        raise ValueError('batch driver source changed; use a new campaign')
    plan = runner.load_document(out / 'evaluation/evaluation_plan.json')
    previous, current = plan['resource_capacity'], runner.resource_capacity()
    if previous != current:
        changed = {
            key: {'frozen': previous.get(key), 'current': current.get(key)}
            for key in sorted(previous.keys() | current.keys())
            if previous.get(key) != current.get(key)
        }
        raise ValueError('execution resource capacity changed: ' + json.dumps(changed)
                         + '; use a new campaign')


def write_batch_status(out, frozen):
    """Link submissions to execution outcomes; Phase 7 owns ranking/winner export."""
    evaluation = runner.load_document(out / "evaluation/evaluation.json")
    audit = collection.load_batch(out / "collection_audit.json")
    mapping = runner.load_document(out / "proposal_jobs.json")
    groups = []
    runs = evaluation["runs"]
    for group in mapping["heuristics"]:
        observed = [runs[job] for job in group["job_ids"] if job in runs]
        pending = [job for job in group["job_ids"] if job not in runs
                   or runs[job]["status"] == "interrupted"]
        groups.append({**group, "complete": not pending, "pending_job_ids": pending,
                       "status_counts": dict(Counter(r["status"] for r in observed)),
                       "verification_counts": dict(Counter(
                           r.get("verification", {}).get("verdict", "unverifiable")
                           for r in observed)),
                       "eligible_runs": sum(r.get("scoring_eligible", False) for r in observed)})
    report = {
        "version": VERSION, "batch_id": frozen["batch_id"],
        "batch_plan_sha256": runner.sha(out / "batch_plan.json"),
        "evaluation_sha256": runner.sha(out / "evaluation/evaluation.json"),
        "complete": evaluation["complete"], "pending_job_ids": evaluation["pending_job_ids"],
        "summary": frozen["summary"], "baseline_policy_id": mapping["baseline_policy_id"],
        "baseline_job_ids": mapping["baseline_job_ids"], "heuristics": groups,
        "submissions": [{key: value for key, value in row.items() if key != "submission"}
                        for row in audit["submissions"]],
        "evaluation_file": "evaluation/evaluation.json",
        "collection_audit_file": "collection_audit.json",
        "ranking_exported": False,
    }
    runner.write_json(out / "batch_results.json", report)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", nargs="?", type=Path, help="required for a new campaign")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--suite", choices=tuple(SUITES), help="default: pilot; retained on resume")
    parser.add_argument("--workers", type=int, choices=range(1, 5), help="default: 1; retained on resume")
    parser.add_argument("--binary", type=Path, help="default: frozen_proposal_v2; retained on resume")
    parser.add_argument("--dry-run", action="store_true", help="archive the frozen plan without optimization")
    parser.add_argument("--resume", action="store_true", help="audit/reuse the archived batch and executions")
    args = parser.parse_args(argv)
    try:
        out = args.out.resolve()
        if not out.is_relative_to(runner.RESULTS.resolve()) or out == runner.RESULTS.resolve():
            raise ValueError("output must be a new child of local_results/heuristic_search")
        if not args.resume and args.batch is None:
            raise ValueError("a proposal batch is required for a new campaign")
        if args.resume and not out.is_dir():
            raise ValueError("resume requires an existing frozen batch")
        out.mkdir(parents=True, exist_ok=True)
        with runner.campaign_lock(out):
            path = out / "batch_plan.json"
            if args.resume:
                saved = runner.load_document(path)
                audit_assets(out, saved)
                audit_resume_environment(out, saved)
                raw = (out / "batch.json").read_bytes()
                if args.batch is not None and args.batch.read_bytes() != raw:
                    raise ValueError("submitted batch differs from archived bytes; use a new campaign")
                binary = args.binary if args.binary is not None else Path(saved["binary"])
                suite = args.suite if args.suite is not None else saved["suite"]
                workers = args.workers if args.workers is not None else saved["workers"]
            else:
                if any(p.name != ".lock" for p in out.iterdir()):
                    raise ValueError("output exists; use --resume or a fresh name")
                raw = args.batch.read_bytes()
                binary = args.binary if args.binary is not None else DEFAULT_BINARY
                suite = args.suite if args.suite is not None else "pilot"
                workers = args.workers if args.workers is not None else 1
            print(f'Preparing {suite} plan with {workers} workers: auditing inputs, build and job identities...',
                  file=sys.stderr, flush=True)
            frozen, assets, plan = prepare_batch(raw, binary, suite, workers)
            if args.resume:
                if saved != frozen:
                    raise ValueError("batch execution plan changed; use a new campaign")
            else:
                for name, data in assets.items():
                    target = out / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as output:
                        output.write(data)
                runner.write_json(path, frozen)
            print(json.dumps({"batch_id": frozen["batch_id"], "suite": suite,
                              "execution_plan_frozen": True, "dry_run": args.dry_run,
                              **frozen["summary"]}), flush=True)
            if args.dry_run:
                return 0
            code = evaluator.evaluate_campaign(out / "evaluation", plan, resume=True)
            write_batch_status(out, frozen)
            return code
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
