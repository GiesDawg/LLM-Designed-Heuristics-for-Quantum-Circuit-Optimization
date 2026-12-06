"""Paired heuristic evaluation with immutable plans, verified checkpoints and scores.

The evaluator owns the subset, budget, seeds, objective, baseline and resources.
Proposals may submit only policy/configuration candidates. The batch stage
uses training inputs; test runs require a frozen shortlist via the final stage.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
from pathlib import Path
import random
import statistics
import sys
import time

import run_heuristic as runner
from qalm_policy import DEFAULT, TIMING

VERSION = "phase6_paired_evaluator_v2"
SCHEDULER = "paired_blocks_v1"
METRICS = ("total", "cx", "depth")
FAILURE_PENALTY = -1.0
BOOTSTRAP_SEED = 4104
STAGE_SEEDS = {
    "smoke": [0, 1, 2],
    "screen": [0],
    "promotion": [0, 1],
    "batch": [0, 1],
    "final": [0, 1],
}


def normalized_gain(default, candidate):
    """Positive means improvement; a zero baseline still gives a finite penalty."""
    return (default - candidate) / max(default, 1)


def summarize_pairs(pairs, policies, bootstrap_samples=2000):
    """Seed-average first, then equal-weight circuits; resample whole families."""
    output = {}
    for policy in policies:
        rows = [r for r in pairs if r["policy_id"] == policy]
        circuits = defaultdict(list)
        for row in rows:
            circuits[row["circuit"]].append(row)
        per_circuit = []
        for circuit, repeats in sorted(circuits.items()):
            per_circuit.append(
                {
                    "circuit": circuit,
                    "family_group": repeats[0]["family_group"],
                    "seeds": [r["seed"] for r in repeats],
                    "gains": {
                        m: statistics.mean(r["gains"][m] for r in repeats)
                        for m in METRICS
                    },
                }
            )
        metrics = {}
        for metric in METRICS:
            values = [r["gains"][metric] for r in per_circuit]
            families = defaultdict(list)
            for row in per_circuit:
                families[row["family_group"]].append(row["gains"][metric])
            keys, draws = sorted(families), []
            rng = random.Random(BOOTSTRAP_SEED)
            # Resample related circuits together so variants within a family
            # are not treated as independent observations in the interval.
            for _ in range(bootstrap_samples):
                sample = [
                    v for key in rng.choices(keys, k=len(keys)) for v in families[key]
                ]
                draws.append(statistics.mean(sample))
            draws.sort()
            metrics[metric] = {
                "mean_gain": statistics.mean(values),
                "median_gain": statistics.median(values),
                "win_rate": sum(v > 1e-12 for v in values) / len(values),
                "tie_rate": sum(abs(v) <= 1e-12 for v in values) / len(values),
                "loss_rate": sum(v < -1e-12 for v in values) / len(values),
                "family_bootstrap_95": [
                    draws[int(0.025 * (len(draws) - 1))],
                    draws[int(0.975 * (len(draws) - 1))],
                ],
                "family_mean_gain": statistics.mean(
                    statistics.mean(v) for v in families.values()
                ),
            }
        failures = sum(not r["candidate_eligible"] for r in rows)
        baseline_failures = sum(not r["default_eligible"] for r in rows)
        output[policy] = {
            "scheduled_pairs": len(rows),
            "circuits": len(circuits),
            "families": len({r["family_group"] for r in rows}),
            "metrics": metrics,
            "candidate_failures": failures,
            "default_failures": baseline_failures,
            "failure_rate": failures / len(rows),
            "equivalence_failures": sum(r["candidate_verdict"] == "fail" for r in rows),
            "promotion_eligible": failures == 0 and baseline_failures == 0,
            "verdict_counts": dict(Counter(r["candidate_verdict"] for r in rows)),
            "per_circuit": per_circuit,
        }
    return output


def pair_results(jobs, results, baseline):
    """Match each candidate to its baseline by input hash and seed, retaining failures."""
    index = {}
    for job in jobs:
        ident = job["identity"]
        key = (ident["input"]["sha256"], ident["seed"], ident["config"]["policy_id"])
        if key in index:
            raise ValueError("duplicate paired case")
        index[key] = (job, results[job["job_id"]])
    pairs = []
    for job in jobs:
        ident, result = job["identity"], results[job["job_id"]]
        policy = ident["config"]["policy_id"]
        if policy == baseline:
            continue
        _, default = index[(ident["input"]["sha256"], ident["seed"], baseline)]
        candidate_ok, default_ok = result.get("scoring_eligible", False), default.get(
            "scoring_eligible", False
        )
        valid = candidate_ok and default_ok
        # Missing/default-failed pairs remain visible with a conservative fixed
        # penalty and block promotion; they cannot create a candidate win.
        gains = {
            m: normalized_gain(
                default["output_metrics"][m], result["output_metrics"][m]
            )
            if valid
            else FAILURE_PENALTY
            for m in METRICS
        }
        pairs.append(
            {
                "policy_id": policy,
                "circuit": ident["input"]["name"],
                "input_sha256": ident["input"]["sha256"],
                "family_group": ident["input"]["family_group"],
                "seed": ident["seed"],
                "budget_s": ident["budget_s"],
                "job_id": job["job_id"],
                "candidate_eligible": candidate_ok,
                "default_eligible": default_ok,
                "candidate_status": result["status"],
                "default_status": default["status"],
                "candidate_verdict": result.get("verification", {}).get(
                    "verdict", "unverifiable"
                ),
                "default_verdict": default.get("verification", {}).get(
                    "verdict", "unverifiable"
                ),
                "candidate_metrics": result.get("output_metrics"),
                "default_metrics": default.get("output_metrics"),
                "gains": gains,
                "penalized": not valid,
            }
        )
    return pairs


def audit_frozen_benchmarks():
    freeze = runner.load_document(runner.PROJECT / "benchmarks/freeze_v1.json")
    for name, expected in freeze["files"].items():
        path = (runner.PROJECT / name).resolve()
        if not path.is_relative_to(runner.PROJECT) or runner.sha(path) != expected:
            raise ValueError(f"frozen benchmark changed: {name}")


def scheduling(workers):
    runner.integer(workers, 1, 4, 'workers')
    return {'version': SCHEDULER, 'workers': workers,
            'unit': 'input_sha256_and_seed',
            'within_block': 'serial_shuffled_methods',
            'verification': 'within_worker_slot'}


def prepare(configs, manifest_path, binary, stage, budget, seeds, shortlist=None,
            *, workers=1):
    """Audit the frozen protocol and construct an interleaved, reproducible job plan."""
    schedule = scheduling(workers)
    audit_frozen_benchmarks()
    manifest = runner.load_document(manifest_path)
    split = manifest["suite_id"]
    # The exact committed manifest is required, not a caller-edited subset.
    frozen = runner.PROJECT / "benchmarks/manifests" / (split + ".json")
    if not frozen.is_file() or runner.sha(frozen) != runner.sha(manifest_path):
        raise ValueError("evaluator requires an exact frozen manifest")
    allowed = {
        "smoke": {"phase4_smoke_v1"},
        "screen": {"phase4_screen_v1"},
        "promotion": {"phase4_train_v1", "phase4_validation_v1"},
        "batch": {"phase4_screen_v1", "phase4_train_v1"},
        "final": {"phase4_test_v1"},
    }
    if split not in allowed[stage]:
        raise ValueError("split is sealed or incompatible with evaluation stage")
    if stage == "screen" and (budget != 10 or seeds != [0]):
        raise ValueError("screening requires 10 seconds and seed 0")
    if stage == "batch" and (budget != 60 or seeds != STAGE_SEEDS[stage]):
        raise ValueError("proposal batch requires 60 seconds and seeds 0,1")
    if stage in {"promotion", "final"} and (
        budget not in {60, 300} or seeds != STAGE_SEEDS[stage]
    ):
        raise ValueError("promotion/final requires 60 or 300 seconds and seeds 0,1")
    if stage == "smoke" and (budget != 10 or seeds != [0, 1, 2]):
        raise ValueError("functionality smoke requires 10 seconds and seeds 0,1,2")
    build = runner.build_identity(binary, runner.ARTIFACT)
    import subprocess
    from qalm_policy import CAPABILITY

    cap = subprocess.run(
        [str(binary), "--capabilities"],
        env=runner.runtime_environment(binary),
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    if cap.stdout.strip() != CAPABILITY:
        raise ValueError("binary lacks timed policy/checkpoint support")
    jobs, policies = [], []
    audited_inputs = {}
    for path in configs:
        submitted = runner.validate_config(runner.load_document(path))
        if submitted["schema_version"] != 2:
            raise ValueError("evaluator requires timed schema-2 experiments")
        config = runner.validate_config(
            {
                **submitted,
                "split_id": split,
                "budget_s": budget,
                "seeds": seeds,
                "resources": {**runner.RESOURCE_DEFAULTS, 'workers': workers},
            }
        )
        if config["policy_id"] in policies:
            raise ValueError("duplicate policy id")
        if not policies and (
            config["params"] != runner.DEFAULTS["qalm"] or config["policy"] != DEFAULT
            or config.get('optimizer', 'qalm') != 'qalm'
        ):
            raise ValueError("first configuration must be the immutable paper default")
        policies.append(config["policy_id"])
        evaluator = runner.evaluator_identity(config)
        evaluator.update(
            comparison_version=VERSION,
            scoring_source_sha256=runner.sha(Path(__file__)),
            freeze_sha256=runner.sha(runner.PROJECT / "benchmarks/freeze_v1.json"),
            stage=stage,
            failure_penalty=FAILURE_PENALTY,
            objective="mean_seed_averaged_circuit_total_gain",
            scheduling=schedule,
        )
        # All methods share a manifest. Audit it once per width limit in this
        # invocation; a new preparation/resume always rechecks every input.
        width = config['max_qubits']
        if width not in audited_inputs:
            audited_inputs[width] = runner.select_inputs(manifest, config, runner.ARTIFACT, [])
        rows = audited_inputs[width]
        jobs.extend(
            runner.make_jobs(
                config,
                rows,
                build,
                evaluator,
                runner.sha(manifest_path),
                binary,
                runner.ARTIFACT,
            )
        )
    if not policies or (len(policies) < 2 and stage != "batch"):
        raise ValueError("at least a baseline and one candidate are required")
    if stage == "final":
        if shortlist is None:
            raise ValueError("final requires a previously frozen shortlist")
        frozen_list = runner.load_document(shortlist)
        if frozen_list != {
            "schema_version": 1,
            "config_sha256": [runner.sha(p) for p in configs],
        }:
            raise ValueError("shortlist does not match the preselected configurations")
    # A fixed, outcome-independent circuit/seed order, with randomized method
    # order inside every paired block. Methods within a block stay sequential.
    rng = random.Random(BOOTSTRAP_SEED)
    blocks = defaultdict(list)
    for job in jobs:
        ident = job["identity"]
        blocks[(ident["input"]["sha256"], ident["seed"])].append(job)
    keys = sorted(blocks)
    rng.shuffle(keys)
    ordered = []
    for key in keys:
        block = blocks[key]
        rng.shuffle(block)
        ordered.extend(block)
    return ordered, policies


def run_case(out, job, *, cached_only=False):
    """Retry infrastructure errors once; reuse recorded attempts when rescoring."""
    history = []
    for retry in range(2):
        if runner.STOP.is_set():
            return {'status': 'interrupted', 'scoring_eligible': False,
                    'retry_history': history}
        campaign = out if retry == 0 else out / "infrastructure_retries/1"
        error_record = campaign / "infrastructure_errors" / (job["job_id"] + ".json")
        try:
            if error_record.exists():
                result = runner.load_document(error_record)
                history.append(
                    {"retry": retry, "status": "infrastructure_error", "resumed": True}
                )
                continue
            directory = campaign / "jobs" / job["job_id"]
            if cached_only:
                if runner.completed_result(directory, job) is None:
                    raise ValueError("rescore requires every needed attempt to be complete")
                outcome = {'resumed': True}
            else:
                outcome = runner.launch_job(campaign, job)
                if outcome.get('status') == 'interrupted':
                    return {'status': 'interrupted', 'scoring_eligible': False,
                            'retry_history': history}
            done = runner.completed_result(directory, job)
            if done is None:
                raise RuntimeError('worker returned without a completion marker')
            result = runner.load_document(directory / done["attempt"] / "result.json")
        except (RuntimeError, OSError) as exc:
            if runner.STOP.is_set():
                return {'status': 'interrupted', 'scoring_eligible': False,
                        'retry_history': history}
            result = {
                "status": "infrastructure_error",
                "verification": {"verdict": "unverifiable"},
                "scoring_eligible": False,
                "error": str(exc),
            }
            outcome = {"resumed": False}
            error_record.parent.mkdir(parents=True, exist_ok=True)
            runner.write_json(error_record, result)
        history.append(
            {"retry": retry, "status": result["status"], "resumed": outcome["resumed"]}
        )
        if result["status"] != "infrastructure_error":
            break
    return {**result, "retry_history": history}


def execute_cases(out, jobs, workers, *, cached_only=False):
    """Bound whole paired blocks, including verification and logged retries.

    Only one block per slot is submitted at a time. Completion timing may
    change dispatch order across blocks; results retain immutable plan order.
    """
    scheduling(workers)
    blocks = {}
    seen = set()
    for job in jobs:
        if job['job_id'] in seen:
            raise ValueError('duplicate execution job id')
        seen.add(job['job_id'])
        identity = job['identity']
        key = (identity['input']['sha256'], identity['seed'])
        blocks.setdefault(key, []).append(job)

    def run_block(block):
        results = {}
        for job in block:
            if runner.STOP.is_set():
                break
            started = time.time_ns()
            result = run_case(out, job, cached_only=cached_only)
            results[job['job_id']] = {
                **result, 'case_dispatch': {
                    'started_unix_ns': started, 'finished_unix_ns': time.time_ns(),
                },
            }
            if result['status'] == 'interrupted':
                runner.stop_workers()
                break
        return results

    results = {}
    remaining = iter(blocks.values())
    with runner.supervise_workers():
        pool = ThreadPoolExecutor(max_workers=workers)
        pending = set()
        try:
            for _ in range(workers):
                block = next(remaining, None)
                if block is not None and not runner.STOP.is_set():
                    pending.add(pool.submit(run_block, block))
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    results.update(future.result())
                if not runner.STOP.is_set():
                    for _ in done:
                        block = next(remaining, None)
                        if block is not None:
                            pending.add(pool.submit(run_block, block))
        except BaseException:
            runner.stop_workers()
            raise
        finally:
            for future in pending:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
    return {job['job_id']: results[job['job_id']]
            for job in jobs if job['job_id'] in results}


def rescore_plan(saved, current):
    """Reuse executions only when the comparison source is the sole change.

    Explicit rescoring never relabels raw jobs with the new scorer hash. Engine,
    worker, verifier, data, policies, resources, stage and order must all match.
    """
    adjusted = copy.deepcopy(current)
    if len(saved["jobs"]) != len(adjusted["jobs"]):
        raise ValueError("execution plan changed; cannot rescore")
    for old, new in zip(saved["jobs"], adjusted["jobs"]):
        if runner.digest(old["identity"]) != old["job_id"]:
            raise ValueError("invalid execution job identity")
        new["identity"]["evaluator"]["scoring_source_sha256"] = old["identity"][
            "evaluator"
        ]["scoring_source_sha256"]
        new["job_id"] = runner.digest(new["identity"])
    if saved != adjusted:
        raise ValueError("execution plan changed; cannot rescore")
    return saved


def write_report(out, report):
    runner.write_json(out / "evaluation.json", report)
    lines = [
        "# Paired heuristic evaluation",
        "",
        f"Stage: {report['stage']}; budget: {report['budget_s']} s; seeds: {report['seeds']}.",
        f"Workers: {report['resources']['workers']}; scheduler: {report['scheduling']['version']}; complete: {report['complete']}.",
        "",
        "Results apply to the declared circuit set and protocol; they do not establish held-out improvement.",
        "",
        "Positive gain favors the candidate. Seeds are averaged within circuits before aggregation.",
        "Intervals resample whole families; failures receive -1 and block promotion.",
        "",
        "| Policy | Gate mean gain | CX mean gain | Depth mean gain | Failed pairs |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, summary in report["policies"].items():
        values = [summary["metrics"][m]["mean_gain"] for m in METRICS]
        lines.append(
            f"| {name} | {values[0]:.6f} | {values[1]:.6f} | {values[2]:.6f} | {summary['candidate_failures']} |"
        )
    lines.extend(
        [
            "",
            "Full per-circuit/seed metrics, confidence intervals, verification verdicts and resource records: [evaluation.json](./evaluation.json).",
            "",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines))


def make_plan(jobs, policies, stage, *, workers=1, shortlist=None):
    """Shared immutable plan format for direct evaluations and proposal batches."""
    return {
        "version": VERSION,
        "stage": stage,
        "policies": policies,
        "jobs": jobs,
        "order_seed": BOOTSTRAP_SEED,
        "bootstrap_samples": 2000,
        "max_infrastructure_retries": 1,
        'scheduling': scheduling(workers),
        'resources': {**runner.RESOURCE_DEFAULTS, 'workers': workers},
        'resource_capacity': runner.resource_capacity(),
        "shortlist_sha256": runner.sha(shortlist) if shortlist else None,
    }


def evaluate_campaign(out, plan, *, resume=False, rescore=False):
    """Execute or resume an audited plan using the common evaluator lifecycle."""
    jobs, policies = plan['jobs'], plan['policies']
    stage, workers = plan['stage'], plan['resources']['workers']
    budget = jobs[0]['identity']['budget_s']
    seeds = jobs[0]['identity']['config'].get('seeds', list(STAGE_SEEDS[stage]))
    out = Path(out).resolve()
    if (
        not out.is_relative_to(runner.RESULTS.resolve())
        or out == runner.RESULTS.resolve()
    ):
        raise ValueError(
            "output must be a new child of local_results/heuristic_search"
        )
    out.mkdir(parents=True, exist_ok=True)
    with runner.campaign_lock(out):
        path = out / "evaluation_plan.json"
        if resume or rescore:
            saved = runner.load_document(path)
            if rescore:
                plan = rescore_plan(saved, plan)
                jobs = plan["jobs"]
            elif saved != plan:
                raise ValueError("evaluation plan changed; use a new campaign")
            for job in jobs:
                if (
                    rescore
                    and runner.completed_result(out / "jobs" / job["job_id"], job)
                    is None
                    and not (
                        out / "infrastructure_errors" / (job["job_id"] + ".json")
                    ).exists()
                ):
                    raise ValueError(
                        "rescore requires every scheduled execution to be complete"
                    )
                for campaign in (out, out / "infrastructure_retries/1"):
                    runner.completed_result(campaign / "jobs" / job["job_id"], job)
        else:
            if any(p.name != ".lock" for p in out.iterdir()):
                raise ValueError("output exists; use resume or a fresh name")
            runner.write_json(path, plan)
        observation = runner.resource_observation()
        results = execute_cases(out, jobs, workers, cached_only=rescore)
        complete = (not runner.STOP.is_set() and len(results) == len(jobs)
                    and all(r['status'] != 'interrupted' for r in results.values()))
        pairs = pair_results(jobs, results, policies[0]) if complete else []
        report = {
            "version": VERSION,
            "plan_sha256": runner.sha(path),
            "stage": stage,
            "scoring_source_sha256": runner.sha(Path(__file__)),
            "execution_scoring_source_sha256": jobs[0]["identity"]["evaluator"][
                "scoring_source_sha256"
            ],
            "split_id": jobs[0]["identity"]["config"]["split_id"],
            "budget_s": budget,
            "seeds": seeds,
            "baseline": policies[0],
            "failure_penalty": FAILURE_PENALTY,
            'complete': complete,
            'interrupted': runner.STOP.is_set(),
            'pending_job_ids': [j['job_id'] for j in jobs
                                if j['job_id'] not in results
                                or results[j['job_id']]['status'] == 'interrupted'],
            'resources': plan['resources'],
            'scheduling': plan['scheduling'],
            'resource_capacity': plan['resource_capacity'],
            'resource_observation': observation,
            "bootstrap": {
                "samples": 2000,
                "seed": BOOTSTRAP_SEED,
                "unit": "whole family clusters",
            },
            "pairs": pairs,
            "policies": summarize_pairs(pairs, policies[1:]) if complete else {},
            "runs": results,
        }
        write_report(out, report)
        invocation = {
            "jobs": len(jobs),
            'complete': complete,
            'interrupted': runner.STOP.is_set(),
            'pending': len(report['pending_job_ids']),
            'resources': plan['resources'],
            'scheduling': plan['scheduling'],
            "executed": sum(
                not h["resumed"]
                for r in results.values()
                for h in r["retry_history"]
            ),
            "resumed": sum(
                h["resumed"] for r in results.values() for h in r["retry_history"]
            ),
            "eligible": sum(
                r.get("scoring_eligible", False) for r in results.values()
            ),
        }
        (out / "invocations").mkdir(exist_ok=True)
        runner.write_json(out / f"invocations/{time.time_ns()}.json", invocation)
        print(json.dumps(invocation))
        if not complete:
            return 130
        return int(
            any(not r.get("scoring_eligible", False) for r in results.values())
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        required=True,
        help="default first, then all preselected controls",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=runner.PROJECT / "benchmarks/manifests/phase4_smoke_v1.json",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=runner.PROJECT
        / "local_results/build/optimizer/test_greedy_k_ablation",
    )
    parser.add_argument(
        "--stage", choices=tuple(STAGE_SEEDS), default="smoke"
    )
    parser.add_argument("--budget-s", type=int, default=10)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1,
                        help='concurrent circuit/seed blocks; methods stay serial within each block')
    parser.add_argument(
        "--seeds",
        help="defaults by stage: smoke 0,1,2; screen 0; batch/promotion/final 0,1",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shortlist", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument(
        "--rescore",
        action="store_true",
        help="audit/reuse complete executions with the current comparison source",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        seeds = (
            [int(s) for s in args.seeds.split(",")]
            if args.seeds is not None else list(STAGE_SEEDS[args.stage])
        )
        jobs, policies = prepare(
            args.configs,
            args.manifest,
            args.binary.resolve(),
            args.stage,
            args.budget_s,
            seeds,
            args.shortlist,
            workers=args.workers,
        )
        plan = make_plan(jobs, policies, args.stage, workers=args.workers, shortlist=args.shortlist)
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "version": VERSION,
                        "jobs": len(jobs),
                        "policies": policies,
                        "stage": args.stage,
                        "budget_s": args.budget_s,
                        "seeds": seeds,
                        'scheduling': plan['scheduling'],
                        'resources': plan['resources'],
                        'resource_capacity': plan['resource_capacity'],
                        'resource_observation': runner.resource_observation(),
                        'optimization_work_s': len(jobs) * args.budget_s,
                        'ideal_optimization_wall_s': len(jobs) * args.budget_s / args.workers,
                    }
                )
            )
            return 0
        return evaluate_campaign(args.out, plan, resume=args.resume, rescore=args.rescore)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
