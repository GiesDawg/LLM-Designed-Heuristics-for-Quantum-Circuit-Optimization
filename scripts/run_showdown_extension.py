"""Run four additional 300-second heuristics and reuse the completed showdown.

Preparation is the default. --run executes only the four new methods;
--background starts that same resumable run detached, with output in run.log.
The original QALM/Sol campaign is read-only throughout.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import evaluate_heuristic as evaluator
import run_final_showdown as showdown
import run_heuristic as runner

VERSION = "top4_extension_train_300s_v1"
SOURCE = showdown.SOURCE
PRIOR = showdown.OUTPUT
OUTPUT = runner.RESULTS / VERSION
PROPOSALS = (
    "Neon_qalm_static_twoway",
    "Neon_annealing_multiscale_hop",
    "Neon_bandit_ducb_adaptive",
    "Opus_annealing_fixedk_lowtemp",
)


def case_key(job):
    ident = job["identity"]
    return ident["input"]["sha256"], ident["seed"], ident["config"]["policy_id"]


def reused_completion(prior, directory, job, reference=None):
    """Audit all artifacts once; subsequently trust only the frozen reuse proof.

    The initial freeze checks every file through completed_result. Once that
    proof is itself frozen, reopening checks the original marker and result
    hashes again. Scoring uses the immutable, hash-checked result snapshot.
    """
    if reference is None:
        return runner.completed_result(directory, job)
    marker = directory / "done.json"
    if (str(marker.relative_to(prior)) != reference["done_path"]
            or runner.sha(marker) != reference["done_sha256"]):
        raise ValueError("reused completion marker changed")
    done = runner.load_document(marker)
    result = (directory / done["attempt"] / "result.json").resolve()
    if (done["job_id"] != job["job_id"] or not result.is_relative_to(directory.resolve())
            or str(result.relative_to(prior.resolve())) != reference["result_path"]
            or runner.sha(result) != reference["result_sha256"]):
        raise ValueError("reused result changed")
    return done


def audit_prior(prior, trusted_reuse=None):
    """Read and integrity-check completed evidence; never launch a cached job."""
    frozen = runner.load_document(prior / "showdown_plan.json")
    showdown.audit_assets(prior, frozen)
    comparison = runner.load_document(prior / "comparison.json")
    raw_path = prior / "evaluation/evaluation.json"
    raw = runner.load_document(raw_path)
    plan = runner.load_document(prior / "evaluation/evaluation_plan.json")
    if (not comparison["complete"] or not raw["complete"] or raw["pending_job_ids"]
            or comparison["raw_evaluation_sha256"] != runner.sha(raw_path)
            or raw["plan_sha256"] != runner.sha(prior / "evaluation/evaluation_plan.json")):
        raise ValueError("prior 300-second showdown is incomplete or changed")
    if (len(plan["jobs"]) != 600 or len(plan["policies"]) != 2
            or comparison["excluded_cases"] or comparison["retained_cases"] != 300):
        raise ValueError("expected the complete verified 600-job QALM/Sol showdown")
    if trusted_reuse is not None and (
            trusted_reuse["campaign"] != str(prior)
            or trusted_reuse["showdown_plan_sha256"] != runner.sha(prior / "showdown_plan.json")
            or trusted_reuse["evaluation_sha256"] != runner.sha(raw_path)
            or trusted_reuse["comparison_sha256"] != runner.sha(prior / "comparison.json")
            or set(trusted_reuse["jobs"]) != {j["job_id"] for j in plan["jobs"]}):
        raise ValueError("prior campaign differs from the frozen reuse evidence")
    results, references = {}, {}
    for job in plan["jobs"]:
        job_id = job["job_id"]
        if runner.digest(job["identity"]) != job_id:
            raise ValueError("invalid reused job identity")
        directory = prior / "evaluation/jobs" / job_id
        reference = trusted_reuse["jobs"][job_id] if trusted_reuse is not None else None
        done = reused_completion(prior, directory, job, reference)
        if done is None:
            raise ValueError(f"missing reused completion: {job_id}")
        result_path = directory / done["attempt"] / "result.json"
        result = runner.load_document(result_path)
        recorded = {k: v for k, v in raw["runs"][job_id].items()
                    if k not in {"case_dispatch", "retry_history"}}
        if result != recorded or not result.get("scoring_eligible") or result["status"] != "ok":
            raise ValueError(f"reused result differs or is ineligible: {job_id}")
        if result["verification"]["verdict"] not in {"pass", "pass_rounding"}:
            raise ValueError(f"reused numerical verification did not pass: {job_id}")
        results[job_id] = raw["runs"][job_id]
        references[job_id] = {
            "done_path": str((directory / "done.json").relative_to(prior)),
            "done_sha256": runner.sha(directory / "done.json"),
            "result_path": str(result_path.relative_to(prior)),
            "result_sha256": runner.sha(result_path),
        }
    starts = [r["process"]["started_unix_ns"] for r in results.values()]
    finishes = [r.get("verification_process", r["process"])["finished_unix_ns"]
                for r in results.values()]
    wall_hours = (max(finishes) - min(starts)) / 1e9 / 3600
    evidence = {
        "campaign": str(prior), "showdown_plan_sha256": runner.sha(prior / "showdown_plan.json"),
        "evaluation_sha256": runner.sha(raw_path),
        "comparison_sha256": runner.sha(prior / "comparison.json"),
        "observed_wall_hours": wall_hours, "jobs": references,
    }
    return plan, results, evidence


def prepare(source, prior, binary, trusted_reuse=None):
    print("Auditing all 600 completed QALM/Sol results and frozen artifacts...", flush=True)
    old_plan, reused_results, reuse_evidence = audit_prior(prior, trusted_reuse)
    old_configs, selected, selection = showdown.source_selection(source)
    analysis = runner.load_document(source / "phase7/analysis.json")
    new_configs, new_methods = [], []
    for proposal in PROPOSALS:
        policies = [p for p, info in analysis["methods"].items() if proposal in info["proposal_ids"]]
        if len(policies) != 1:
            raise ValueError(f"proposal does not identify one frozen method: {proposal}")
        policy = policies[0]
        path = source / "configs" / f"{policy}.json"
        config = runner.load_document(path)
        if config != analysis["methods"][policy]["effective_config"]:
            raise ValueError(f"source configuration changed: {proposal}")
        new_configs.append(config)
        new_methods.append({"policy_id": policy, "proposal": proposal,
                            "source_config_sha256": runner.sha(path)})
    new_policies = [c["policy_id"] for c in new_configs]
    if len(set(new_policies)) != 4 or set(new_policies).intersection(old_plan["policies"]):
        raise ValueError("execution methods must be four distinct new heuristics")
    selection.update(version=VERSION, reused_methods=selection.pop("methods"),
                     new_methods=new_methods, prior_campaign=str(prior))
    assets = {
        "selection.json": showdown.json_bytes(selection),
        "source_manifest.json": (source / "manifest.json").read_bytes(),
        "manifest.json": (prior / "manifest.json").read_bytes(),
        "reuse_evidence.json": showdown.json_bytes(reuse_evidence),
        "reused_results.json": showdown.json_bytes(reused_results),
    }
    print("Auditing the same executable, inputs, verifier and 300-second settings...", flush=True)
    with tempfile.TemporaryDirectory(prefix="qalm_extension_") as temporary:
        paths = []
        for config in old_configs + new_configs:
            changed = runner.validate_config({**copy.deepcopy(config), "budget_s": 300,
                "seeds": [0, 1], "resources": {**config["resources"], "workers": 4}})
            name = f"configs/{changed['policy_id']}.json"
            assets[name] = showdown.json_bytes(changed)
            path = Path(temporary) / Path(name).name
            path.write_bytes(assets[name])
            paths.append(path)
        jobs, policies = evaluator.prepare(paths, source / "manifest.json", binary,
                                           "promotion", 300, [0, 1], workers=4)
    selected_hashes = {r["sha256"] for r in selected}
    jobs = [j for j in jobs if j["identity"]["input"]["sha256"] in selected_hashes]
    old_index = {case_key(j): j for j in old_plan["jobs"]}
    reused_jobs, new_jobs = [], []
    for job in jobs:
        if job["identity"]["config"]["policy_id"] in new_policies:
            new_jobs.append(job)
        elif old_index.get(case_key(job)) != job:
            raise ValueError("new build, resources or protocol differs from the existing showdown")
        else:
            reused_jobs.append(job)
    if len(new_jobs) != 1200 or len(reused_jobs) != 600 or len(old_index) != 600:
        raise ValueError("extension requires exactly 1200 new and 600 reused jobs")
    if {j["job_id"] for j in reused_jobs} != set(reused_results):
        raise ValueError("reused cases do not match the original showdown")
    # Only these 1200 jobs can ever be passed to the execution scheduler.
    plan = evaluator.make_plan(new_jobs, policies, "promotion", workers=4)
    plan.update(extension_version=VERSION, reused_jobs=reused_jobs, prior_campaign=str(prior),
                comparison_selection_sha256=showdown.data_sha(assets["selection.json"]))
    assets["evaluation/evaluation_plan.json"] = showdown.json_bytes(plan)
    frozen = {
        "schema_version": 1, "version": VERSION,
        "driver_source_sha256": runner.sha(Path(__file__)),
        "source_campaign": str(source), "prior_campaign": str(prior), "binary": str(binary),
        "summary": {"circuits": 150, "new_methods": 4, "reused_methods": 2,
            "new_jobs": 1200, "reused_jobs": 600, "combined_jobs": 1800,
            "seeds": [0, 1], "workers": 4, "budget_s": 300,
            "new_optimization_work_s": 360000, "ideal_new_wall_hours": 25,
            "prior_observed_wall_hours": reuse_evidence["observed_wall_hours"],
            "historically_scaled_new_wall_hours": reuse_evidence["observed_wall_hours"] * 2,
            "estimated_wall_hours": [26, 28]},
        "reporting_rule": "exclude failed circuit/seed blocks from all six methods; no penalties",
        "objective": "mean_seed_averaged_circuit_total_gain",
        "scope": "same 150 training circuits; existing QALM/Sol measured in the prior batch",
    }
    return frozen, assets, plan


def combine(plan, reused, executed, bootstrap_samples=2000):
    """Compare every method on shared verified blocks, retaining failure evidence."""
    expected_new = {j["job_id"] for j in plan["jobs"]}
    expected_reused = {j["job_id"] for j in plan["reused_jobs"]}
    if expected_new.intersection(expected_reused) or set(reused) != expected_reused:
        raise ValueError("invalid reuse/execution job partition")
    if set(executed) - expected_new:
        raise ValueError("execution returned an unscheduled job")
    results = {**reused, **executed}
    jobs = plan["reused_jobs"] + plan["jobs"]
    pending = [j["job_id"] for j in jobs if j["job_id"] not in results
               or results[j["job_id"]]["status"] == "interrupted"]
    report = {"version": VERSION, "complete": not pending, "pending_job_ids": pending,
              "budget_s": 300, "seeds": [0, 1], "baseline": plan["policies"][0],
              "resources": plan["resources"], "scheduling": plan["scheduling"],
              "reused_job_ids": sorted(reused), "runs": results,
              "failure_penalties": False, "pairs": [], "policies": {},
              "scores": {}, "retained_cases": 0, "retained_circuits": 0,
              "excluded_cases": []}
    if pending:
        return report
    pairs = evaluator.pair_results(jobs, results, plan["policies"][0])
    bad_blocks = {(r["input_sha256"], r["seed"]) for r in pairs
                  if not r["candidate_eligible"] or not r["default_eligible"]}
    retained = [r for r in pairs if (r["input_sha256"], r["seed"]) not in bad_blocks]
    excluded = [r for r in pairs if (r["input_sha256"], r["seed"]) in bad_blocks]
    scores = evaluator.summarize_pairs(retained, plan["policies"][1:], bootstrap_samples) if retained else {}
    for policy, score in scores.items():
        score["excluded_equivalence_failures"] = sum(
            r["policy_id"] == policy and r["candidate_verdict"] == "fail" for r in pairs)
        score["excluded_baseline_equivalence_failures"] = sum(
            r["policy_id"] == policy and r["default_verdict"] == "fail" for r in pairs)
        if score["excluded_equivalence_failures"] or score["excluded_baseline_equivalence_failures"]:
            score["promotion_eligible"] = False
    report.update(pairs=pairs, paired_results=retained, scores=scores, policies=scores,
                  retained_cases=len({(r["input_sha256"], r["seed"]) for r in retained}),
                  retained_circuits=len({r["input_sha256"] for r in retained}),
                  excluded_cases=excluded)
    return report


def execute(out, plan):
    """Reuse frozen read-only results and dispatch only new-method jobs."""
    old_policies = {j["identity"]["config"]["policy_id"] for j in plan["reused_jobs"]}
    if any(j["identity"]["config"]["policy_id"] in old_policies for j in plan["jobs"]):
        raise ValueError("refusing to schedule a reused QALM/Sol method")
    evaluation = out / "evaluation"
    with runner.campaign_lock(evaluation):
        runner.write_json(out / "status.json", {"state": "running", "pid": __import__("os").getpid(),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "new_jobs": len(plan["jobs"]), "reused_jobs": len(plan["reused_jobs"])})
        observation = runner.resource_observation()
        results = evaluator.execute_cases(evaluation, plan["jobs"], plan["resources"]["workers"])
        reused = runner.load_document(out / "reused_results.json")
        report = combine(plan, reused, results)
        report.update(plan_sha256=runner.sha(evaluation / "evaluation_plan.json"),
                      resource_observation=observation,
                      prior_campaign=plan["prior_campaign"], method_names={
                          row["policy_id"]: row["proposal"]
                          for group in ("reused_methods", "new_methods")
                          for row in runner.load_document(out / "selection.json")[group]})
        runner.write_json(evaluation / "evaluation.json", report)
        comparison = {k: v for k, v in report.items() if k not in {"runs", "pairs", "policies"}}
        comparison["raw_evaluation_sha256"] = runner.sha(evaluation / "evaluation.json")
        runner.write_json(out / "comparison.json", comparison)
        lines = ["# Extended 300-second training comparison", "",
                 f"Complete: {report['complete']}. Existing QALM/Sol results reused; 1200 new jobs.", "",
                 "Same 150 training circuits, seeds 0/1, four workers; no held-out claim.",
                 "QALM/Sol ran in the earlier batch, so comparisons can include effects of machine load across batches.",
                 "Failed circuit/seed blocks are excluded from every method, without penalties.",
                 "Seed-average within circuits, then weight circuits equally.", "",
                 "| Method | Gate gain vs QALM | CX gain | Depth gain |", "|---|---:|---:|---:|"]
        for policy, score in sorted(report["scores"].items(),
                                    key=lambda item: -item[1]["metrics"]["total"]["mean_gain"]):
            values = [100 * score["metrics"][m]["mean_gain"] for m in evaluator.METRICS]
            lines.append(f"| {report['method_names'][policy]} | {values[0]:.3f}% | {values[1]:.3f}% | {values[2]:.3f}% |")
        (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        state = "complete" if report["complete"] else "interrupted"
        runner.write_json(out / "status.json", {"state": state,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "new_completed": len(results), "reused": len(reused),
            "pending": len(report["pending_job_ids"]),
            "status_counts": dict(Counter(r["status"] for r in results.values()))})
        print(json.dumps({"state": state, "new_results": len(results), "reused": len(reused)}), flush=True)
        return (int(any(not r.get("scoring_eligible") for r in results.values()))
                if report["complete"] else 130)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--prior", type=Path, default=PRIOR)
    parser.add_argument("--binary", type=Path, default=showdown.BINARY)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--background", action="store_true")
    args = parser.parse_args(argv)
    try:
        if sys.platform != "linux":
            raise ValueError("run through the Linux/WSL Python interpreter")
        out, source, prior, binary = (p.resolve() for p in (args.out, args.source, args.prior, args.binary))
        if (not out.is_relative_to(runner.RESULTS.resolve()) or out == runner.RESULTS.resolve()
                or any(out.is_relative_to(p) or p.is_relative_to(out) for p in (source, prior))):
            raise ValueError("output must be a separate new campaign under local_results/heuristic_search")
        out.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, str(Path(__file__).resolve()), "--out", str(out),
                   "--source", str(source), "--prior", str(prior), "--binary", str(binary), "--run"]
        with runner.campaign_lock(out):
            path = out / "extension_plan.json"
            saved = runner.load_document(path) if path.exists() else None
            if saved:
                showdown.audit_assets(out, saved)
                if saved["driver_source_sha256"] != runner.sha(Path(__file__)):
                    raise ValueError("extension driver changed; use a new campaign")
            elif any(p.name != ".lock" for p in out.iterdir()):
                raise ValueError("output exists without a complete freeze; use a new campaign")
            # The complete initial artifact audit is preserved as a hashed
            # snapshot. Reopen verifies that proof and all source result and
            # completion marker hashes, without re-reading 36,000 old logs.
            trusted_reuse = runner.load_document(out / "reuse_evidence.json") if saved else None
            frozen, assets, plan = prepare(source, prior, binary, trusted_reuse)
            assets["RUN.sh"] = ("#!/usr/bin/env bash\nset -euo pipefail\nexec " + shlex.join(command) + "\n").encode()
            frozen["assets_sha256"] = {name: showdown.data_sha(data) for name, data in assets.items()}
            if saved:
                if saved != frozen:
                    raise ValueError("extension plan or reused evidence changed; use a new campaign")
            else:
                for name, data in assets.items():
                    target = out / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as stream:
                        stream.write(data)
                runner.write_json(path, frozen)
            print(json.dumps({"output": str(out), **frozen["summary"]}, indent=2), flush=True)
            if args.run:
                return execute(out, plan)
        if args.background:
            with (out / "run.log").open("ab") as log:
                proc = subprocess.Popen(command, cwd=runner.PROJECT, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record = {"pid": proc.pid, "launched_utc": datetime.now(timezone.utc).isoformat(),
                      "argv": command, "log": str(out / "run.log")}
            runner.write_json(out / "launcher.json", record)
            print(json.dumps(record), flush=True)
        return 0
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
