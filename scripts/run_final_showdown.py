"""Freeze, check or launch the 300-second Sol versus QALM training showdown.

Default mode only prepares/checks the batch. Optimization requires --run.
Run in the Linux/WSL Python environment. No held-out split is opened.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import shlex
import sys
import tempfile

import evaluate_heuristic as evaluator
import run_heuristic as runner
from archive_io import audit_archive, read_bytes

VERSION = "final_showdown_train_300s_v1"
SOURCE = runner.PROJECT / "results/collected_round1_train_v2"
OUTPUT = runner.RESULTS / "final_showdown_train_300s_v1"
BINARY = runner.PROJECT / "local_results/build/optimizer/test_greedy_k_ablation"
PROPOSAL = "Sol_annealing_cool_local_basins"


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def data_sha(data):
    return hashlib.sha256(data).hexdigest()


def source_selection(source):
    """Audit the 60-second freeze and extract its retained circuit identities."""
    frozen = runner.load_document(source / "batch_plan.json")
    if (source / "ARCHIVE.json").is_file():
        audit_archive(source)
    for name, expected in frozen["assets_sha256"].items():
        path = (source / name).resolve()
        if not path.is_relative_to(source.resolve()) or data_sha(read_bytes(path)) != expected:
            raise ValueError(f"source frozen asset changed: {name}")
    status = runner.load_document(source / "batch_results.json")
    if not status["complete"] or status["pending_job_ids"]:
        raise ValueError("source batch is incomplete")
    if status["batch_plan_sha256"] != runner.sha(source / "batch_plan.json"):
        raise ValueError("source batch plan changed")
    if status["evaluation_sha256"] != data_sha(read_bytes(source / "evaluation/evaluation.json")):
        raise ValueError("source evaluation changed")
    provenance = runner.load_document(source / "phase7/provenance.json")
    for name in ("analysis.json", "tables/per_circuit.csv"):
        if runner.sha(source / "phase7" / name) != provenance["outputs_sha256"][name]:
            raise ValueError(f"source Phase 7 evidence changed: {name}")
    analysis = runner.load_document(source / "phase7/analysis.json")
    baseline = analysis["baseline_policy_id"]
    choices = [p for p, info in analysis["methods"].items() if PROPOSAL in info["proposal_ids"]]
    if len(choices) != 1 or analysis["leaderboard"][0]["policy_id"] != choices[0]:
        raise ValueError("requested Sol proposal is not the recorded top performer")
    candidate = choices[0]
    with (source / "phase7/tables/per_circuit.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["policy_id"] == baseline]
    selected = {r["input_sha256"] for r in rows}
    if len(selected) != len(rows) or len(rows) != analysis["counts"]["retained_circuits"]:
        raise ValueError("retained circuit identities are ambiguous or incomplete")
    manifest = runner.load_document(source / "manifest.json")
    if manifest["suite_id"] != "phase4_train_v1":
        raise ValueError("showdown must use the original training split")
    selected_rows = [r for r in manifest["circuits"] if r["sha256"] in selected]
    if len(selected_rows) != len(selected) or {(r["name"], r["sha256"]) for r in selected_rows} != {(r["circuit"], r["input_sha256"]) for r in rows}:
        raise ValueError("retained circuits differ from the frozen training manifest")
    policies = [baseline, candidate]
    configs = []
    for policy in policies:
        config = runner.load_document(source / "configs" / f"{policy}.json")
        if config != analysis["methods"][policy]["effective_config"]:
            raise ValueError("selected effective configuration changed")
        configs.append(config)
    excluded = [r for r in manifest["circuits"] if r["sha256"] not in selected]
    selection = {
        "version": VERSION, "source_campaign": str(source),
        "source_batch_plan_sha256": runner.sha(source / "batch_plan.json"),
        "source_phase7_analysis_sha256": runner.sha(source / "phase7/analysis.json"),
        "source_per_circuit_sha256": runner.sha(source / "phase7/tables/per_circuit.csv"),
        "selection": "same 150 circuits retained in the 60-second Phase 7 comparison",
        "excluded_circuits": [{"name": r["name"], "sha256": r["sha256"]} for r in excluded],
        "seeds": [0, 1],
        "prior_individual_failed_seed_cases": "scheduled afresh for both methods; no inherited seed omissions",
        "selected_input_sha256": sorted(selected),
        "methods": [{"policy_id": p, "proposal": analysis["methods"][p]["method"],
                     "source_config_sha256": runner.sha(source / "configs" / f"{p}.json")}
                    for p in policies],
    }
    return configs, selected_rows, selection


def prepare(source, binary):
    configs, selected, selection = source_selection(source)
    assets = {"selection.json": json_bytes(selection),
              "source_manifest.json": (source / "manifest.json").read_bytes(),
              "manifest.json": json_bytes({"schema_version": 1,
                  "suite_id": VERSION, "purpose": "300-second comparison on previously retained training circuits",
                  "source_suite_id": "phase4_train_v1", "circuits": selected})}
    with tempfile.TemporaryDirectory(prefix="qalm_showdown_") as temporary:
        paths = []
        for config in configs:
            changed = runner.validate_config({**copy.deepcopy(config), "budget_s": 300, "seeds": [0, 1],
                                             "resources": {**config["resources"], "workers": 4}})
            name = "configs/" + changed["policy_id"] + ".json"
            assets[name] = json_bytes(changed)
            path = Path(temporary) / Path(name).name
            path.write_bytes(assets[name])
            paths.append(path)
        # Audit the exact original frozen manifest through the existing evaluator.
        # Then select the already declared cohort; no benchmark freeze is edited.
        jobs, policies = evaluator.prepare(paths, source / "manifest.json", binary,
                                           "promotion", 300, [0, 1], workers=4)
    selected_hashes = {r["sha256"] for r in selected}
    jobs = [j for j in jobs if j["identity"]["input"]["sha256"] in selected_hashes]
    if len(jobs) != len(selected) * 4:
        raise ValueError("showdown does not have exactly two methods and two seeds per circuit")
    plan = evaluator.make_plan(jobs, policies, "promotion", workers=4)
    plan["comparison_selection_sha256"] = data_sha(assets["selection.json"])
    assets["evaluation/evaluation_plan.json"] = json_bytes(plan)
    assets["shortlist.json"] = json_bytes({"schema_version": 1,
        "config_sha256": [data_sha(assets["configs/" + p + ".json"]) for p in policies]})
    frozen = {"schema_version": 1, "version": VERSION, "prepared_without_execution": True,
              "driver_source_sha256": runner.sha(Path(__file__)),
              "source_campaign": str(source), "binary": str(binary),
              "summary": {"circuits": len(selected), "methods": 2, "jobs": len(jobs), "seeds": [0, 1],
                          "workers": 4, "budget_s": 300, "optimization_work_s": len(jobs) * 300,
                          "ideal_optimization_wall_s": len(jobs) * 300 / 4,
                          "estimated_wall_hours": [13, 14]},
              "reporting_rule": "exclude any newly failed circuit/seed block from both methods; no failure penalties",
              "native_evaluator_report": "preserved original contract; use comparison.json for the shared verified score",
              "objective": "mean_seed_averaged_circuit_total_gain",
              "scope": "same training circuits; not held-out generalization"}
    return frozen, assets, plan


def audit_assets(out, frozen):
    for name, expected in frozen["assets_sha256"].items():
        path = (out / name).resolve()
        if not path.is_relative_to(out.resolve()) or not path.is_file() or runner.sha(path) != expected:
            raise ValueError(f"showdown artifact changed or missing: {name}")


def write_comparison(out):
    raw = runner.load_document(out / "evaluation/evaluation.json")
    if not raw["complete"]:
        runner.write_json(out / "comparison.json", {"complete": False,
                          "pending_job_ids": raw["pending_job_ids"], "scores": {}})
        return
    pairs = raw["pairs"]
    retained = [r for r in pairs if r["candidate_eligible"] and r["default_eligible"]]
    excluded = [r for r in pairs if not r["candidate_eligible"] or not r["default_eligible"]]
    scores = evaluator.summarize_pairs(retained, list(raw["policies"])) if retained else {}
    for policy, summary in scores.items():
        failures = sum(r["policy_id"] == policy and r["candidate_verdict"] == "fail" for r in pairs)
        baseline_failures = sum(r["policy_id"] == policy and r["default_verdict"] == "fail" for r in pairs)
        summary["excluded_equivalence_failures"] = failures
        summary["excluded_baseline_equivalence_failures"] = baseline_failures
        if failures or baseline_failures:
            summary["promotion_eligible"] = False
    runner.write_json(out / "comparison.json", {
        "version": VERSION, "complete": True, "budget_s": 300, "failure_penalties": False,
        "retained_cases": len(retained), "excluded_cases": excluded,
        "retained_circuits": len({r["input_sha256"] for r in retained}),
        "scores": scores, "paired_results": retained,
        "raw_evaluation_sha256": runner.sha(out / "evaluation/evaluation.json"),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--run", action="store_true", help="start/resume the prepared 13–14 hour batch")
    args = parser.parse_args(argv)
    try:
        if sys.platform != "linux":
            raise ValueError("prepare and launch through the Linux/WSL Python interpreter")
        out, source, binary = args.out.resolve(), args.source.resolve(), args.binary.resolve()
        if not out.is_relative_to(runner.RESULTS.resolve()) or out == runner.RESULTS.resolve() or out == source or source.is_relative_to(out):
            raise ValueError("output must be a new separate child of local_results/heuristic_search")
        out.mkdir(parents=True, exist_ok=True)
        with runner.campaign_lock(out):
            frozen_path = out / "showdown_plan.json"
            saved = runner.load_document(frozen_path) if frozen_path.exists() else None
            if saved:
                audit_assets(out, saved)
                if saved["driver_source_sha256"] != runner.sha(Path(__file__)):
                    raise ValueError("showdown driver changed; use a new campaign")
                plan = runner.load_document(out / "evaluation/evaluation_plan.json")
                if plan["resource_capacity"] != runner.resource_capacity():
                    raise ValueError("resource capacity changed; use a new campaign")
            elif any(p.name != ".lock" for p in out.iterdir()):
                raise ValueError("output exists without a complete freeze; use a new campaign")
            print("Auditing original cohort, selected controls, frozen build and new 300-second jobs...", flush=True)
            frozen, assets, plan = prepare(source, binary)
            command = [sys.executable, str(Path(__file__).resolve()), "--out", str(out),
                       "--source", str(source), "--binary", str(binary), "--run"]
            assets["RUN.sh"] = ("#!/usr/bin/env bash\nset -euo pipefail\nexec " + shlex.join(command) + "\n").encode()
            frozen["assets_sha256"] = {name: data_sha(data) for name, data in assets.items()}
            if saved:
                if saved != frozen:
                    raise ValueError("showdown execution plan changed; use a new campaign")
            else:
                for name, data in assets.items():
                    path = out / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("xb") as stream:
                        stream.write(data)
                runner.write_json(frozen_path, frozen)
            print(json.dumps({"prepared": True, "execution_requested": args.run,
                              "output": str(out), **frozen["summary"]}, indent=2), flush=True)
            if not args.run:
                return 0
            code = evaluator.evaluate_campaign(out / "evaluation", plan, resume=True)
            write_comparison(out)
            return code
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
