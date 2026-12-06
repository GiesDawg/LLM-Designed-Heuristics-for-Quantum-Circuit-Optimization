"""Rank a frozen batch and export circuit tables, charts and an offline HTML report.

The Phase 7 comparison excludes a circuit/seed block from EVERY method if any
method was ineligible. This user-requested retrospective rule applies no failure
penalties. The original execution/evaluation files are read only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import math
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
import zipfile

import numpy as np
import pandas as pd
from archive_io import audit_archive, read_bytes, read_json as archive_json

PROJECT = Path(__file__).resolve().parents[1]
VERSION = "phase7_shared_verified_cases_v1"
METRICS = ("total", "cx", "depth")
BOOTSTRAP_SEED = 4104
BOOTSTRAP_SAMPLES = 2000
BASE_LABEL = "Base QALM"
COLORS = {"qalm": "#4361a0", "annealing": "#d26a2b", "bandit": "#268674",
          "mcts": "#875ba6", "vns": "#be4e68"}


def sha(path):
    return hashlib.sha256(read_bytes(path)).hexdigest()


def canonical_sha(document):
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path):
    return archive_json(path)


def write_json(path, document):
    Path(path).write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def gain(reference, candidate):
    return (reference - candidate) / max(reference, 1)


def shared_cohort(jobs, runs, policies):
    """Keep identical valid blocks for all methods, retaining remaining seeds.

    Invalid or missing outputs never become observations or receive a penalty.
    A circuit with one surviving seed keeps the same circuit weight as others.
    """
    blocks = defaultdict(dict)
    for job in jobs:
        ident = job["identity"]
        key = (ident["input"]["sha256"], ident["seed"])
        policy = ident["config"]["policy_id"]
        if policy in blocks[key]:
            raise ValueError("duplicate method within a circuit/seed block")
        run = runs.get(job["job_id"])
        if run is None or run.get("status") == "interrupted":
            raise ValueError("incomplete batch; finish execution before reporting")
        blocks[key][policy] = (job, run)
    included, excluded = {}, []
    for key, methods in blocks.items():
        if set(methods) != set(policies):
            raise ValueError("incomplete shared method coverage")
        failed = []
        for policy, (job, run) in methods.items():
            valid = (run.get("scoring_eligible", False)
                     and run.get("verification", {}).get("verdict") in {"pass", "pass_rounding"}
                     and run.get("output_metrics") is not None)
            if not valid:
                failed.append({"policy_id": policy, "job_id": job["job_id"],
                               "status": run["status"],
                               "verdict": run.get("verification", {}).get("verdict", "unverifiable"),
                               "optimizer_exit_code": run.get("process", {}).get("exit_code"),
                               "verifier_timeout": run.get("verification_process", {}).get("timed_out", False)})
        first = next(iter(methods.values()))[0]["identity"]["input"]
        if failed:
            excluded.append({"circuit": first["name"], "input_sha256": key[0], "seed": key[1],
                             "all_methods_failed": len(failed) == len(policies), "failures": failed})
        else:
            included[key] = methods
    if not included:
        raise ValueError("no shared verified cases remain")
    excluded.sort(key=lambda row: (row["circuit"], row["seed"]))
    return included, excluded


def bootstrap_summary(circuit_rows):
    """Equal-weight circuits, with deterministic whole-family bootstrap draws.

    The order statistic convention and family resampling match Phase 4. Using
    matrix sums only avoids repeating the same 2000 draws for every method.
    """
    families = sorted({r["family_group"] for r in circuit_rows})
    sizes = np.array([sum(r["family_group"] == f for r in circuit_rows) for f in families])
    rng = random.Random(BOOTSTRAP_SEED)
    weights = np.zeros((BOOTSTRAP_SAMPLES, len(families)), dtype=int)
    for row in weights:
        for index in rng.choices(range(len(families)), k=len(families)):
            row[index] += 1
    metrics = {}
    for metric in METRICS:
        values = [r["gains"][metric] for r in circuit_rows]
        sums = np.array([sum(r["gains"][metric] for r in circuit_rows if r["family_group"] == f)
                         for f in families])
        draws = np.sort(weights @ sums / (weights @ sizes))
        metrics[metric] = {
            "mean_gain": statistics.mean(values), "median_gain": statistics.median(values),
            "win_rate": sum(v > 1e-12 for v in values) / len(values),
            "tie_rate": sum(abs(v) <= 1e-12 for v in values) / len(values),
            "loss_rate": sum(v < -1e-12 for v in values) / len(values),
            "family_bootstrap_95": [float(draws[int(p * (len(draws) - 1))]) for p in (.025, .975)],
            "family_mean_gain": float(np.mean(sums / sizes)),
        }
    return metrics


def assign_ranks(rows, field="mean_gate_gain_pct"):
    """Competition ranks; exact score ties share rank without secondary metrics."""
    rows = sorted(rows, key=lambda row: (-row[field], row["method"]))
    rank, previous = 0, None
    for position, row in enumerate(rows, 1):
        if previous is None or row[field] != previous:
            rank = position
        row["rank"] = rank
        previous = row[field]
    return rows


def pareto_ids(rows):
    fields = ("mean_gate_gain_pct", "mean_cx_gain_pct", "mean_depth_gain_pct")
    return [r["policy_id"] for r in rows if not any(
        all(other[f] >= r[f] for f in fields) and any(other[f] > r[f] for f in fields)
        for other in rows)]


def audit_campaign(campaign):
    portable = (campaign / "ARCHIVE.json").is_file()
    if portable:
        audit_archive(campaign)
    frozen = read_json(campaign / "batch_plan.json")
    status = read_json(campaign / "batch_results.json")
    for name, expected in frozen["assets_sha256"].items():
        path = (campaign / name).resolve()
        if not path.is_relative_to(campaign) or sha(path) != expected:
            raise ValueError(f"frozen asset hash mismatch: {name}")
    for name, expected in [("batch_plan.json", status["batch_plan_sha256"]),
                           ("evaluation/evaluation.json", status["evaluation_sha256"])]:
        if sha(campaign / name) != expected:
            raise ValueError(f"completed batch evidence hash mismatch: {name}")
    evaluation = read_json(campaign / "evaluation/evaluation.json")
    plan = read_json(campaign / "evaluation/evaluation_plan.json")
    if sha(campaign / "evaluation/evaluation_plan.json") != evaluation["plan_sha256"]:
        raise ValueError("evaluation plan hash mismatch")
    if not evaluation["complete"] or evaluation["pending_job_ids"] or not status["complete"]:
        raise ValueError("batch is incomplete")
    if set(evaluation["runs"]) != {j["job_id"] for j in plan["jobs"]}:
        raise ValueError("execution results do not match scheduled jobs")
    if evaluation["budget_s"] != 60 or evaluation["seeds"] != [0, 1]:
        raise ValueError("expected the paired 60-second batch with seeds 0 and 1")
    scorer = PROJECT / "scripts/evaluate_heuristic.py"
    if not portable and sha(scorer) != evaluation["scoring_source_sha256"]:
        raise ValueError("local scorer differs from the completed evaluation")
    # Rebuild the recorded original pairs from immutable identities and results.
    # This reads evidence only and never calls execution, resume or verification.
    import evaluate_heuristic as evaluator
    if evaluator.pair_results(plan["jobs"], evaluation["runs"], evaluation["baseline"]) != evaluation["pairs"]:
        raise ValueError("recorded paired scores disagree with raw run results")
    return frozen, evaluation, plan, read_json(campaign / "collection_audit.json"), read_json(campaign / "proposal_jobs.json")


def make_analysis(frozen, evaluation, plan, audit, mapping):
    policies = plan["policies"]
    baseline = evaluation["baseline"]
    if policies[0] != baseline:
        raise ValueError("baseline identity mismatch")
    included, excluded = shared_cohort(plan["jobs"], evaluation["runs"], policies)
    submissions = {r["index"]: r["submission"] for r in audit["submissions"]}
    info = {baseline: {"method": BASE_LABEL, "optimizer": "qalm", "proposal_ids": [],
                       "source_label": "artifact configuration a", "attribution_basis": "frozen baseline",
                       "rationales": [], "heuristic_sha256": audit["baseline_heuristic_sha256"]}}
    for group in mapping["heuristics"]:
        if group["matches_baseline"]:
            continue
        entries = [submissions[i] for i in group["proposal_indices"]]
        explicit_sources = [s.get("source_model") or s.get("model") or s.get("source") for s in entries]
        sources = [str(s) for s in explicit_sources if s]
        inferred = sorted({s["proposal_id"].split("_")[0] for s in entries})
        info[group["policy_id"]] = {
            "method": " / ".join(group["proposal_ids"]), "optimizer": entries[0].get("optimizer", "qalm"),
            "proposal_ids": group["proposal_ids"], "source_label": " / ".join(sources or inferred),
            "attribution_basis": "submission metadata" if sources else "proposal ID prefix; model version not provided",
            "rationales": [s.get("rationale", "") for s in entries],
            "heuristic_sha256": group["heuristic_sha256"], "submission_metadata": entries,
        }
    grouped = defaultdict(list)
    run_rows = []
    for (input_sha, seed), methods in included.items():
        default = methods[baseline][1]
        for policy, (job, run) in methods.items():
            inp = job["identity"]["input"]
            gains = {m: gain(default["output_metrics"][m], run["output_metrics"][m]) for m in METRICS}
            record = {"policy_id": policy, "input_sha256": input_sha, "seed": seed,
                      "circuit": inp["name"], "family_group": inp["family_group"],
                      "job_id": job["job_id"], "run": run, "gains": gains}
            grouped[(policy, input_sha)].append(record)
            row = {k: v for k, v in record.items() if k not in {"run", "gains"}}
            row.update({"method": info[policy]["method"], "verification": run["verification"]["verdict"],
                        "starting_gates": run["input_metrics"]["total"], "n_qubits": inp["n_qubits"],
                        "budget_s": 60, "optimizer_wall_s": run.get("process", {}).get("wall_s"),
                        "verification_wall_s": run.get("verification_process", {}).get("wall_s"),
                        "checkpoint_elapsed_s": run.get("checkpoint", {}).get("elapsed_s"),
                        "output_sha256": run.get("output_sha256")})
            for m in METRICS:
                row[m] = run["output_metrics"][m]
                row[f"base_{m}"] = default["output_metrics"][m]
                row[f"{m}_gain_pct"] = 100 * gains[m]
            run_rows.append(row)
    circuits = defaultdict(list)
    for (policy, input_sha), records in grouped.items():
        inp = records[0]["run"]["input_metrics"]
        if len({r["run"]["input_metrics"]["total"] for r in records}) != 1:
            raise ValueError("starting gate count differs across seeds")
        row = {"policy_id": policy, "method": info[policy]["method"], "input_sha256": input_sha,
               "circuit": records[0]["circuit"], "family_group": records[0]["family_group"],
               "seeds": sorted(r["seed"] for r in records), "retained_seeds": len(records),
               "starting_gates": inp["total"], "n_qubits": inp["n_qubits"],
               "gains": {m: statistics.mean(r["gains"][m] for r in records) for m in METRICS}}
        for m in METRICS:
            values = [r["run"]["output_metrics"][m] for r in records]
            row[f"mean_{m}"] = statistics.mean(values)
            row[f"best_{m}"] = min(values)
        row["gate_reduction"] = inp["total"] - row["mean_total"]
        row["gate_reduction_pct"] = 100 * gain(inp["total"], row["mean_total"])
        row["best_total_seed"] = min(records, key=lambda r: (r["run"]["output_metrics"]["total"], r["seed"]))["seed"]
        circuits[policy].append(row)
    leaderboard = []
    for policy in policies:
        rows = sorted(circuits[policy], key=lambda r: r["circuit"])
        circuits[policy] = rows
        summary = bootstrap_summary(rows)
        full = [r for r in rows if r["retained_seeds"] == len(evaluation["seeds"])]
        raw_runs = [r["run"] for (p, _), records in grouped.items() if p == policy for r in records]
        config = next(j["identity"]["config"] for j in plan["jobs"] if j["identity"]["config"]["policy_id"] == policy)
        info[policy]["effective_config"] = config
        info[policy]["config_sha256"] = canonical_sha(config)
        info[policy]["metrics"] = summary
        gate = summary["total"]
        leader = {"policy_id": policy, "method": info[policy]["method"], "optimizer": info[policy]["optimizer"],
                  "source_label": info[policy]["source_label"], "circuits": len(rows), "retained_runs": len(raw_runs),
                  "one_seed_circuits": sum(r["retained_seeds"] == 1 for r in rows),
                  "mean_gate_gain_pct": 100 * gate["mean_gain"], "median_gate_gain_pct": 100 * gate["median_gain"],
                  "ci_low_pct": 100 * gate["family_bootstrap_95"][0], "ci_high_pct": 100 * gate["family_bootstrap_95"][1],
                  "wins": sum(r["gains"]["total"] > 1e-12 for r in rows),
                  "ties": sum(abs(r["gains"]["total"]) <= 1e-12 for r in rows),
                  "losses": sum(r["gains"]["total"] < -1e-12 for r in rows),
                  "family_balanced_gate_gain_pct": 100 * gate["family_mean_gain"],
                  "mean_cx_gain_pct": 100 * summary["cx"]["mean_gain"],
                  "mean_depth_gain_pct": 100 * summary["depth"]["mean_gain"],
                  "mean_input_gate_reduction_pct": statistics.mean(r["gate_reduction_pct"] for r in rows),
                  "complete_circuits_gate_gain_pct": 100 * statistics.mean(r["gains"]["total"] for r in full) if full else None,
                  "complete_circuits": len(full),
                  "strict_passes": sum(r["verification"]["verdict"] == "pass" for r in raw_runs),
                  "rounding_passes": sum(r["verification"]["verdict"] == "pass_rounding" for r in raw_runs),
                  "mean_optimizer_wall_s": statistics.mean(r["process"]["wall_s"] for r in raw_runs),
                  "mean_verification_wall_s": statistics.mean(r["verification_process"]["wall_s"] for r in raw_runs),
                  "config_sha256": info[policy]["config_sha256"],
                  "eligible_on_revised_cohort": True}
        leaderboard.append(leader)
    candidates = assign_ranks([r for r in leaderboard if r["policy_id"] != baseline])
    base = next(r for r in leaderboard if r["policy_id"] == baseline)
    base["rank"] = None
    order = [baseline] + [r["policy_id"] for r in candidates]
    for index, policy in enumerate(order):
        info[policy]["code"] = "BASE" if index == 0 else f"H{index:02d}"
    frontier = pareto_ids(candidates + [base])
    for r in candidates + [base]:
        r["pareto_frontier"] = r["policy_id"] in frontier
    lookup = {(p, r["circuit"]): r for p in order for r in circuits[p]}
    names = sorted((r["circuit"] for r in circuits[baseline]), key=lambda name: (
        -max(lookup[(p, name)]["gains"]["total"] for p in order[1:]), name))
    analysis = {"version": VERSION, "batch_id": frozen["batch_id"],
                "protocol": {"rule": "exclude every circuit/seed block where any method is ineligible; no penalties",
                             "authorization": "User requested disregarding the common failed circuit and three failure cases",
                             "selection_timing": "retrospective user-requested revision after the 60-second batch",
                             "aggregation": "mean paired normalized gain across retained seeds within each circuit, then equal-weight circuits",
                             "budget_s": 60, "scheduled_seeds": [0, 1],
                             "bootstrap_samples": BOOTSTRAP_SAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
                             "bootstrap_unit": "whole family clusters; pointwise 95%, not adjusted for selecting among proposals",
                             "rank_ties": "exact score ties share rank; no secondary metric",
                             "best_gate_count": "minimum across retained verified seeds; descriptive, up to two 60-second attempts"},
                "counts": {**frozen["summary"], "retained_circuits": len(names), "retained_cases_per_method": len(included),
                           "retained_runs": len(run_rows), "excluded_case_blocks": len(excluded),
                           "excluded_runs_from_comparison": len(excluded) * len(policies),
                           "eligible_proposals_on_revised_cohort": len(candidates),
                           "complete_two_seed_circuits": base["complete_circuits"],
                           "retained_families": len({r["family_group"] for r in circuits[baseline]})},
                "baseline_policy_id": baseline, "leaderboard": candidates, "baseline": base,
                "methods": info, "pareto_policy_ids": frontier, "excluded_cases": excluded,
                "raw_status_counts": dict(Counter(r["status"] for r in evaluation["runs"].values())),
                "raw_verdict_counts": dict(Counter(r.get("verification", {}).get("verdict", "unverifiable") for r in evaluation["runs"].values())),
                "original_failure_penalized_evaluation": "../evaluation/evaluation.json.gz; original scores, portable metadata"}
    return analysis, order, names, lookup, circuits, run_rows


def make_tables(analysis, order, names, lookup, circuits, run_rows):
    info, base = analysis["methods"], analysis["baseline_policy_id"]
    tables = {"leaderboard": pd.DataFrame(analysis["leaderboard"]),
              "baseline_summary": pd.DataFrame([analysis["baseline"]]),
              "per_run": pd.DataFrame(run_rows)}
    specifications = {
        "average_gate_reduction_pct": lambda r: r["gate_reduction_pct"],
        "average_gate_reduction_gates": lambda r: r["gate_reduction"],
        "average_gate_count": lambda r: r["mean_total"],
        "best_gate_count": lambda r: r["best_total"],
        "paired_gate_gain_vs_qalm_pct": lambda r: 100 * r["gains"]["total"],
        "paired_cx_gain_vs_qalm_pct": lambda r: 100 * r["gains"]["cx"],
        "paired_depth_gain_vs_qalm_pct": lambda r: 100 * r["gains"]["depth"],
        "retained_seed_count": lambda r: r["retained_seeds"],
        "best_gate_count_seed": lambda r: r["best_total_seed"],
    }
    for name, value in specifications.items():
        rows = []
        for circuit in names:
            row = lookup[(base, circuit)]
            entry = {"starting_gates": row["starting_gates"], "circuit": circuit,
                     "family_group": row["family_group"], "n_qubits": row["n_qubits"],
                     "retained_seeds": row["retained_seeds"]}
            entry.update({info[p]["method"]: value(lookup[(p, circuit)]) for p in order})
            rows.append(entry)
        tables[name] = pd.DataFrame(rows)
    per_circuit = []
    for p in order:
        for row in circuits[p]:
            flat = {k: v for k, v in row.items() if k not in {"seeds", "gains"}}
            flat["seeds"] = ",".join(map(str, row["seeds"]))
            flat.update({f"{m}_gain_pct": 100 * row["gains"][m] for m in METRICS})
            per_circuit.append(flat)
    tables["per_circuit"] = pd.DataFrame(per_circuit)
    families = []
    size_rows = []
    for p in order:
        subsets = defaultdict(list)
        sizes = defaultdict(list)
        for row in circuits[p]:
            subsets[row["family_group"]].append(row)
            count = row["starting_gates"]
            sizes["<100" if count < 100 else "100-499" if count < 500 else "500-1999" if count < 2000 else ">=2000"].append(row)
        for collection, target, label in [(subsets, families, "family"), (sizes, size_rows, "starting_gate_bin")]:
            for key, rows in collection.items():
                entry = {"method": info[p]["method"], "policy_id": p, label: key, "circuits": len(rows)}
                for m in METRICS:
                    entry[f"mean_{m}_gain_pct"] = 100 * statistics.mean(r["gains"][m] for r in rows)
                entry["wins"] = sum(r["gains"]["total"] > 1e-12 for r in rows)
                entry["losses"] = sum(r["gains"]["total"] < -1e-12 for r in rows)
                target.append(entry)
    tables["family_comparison"] = pd.DataFrame(families)
    tables["size_comparison"] = pd.DataFrame(size_rows)
    # A shared seed subset is used for both sides of every head-to-head comparison.
    pairwise, tie_matrix = [], []
    for p in order:
        row, ties = {"method": info[p]["method"]}, {"method": info[p]["method"]}
        for q in order:
            deltas = [lookup[(q, n)]["mean_total"] - lookup[(p, n)]["mean_total"] for n in names]
            row[info[q]["method"]] = 100 * sum(v > 0 for v in deltas) / len(deltas)
            ties[info[q]["method"]] = 100 * sum(v == 0 for v in deltas) / len(deltas)
        pairwise.append(row)
        tie_matrix.append(ties)
    tables["head_to_head_win_pct"] = pd.DataFrame(pairwise)
    tables["head_to_head_tie_pct"] = pd.DataFrame(tie_matrix)
    consistency = []
    for p in order:
        rows = [r for r in run_rows if r["policy_id"] == p]
        entry = {"method": info[p]["method"]}
        for seed in (0, 1):
            observations = [r for r in rows if r["seed"] == seed]
            entry[f"seed_{seed}_cases"] = len(observations)
            entry[f"seed_{seed}_gate_gain_pct"] = statistics.mean(r["total_gain_pct"] for r in observations)
        complete = [n for n in names if lookup[(p, n)]["retained_seeds"] == 2]
        output_by_case = {(r["circuit"], r["seed"]): r["total"] for r in rows}
        entry["two_seed_circuits"] = len(complete)
        entry["mean_seed_gate_spread_pct_of_input"] = statistics.mean(
            100 * abs(output_by_case[(n, 0)] - output_by_case[(n, 1)]) / max(lookup[(p, n)]["starting_gates"], 1)
            for n in complete) if complete else None
        entry["same_gate_count_seed_pct"] = 100 * sum(output_by_case[(n, 0)] == output_by_case[(n, 1)] for n in complete) / len(complete) if complete else None
        consistency.append(entry)
    tables["seed_consistency"] = pd.DataFrame(consistency)
    leader = order[1]
    comparisons = []
    for opponent in order:
        if opponent == leader:
            continue
        differences = [{"family_group": lookup[(leader, n)]["family_group"],
                        "gains": {m: lookup[(leader, n)]["gains"][m] - lookup[(opponent, n)]["gains"][m]
                                  for m in METRICS}} for n in names]
        summary = bootstrap_summary(differences)["total"]
        comparisons.append({"leader": info[leader]["method"], "opponent": info[opponent]["method"],
                            "mean_gate_gain_gap_pp": 100 * summary["mean_gain"],
                            "ci_low_pp": 100 * summary["family_bootstrap_95"][0],
                            "ci_high_pp": 100 * summary["family_bootstrap_95"][1]})
    tables["leader_comparison"] = pd.DataFrame(comparisons)
    excluded = []
    for block in analysis["excluded_cases"]:
        for fail in block["failures"]:
            excluded.append({**{k: v for k, v in block.items() if k != "failures"},
                             **fail, "method": info[fail["policy_id"]]["method"]})
    tables["excluded_failures"] = pd.DataFrame(excluded)
    tables["method_key"] = pd.DataFrame([
        {"code": info[p]["code"], "method": info[p]["method"], "optimizer": info[p]["optimizer"],
         "source_label": info[p]["source_label"], "attribution_basis": info[p]["attribution_basis"],
         "policy_id": p, "config_sha256": info[p]["config_sha256"],
         "rationale": "\n".join(info[p]["rationales"])} for p in order])
    return tables


def phase_table(evaluation, analysis, tables):
    rows = []
    ordered = sorted(analysis["methods"], key=lambda p: analysis["methods"][p]["code"])
    for policy in ordered:
        method = analysis["methods"][policy]
        runs = [evaluation["runs"][r.job_id] for r in tables["per_run"].itertuples() if r.policy_id == policy]
        phases = [phase for r in runs for phase in r.get("phase_statistics", [])]
        elapsed = sum(r.get("optimizer_elapsed_s", 0) for r in runs)
        grouped = defaultdict(list)
        for phase in phases:
            grouped[phase["phase"]].append(phase)
        entry = {"method": method["method"], "runs": len(runs),
                 "runs_with_telemetry": sum(bool(r.get("phase_statistics")) for r in runs),
                 "mean_checkpoint_count": statistics.mean(r.get("checkpoint_count", 0) for r in runs),
                 "mean_peak_rss_mib": statistics.mean(r["process"]["peak_rss_kib"] / 1024 for r in runs),
                 "max_peak_rss_mib": max(r["process"]["peak_rss_kib"] / 1024 for r in runs)}
        for phase, label in [("greedy", "greedy"), ("search", "search")]:
            entry[f"{label}_recorded_wall_pct"] = 100 * sum(r.get("wall_s", 0) for r in grouped[phase]) / max(elapsed, 1)
        entry["recorded_roqc_s_per_run"] = sum(r.get("roqc_s", 0) for r in phases) / len(runs)
        entry["recorded_roqc_calls_per_run"] = sum(r.get("roqc_calls", 0) for r in phases) / len(runs)
        rows.append(entry)
    tables["phase_statistics"] = pd.DataFrame(rows)


def make_charts(out, analysis, order, names, lookup, tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "savefig.facecolor": "white"})
    chart_dir = out / "charts"
    chart_dir.mkdir(exist_ok=True)
    charts = []
    rows = analysis["leaderboard"]
    info = analysis["methods"]
    labels = [info[r["policy_id"]]["code"] + "  " + r["method"].replace("_", " ") for r in rows]
    colors = [COLORS[r["optimizer"]] for r in rows]
    y = np.arange(len(rows))

    def save(fig, name, caption):
        fig.savefig(chart_dir / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(chart_dir / f"{name}.svg", bbox_inches="tight")
        plt.close(fig)
        charts.append({"name": name, "caption": caption})

    fig, ax = plt.subplots(figsize=(12, 7.5))
    for i, r in enumerate(rows):
        ax.plot([r["ci_low_pct"], r["ci_high_pct"]], [i, i], color=colors[i], lw=2)
        ax.scatter(r["mean_gate_gain_pct"], i, color=colors[i], s=55, zorder=3)
    ax.axvline(0, color="#596273", lw=1, ls="--")
    ax.set(yticks=y, yticklabels=labels, xlabel="Mean paired total-gate gain over base QALM (%)",
           title="Heuristic ranking with 95% family bootstrap intervals")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    save(fig, "ranking_intervals", "Shared verified cases; equal circuit weights. Positive favors the proposal. Intervals resample seven whole families and are pointwise, without adjustment for selecting the best proposal.")

    fig, ax = plt.subplots(figsize=(12, 7))
    wins = np.array([r["wins"] / r["circuits"] * 100 for r in rows])
    ties = np.array([r["ties"] / r["circuits"] * 100 for r in rows])
    losses = 100 - wins - ties
    for data, left, color, label in [(wins, np.zeros(len(y)), "#278777", "Win"),
                                      (ties, wins, "#cbd1d9", "Tie"), (losses, wins + ties, "#c35b63", "Loss")]:
        ax.barh(y, data, left=left, color=color, label=label)
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 100), xlabel="Circuits (%)",
           title="How often each heuristic beats base QALM")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False)
    fig.tight_layout()
    save(fig, "win_tie_loss", "Wins and losses compare seed-mean paired gate gains on each retained circuit; near-zero gains within 1e-12 are ties.")

    family = tables["family_comparison"]
    fam_order = sorted(family["family"].unique(), key=lambda f: -int(family[family.family == f].iloc[0].circuits))
    grid = np.array([[family[(family.method == r["method"]) & (family.family == f)].iloc[0].mean_total_gain_pct for f in fam_order] for r in rows])
    fig, ax = plt.subplots(figsize=(13, 8))
    bound = max(float(np.max(np.abs(grid))), .01)
    im = ax.imshow(grid, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound), aspect="auto")
    fam_labels = [f.replace("_", "\n") + f"\n(n={int(family[family.family == f].iloc[0].circuits)})" for f in fam_order]
    ax.set(xticks=range(len(fam_order)), xticklabels=fam_labels, yticks=y, yticklabels=labels,
           title="Family-specific paired gate gain over base QALM")
    for i in range(len(rows)):
        for j in range(len(fam_order)):
            ax.text(j, i, f"{grid[i,j]:+.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="Mean paired gate gain (%)", shrink=.7)
    fig.tight_layout()
    save(fig, "family_heatmap", "Each cell averages circuits within a family. Method order follows the main ranking; family sizes expose how the circuit-weighted objective differs from equal-family weighting.")

    matrix = np.array([[100 * lookup[(p, n)]["gains"]["total"] for p in order[1:]] for n in names])
    bound = max(float(np.percentile(np.abs(matrix), 95)), .1)
    fig, ax = plt.subplots(figsize=(12, 23))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=-bound, vmax=bound, aspect="auto", interpolation="nearest")
    ax.set(xticks=range(len(rows)), xticklabels=[info[p]["code"] for p in order[1:]],
           yticks=range(len(names)), yticklabels=names, title="Per-circuit paired total-gate gain (%)")
    ax.tick_params(axis="y", labelsize=6)
    ax.xaxis.tick_top()
    fig.colorbar(im, ax=ax, shrink=.3, label="Gain (%) — color clipped at the 95th absolute percentile")
    fig.tight_layout()
    save(fig, "circuit_heatmap", "Rows sort by the best proposal gain on that circuit; columns follow overall performance. Color saturation is clipped for readability; CSV and HTML tables contain the exact values.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True)
    for ax, field, label in [(axes[0], "mean_cx_gain_pct", "Mean paired CX gain (%)"),
                             (axes[1], "mean_depth_gain_pct", "Mean paired depth gain (%)")]:
        for r, color in zip(rows, colors):
            ax.scatter(r["mean_gate_gain_pct"], r[field], color=color, s=70)
            ax.annotate(info[r["policy_id"]]["code"], (r["mean_gate_gain_pct"], r[field]),
                        xytext=(4, 5), textcoords="offset points", fontsize=8)
        ax.scatter(0, 0, color="#1b2430", marker="*", s=150, label="Base QALM")
        ax.axhline(0, color="#929ba8", lw=.8)
        ax.axvline(0, color="#929ba8", lw=.8)
        ax.set(xlabel="Mean paired total-gate gain (%)", ylabel=label)
        ax.grid(alpha=.15)
    fig.suptitle("Gate, CX and depth tradeoffs", fontweight="bold")
    fig.tight_layout()
    save(fig, "metric_tradeoffs", "Upper-right favors a proposal on both displayed metrics. Labels map to the method key. The Pareto table uses all three mean gains together.")

    fig, ax = plt.subplots(figsize=(12, 7.5))
    data = [[100 * lookup[(p, n)]["gains"]["total"] for n in names] for p in order[1:]]
    boxes = ax.boxplot(data, orientation="horizontal", tick_labels=labels, showfliers=True,
                       patch_artist=True, flierprops={"markersize": 3, "alpha": .5})
    for box, color in zip(boxes["boxes"], colors):
        box.set_facecolor(color)
        box.set_alpha(.5)
    ax.axvline(0, color="#596273", ls="--", lw=1)
    ax.set(xlabel="Per-circuit paired gate gain (%)", title="Distribution across circuits, including outliers")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    save(fig, "gain_distributions", "Medians, interquartile ranges, 1.5-IQR whiskers and individual outliers show whether an average is driven by a small number of circuits.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.2, 1]})
    seeds = tables["seed_consistency"].set_index("method")
    for i, r in enumerate(rows):
        vals = [seeds.loc[r["method"], f"seed_{s}_gate_gain_pct"] for s in (0, 1)]
        axes[0].plot(vals, [i, i], color=colors[i])
        axes[0].scatter(vals[0], i, color=colors[i], marker="o")
        axes[0].scatter(vals[1], i, color=colors[i], marker="x")
    axes[0].set(yticks=y, yticklabels=labels, xlabel="Mean gain within each retained seed cohort (%)",
                title="Seed 0 (circle) and seed 1 (cross)")
    axes[0].invert_yaxis()
    axes[0].axvline(0, color="#929ba8", lw=.8)
    for r in rows:
        axes[1].scatter(r["mean_gate_gain_pct"], r["complete_circuits_gate_gain_pct"], color=COLORS[r["optimizer"]])
        axes[1].annotate(info[r["policy_id"]]["code"], (r["mean_gate_gain_pct"], r["complete_circuits_gate_gain_pct"]),
                         xytext=(3, 3), textcoords="offset points", fontsize=8)
    limits = axes[1].get_xlim()
    axes[1].plot(limits, limits, color="#929ba8", ls="--", lw=1)
    axes[1].set(xlabel="Main cohort gain (%)", ylabel="Complete two-seed cohort gain (%)",
                title="Sensitivity to dropping partial circuits")
    fig.tight_layout()
    save(fig, "seed_sensitivity", "Seed summaries have slightly different circuit coverage after the three individual exclusions. The sensitivity plot uses the shared set of circuits retaining both seeds and is a secondary diagnostic.")

    fig, ax = plt.subplots(figsize=(10, 9))
    head = tables["head_to_head_win_pct"]
    vals = head.iloc[:, 1:].to_numpy(dtype=float)
    im = ax.imshow(vals, cmap="YlGnBu", vmin=0, vmax=100)
    codes = [info[p]["code"] for p in order]
    ax.set(xticks=range(len(order)), xticklabels=codes, yticks=range(len(order)), yticklabels=codes,
           xlabel="Column opponent", ylabel="Row method", title="Head-to-head circuit win rate (%)")
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, "—" if i == j else f"{vals[i,j]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if vals[i,j] > 55 else "#1b2430")
    fig.colorbar(im, ax=ax, shrink=.7)
    fig.tight_layout()
    save(fig, "head_to_head", "Row method wins when its mean gate count is lower than the column method on a circuit. Ties are not wins; complementary cells need not sum to 100%. This diagnostic does not replace the normalized-gain ranking.")

    size = tables["size_comparison"]
    bins = [b for b in ["<100", "100-499", "500-1999", ">=2000"] if b in set(size.starting_gate_bin)]
    fig, ax = plt.subplots(figsize=(11, 6))
    for r in rows[:5]:
        subset = size[size.method == r["method"]].set_index("starting_gate_bin")
        ax.plot(range(len(bins)), [subset.loc[b].mean_total_gain_pct if b in subset.index else np.nan for b in bins],
                marker="o", label=info[r["policy_id"]]["code"] + " " + r["method"].replace("_", " "), color=COLORS[r["optimizer"]],
                linestyle=["-", "--", "-.", ":", "-"][rows.index(r) % 5])
    counts = size[size.method == BASE_LABEL].set_index("starting_gate_bin")
    ax.set(xticks=range(len(bins)), xticklabels=[f"{b}\n(n={int(counts.loc[b].circuits)})" for b in bins],
           xlabel="Starting gates", ylabel="Mean paired total-gate gain (%)",
           title="Circuit-size response of the five highest-ranked proposals")
    ax.axhline(0, color="#929ba8", lw=.8)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=.15)
    fig.tight_layout()
    save(fig, "size_response", "Fixed descriptive gate-count bins; all proposals are available in the size comparison CSV. The primary ranking continues to weight circuits equally across bins.")
    return charts


def table_html(frame, matrix=False, codes=None):
    columns = list(frame.columns)
    header = "".join(f'<th tabindex="0" data-col="{i}">{html.escape(str(codes.get(c, c) if codes else c)).replace("_", " ")}</th>' for i, c in enumerate(columns))
    body = []
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for col, value in zip(columns, row):
            numeric = isinstance(value, (int, float, np.number)) and not isinstance(value, bool)
            missing = value is None or (numeric and not math.isfinite(float(value)))
            display = "—" if missing else f"{value:,.3f}" if numeric and not float(value).is_integer() else f"{int(value):,}" if numeric else str(value)
            sort = "" if missing else str(value)
            style = ""
            if matrix and col not in {"starting_gates", "circuit", "family_group", "n_qubits", "retained_seeds"} and numeric:
                alpha = min(abs(float(value)) / 12, .65)
                rgb = "37,134,113" if value >= 0 else "190,71,83"
                style = f' style="background:rgba({rgb},{alpha:.3f})"'
            cells.append(f'<td data-sort="{html.escape(sort, quote=True)}"{style}>{html.escape(display)}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return '<div class="scroll"><table><thead><tr>' + header + '</tr></thead><tbody>' + "".join(body) + '</tbody></table></div>'


def make_html(out, analysis, order, tables, charts):
    count, info = analysis["counts"], analysis["methods"]
    best = analysis["leaderboard"][0]
    ties = [r["method"] for r in analysis["leaderboard"] if r["mean_gate_gain_pct"] == best["mean_gate_gain_pct"]]
    title = "Phase 7 · 60 second heuristic comparison"
    primary = (f'The highest mean gate gain is <strong>{html.escape(" / ".join(ties))}</strong>: '
               f'<strong>{best["mean_gate_gain_pct"]:+.3f}%</strong> versus base QALM '
               f'(95% family bootstrap interval {best["ci_low_pct"]:+.3f}% to {best["ci_high_pct"]:+.3f}%).')
    if best["ci_low_pct"] <= 0:
        primary += " The interval includes zero, so the observed lead does not establish a clear improvement over the baseline."
    else:
        primary += " The interval is pointwise and does not adjust for choosing the highest of fifteen proposals."
    runner_up = analysis["leaderboard"][1]["method"] if len(analysis["leaderboard"]) > 1 else None
    gap = tables["leader_comparison"][tables["leader_comparison"].opponent == runner_up]
    if not gap.empty:
        row = gap.iloc[0]
        primary += (f' The lead over the runner-up is {row.mean_gate_gain_gap_pp:.3f} percentage points '
                    f'(paired family interval {row.ci_low_pp:+.3f} to {row.ci_high_pp:+.3f}).')
        if row.ci_low_pp <= 0 <= row.ci_high_pp:
            primary += " These observations do not clearly separate the two leaders."
    short = ["rank", "method", "optimizer", "mean_gate_gain_pct", "ci_low_pct", "ci_high_pct", "median_gate_gain_pct", "wins", "ties", "losses", "mean_cx_gain_pct", "mean_depth_gain_pct", "pareto_frontier"]
    chunks = [f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>',
              '<style>' + CSS + '</style><main>', f'<p class="eyebrow">QALM EXPERIMENTS / PHASE 7</p><h1>{title}</h1>',
              '<p class="lead">' + primary + '</p>',
              '<div class="metrics">' + ''.join(f'<div><strong>{v}</strong><span>{k}</span></div>' for k, v in [
                  ("retained circuits", count["retained_circuits"]), ("cases per method", count["retained_cases_per_method"]),
                  ("proposals + baseline", f'{len(order)-1} + 1'), ("optimization budget", "60 s")]) + '</div>',
              '<nav><a href="#ranking">Ranking</a><a href="#matrices">Circuit tables</a><a href="#charts">Charts</a><a href="#details">Detailed tables</a><a href="#protocol">Protocol and evidence</a></nav>',
              '<section id="ranking"><h2>Performance ranking</h2><p>Positive gains mean fewer gates than base QALM on the same circuit and seed. '
              'Seeds are averaged within each circuit before circuits receive equal weight. All retained runs are verified; no failure penalties are applied.</p>',
              table_html(tables["leaderboard"][short]),
              '<p><a download href="tables/leaderboard.csv">Download full leaderboard CSV</a> · <a download href="phase7_bundle.zip">Download all tables, charts and configurations</a></p></section>',
              '<section id="matrices"><h2>Circuit comparison tables</h2><p>Starting gate count is the first column. Base QALM is the reference column; proposal columns follow the ranking above. '
              'Rows initially sort by the best proposal gain on each circuit. Click any header to sort; filter to inspect a circuit or family.</p>',
              '<label>Table <select id="matrix-select">']
    matrix_names = {"average_gate_reduction_pct": "Average gate reduction from input (%)",
                    "best_gate_count": "Best verified gate count",
                    "average_gate_reduction_gates": "Average gates removed from input",
                    "average_gate_count": "Average verified gate count",
                    "paired_gate_gain_vs_qalm_pct": "Paired total-gate gain versus QALM (%)",
                    "paired_cx_gain_vs_qalm_pct": "Paired CX gain versus QALM (%)",
                    "paired_depth_gain_vs_qalm_pct": "Paired depth gain versus QALM (%)",
                    "retained_seed_count": "Retained verified seed count",
                    "best_gate_count_seed": "Seed producing the best gate count"}
    for name, label in matrix_names.items():
        chunks.append(f'<option value="{name}">{label}</option>')
    chunks.append('</select></label><label>Filter <input id="circuit-filter" placeholder="Circuit or family" type="search"></label>')
    code_map = {info[p]["method"]: info[p]["code"] + " · " + info[p]["method"] for p in order}
    for i, (name, label) in enumerate(matrix_names.items()):
        colored = name.endswith("_pct")
        chunks.append(f'<div class="matrix" id="{name}"' + (' hidden' if i else '') + f'><h3>{label}</h3><p><a download href="tables/{name}.csv">Download this table as CSV</a></p>' + table_html(tables[name], matrix=colored, codes=code_map) + '</div>')
    chunks.append('<p>Means use every retained seed. Three circuits have one retained seed, and all other circuits have two. '
                  'Best gate count is the minimum across the retained attempts, so it is an optimistic descriptive statistic with up to 120 seconds of combined search effort. '
                  'It is not used to rank 60 second performance. Percentage tables are in percentage points, not decimal fractions.</p></section>')
    chunks.append('<section><h2>Method key</h2>' + table_html(tables["method_key"][["code", "method", "optimizer", "source_label", "attribution_basis"]]) + '</section>')
    chunks.append('<section><h2>Observed combinations and tradeoffs</h2><ul>')
    for row in analysis["leaderboard"][:3]:
        method = info[row["policy_id"]]
        config = method["effective_config"]
        changes = ", ".join(f"{k}={v}" for k, v in method["params_differing_from_base"].items()) or "shared controls at baseline"
        control = f'{config["optimizer"]}; {changes}'
        chunks.append(f'<li><strong>{html.escape(row["method"])}</strong>: {row["mean_gate_gain_pct"]:+.3f}% total-gate gain, '
                      f'{row["mean_cx_gain_pct"]:+.3f}% CX gain, {row["mean_depth_gain_pct"]:+.3f}% depth gain; '
                      f'{row["wins"]} wins, {row["ties"]} ties and {row["losses"]} losses. '
                      f'Effective controls: {html.escape(control)}. '
                      f'<details><summary>Proposal rationale and optimizer controls</summary><p>{html.escape(" ".join(method["rationales"]))}</p>'
                      f'<pre>{html.escape(json.dumps(config["optimizer_params"], indent=2))}</pre></details></li>')
    weak = analysis["leaderboard"][-1]
    chunks.append(f'<li>The lowest mean total-gate score is {html.escape(weak["method"])} '
                  f'({weak["mean_gate_gain_pct"]:+.3f}% versus QALM). The method comparisons reflect complete parameter combinations; '
                  'they do not isolate the effect of one parameter.</li></ul>')
    front = [info[p]["method"] for p in analysis["pareto_policy_ids"]]
    chunks.append('<p>The observed Pareto frontier across mean total-gate, CX and depth gains contains '
                  + html.escape(" and ".join(front)) + '. A method is dominated if another is at least as good on all three means and better on at least one.</p></section>')
    chunks.append('<section id="charts"><h2>Performance charts</h2><div class="gallery">')
    for chart in charts:
        name = chart["name"]
        chunks.append(f'<figure><a href="charts/{name}.svg"><img loading="lazy" src="charts/{name}.svg" alt="{html.escape(chart["caption"])}"></a><figcaption>{html.escape(chart["caption"])} '
                      f'<a download href="charts/{name}.png">PNG</a> · <a download href="charts/{name}.svg">SVG</a></figcaption></figure>')
    chunks.append('</div></section><section id="details"><h2>Additional comparisons</h2>')
    notes = {
        "family_comparison": "Family-specific means reveal specialization. The family-balanced column in the leaderboard weights seven families equally; the primary objective weights circuits equally.",
        "size_comparison": "Fixed starting-gate bins expose scale-dependent behavior; methods remain in main leaderboard order.",
        "seed_consistency": "Only two seeds were scheduled. Seed means have slightly different circuit coverage; the leaderboard also reports the complete two-seed sensitivity cohort.",
        "phase_statistics": "Recorded phase telemetry is descriptive. Phase records may include work finishing after the 60 second deadline and may omit interrupted phases; only committed within-budget outputs determine scores.",
        "head_to_head_win_pct": "Row method beats column method when its seed-mean gate count is lower. Ties do not count as wins. These frequencies are diagnostic and do not measure improvement size.",
        "leader_comparison": "Paired differences between the leading proposal and each opponent, expressed as percentage points of gain relative to the same QALM baseline. Intervals resample whole families; they are exploratory and pointwise.",
    }
    for name, note in notes.items():
        chunks.append(f'<details><summary>{name.replace("_", " ").title()}</summary><p>{note}</p><a download href="tables/{name}.csv">CSV</a>' + table_html(tables[name]) + '</details>')
    chunks.append('<details><summary>All CSV exports</summary><ul>')
    for name in tables:
        chunks.append(f'<li><a download href="tables/{name}.csv">{name.replace("_", " ")}</a></li>')
    chunks.append('</ul></details></section><section id="protocol"><h2>Protocol and evidence</h2>')
    chunks.append(f'<p>The frozen training batch scheduled {count["jobs"]:,} jobs: {count["circuits"]} circuits × two paired seeds × {len(order)} methods. '
                  f'The revised comparison retains {count["retained_runs"]:,} runs on {count["retained_circuits"]} circuits and excludes {count["excluded_case_blocks"]} circuit/seed blocks from every method. '
                  f'The complete two-seed sensitivity cohort has {count["complete_two_seed_circuits"]} circuits. Validation and test outcomes are not used.</p>')
    runtime = analysis["runtime"]
    if runtime["observed_campaign_wall_hours"] is not None:
        chunks.append(f'<p>The recorded campaign spanned {runtime["observed_campaign_wall_hours"]:.2f} hours at four paired-block workers. '
                      f'Optimizer processes consumed {runtime["optimizer_process_wall_hours_all_scheduled_runs"]:.2f} summed wall hours; '
                      f'verification processes consumed {runtime["verification_process_wall_hours_all_scheduled_runs"]:.2f} summed wall hours. '
                      'These totals include the excluded cases and differ from the 60 second scoring clock.</p>')
    excluded_blocks = [{"circuit": b["circuit"], "seed": b["seed"], "failed_methods": len(b["failures"]),
                        "reason": "All methods timed out in verification" if b["all_methods_failed"] else " / ".join(info[f["policy_id"]]["method"] + ": " + f["status"] for f in b["failures"])} for b in analysis["excluded_cases"]]
    chunks.append(table_html(pd.DataFrame(excluded_blocks)))
    chunks.append('<p>This exclusion rule was requested after execution. The original failure-penalized evaluator outputs remain preserved; this report uses the revised shared verified cohort. '
                  'A failed method causes the same circuit/seed block to be omitted for every method, including QALM. '
                  'No numerical equivalence failure is treated as an improvement. Strict passes and rounding passes remain separate in the full leaderboard.</p>')
    chunks.append('<p>Confidence intervals use 2,000 bootstrap resamples of whole family clusters with seed 4104. With seven families and two optimizer seeds, uncertainty is limited; '
                  'the intervals are pointwise and do not correct for selecting among 15 proposals. Family composition and the retrospective exclusions limit generalization. '
                  'Configurations differ in multiple controls, so parameter-specific causal conclusions require ablations.</p>')
    chunks.append('<p>The attribution labels Neon, Sol and Opus are inferred from proposal ID prefixes. The collected submissions do not identify exact source model versions. '
                  'Full proposal rationales, exact effective configurations, canonical hashes and evidence links are retained in the analysis JSON and configuration exports.</p>')
    chunks.append('<p><a href="analysis.json">Machine-readable analysis</a> · <a href="selection.json">Best and shortlist evidence</a> · '
                  '<a href="provenance.json">Source hashes and runtime versions</a> · <a href="../evaluation/REPORT.md">Original evaluator report</a></p></section></main><script>' + JS + '</script></html>')
    (out / "report.html").write_text("".join(chunks), encoding="utf-8")


CSS = """
:root{color-scheme:light;--ink:#1b293b;--muted:#586679;--line:#d9e1e9;--accent:#275a89}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:#f3f6fa;font:15px/1.6 system-ui,sans-serif}
main{max-width:1500px;padding:45px 36px;margin:auto}h1{font-size:36px;line-height:1.2;letter-spacing:-.7px}h2{font-size:25px}h3{font-size:18px}.eyebrow{letter-spacing:2px;font-size:12px;color:var(--accent);font-weight:700}.lead{font-size:19px;max-width:1150px}a{color:var(--accent)}nav{display:flex;gap:22px;flex-wrap:wrap;margin:28px 0}section{background:white;border:1px solid var(--line);border-radius:12px;padding:25px;margin:24px 0}.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}.metrics div{background:#e6eef6;padding:16px 20px;border-radius:8px}.metrics strong{font-size:30px;display:block}.metrics span{color:var(--muted)}.scroll{overflow:auto;max-height:670px;border:1px solid var(--line);margin:16px 0}table{border-collapse:separate;border-spacing:0;font-size:12px;line-height:1.4;min-width:100%}th,td{padding:9px 12px;text-align:right;border-bottom:1px solid #e7ecf1;white-space:nowrap}th{background:#eaf0f6;position:sticky;top:0;z-index:2;cursor:pointer;white-space:normal;min-width:95px;max-width:220px}td:first-child,th:first-child{position:sticky;left:0;z-index:1;background:#f7f9fc}th:first-child{z-index:3}td:nth-child(2){text-align:left}tr:hover td{outline:1px solid #afbdca}label{display:inline-block;margin:0 22px 8px 0}input,select{font:inherit;padding:8px;border:1px solid #afbdca;border-radius:5px;max-width:100%}.gallery{display:grid;grid-template-columns:1fr;gap:24px}figure{margin:0;border-top:1px solid var(--line);padding-top:20px}figure img{width:100%;max-height:900px;object-fit:contain}figcaption{font-size:13px;color:var(--muted);max-width:1100px}details{border-top:1px solid var(--line);padding:14px 0}summary{font-weight:650;cursor:pointer}[hidden]{display:none!important}@media(max-width:750px){main{padding:24px 12px}h1{font-size:28px}section{padding:16px}.metrics{grid-template-columns:repeat(2,1fr)}}@media print{nav,input,select{display:none}.scroll{max-height:none}section{break-inside:avoid}main{padding:0}.matrix[hidden]{display:none}}
"""

JS = """
document.querySelectorAll('th').forEach(th=>{const sort=()=>{const table=th.closest('table'), body=table.tBodies[0], i=+th.dataset.col; const asc=th.dataset.asc!=='true'; th.dataset.asc=String(asc); const rows=[...body.rows]; rows.sort((a,b)=>{const x=a.cells[i].dataset.sort,y=b.cells[i].dataset.sort; const nx=Number(x),ny=Number(y); const c=x!==''&&y!==''&&Number.isFinite(nx)&&Number.isFinite(ny)?nx-ny:x.localeCompare(y); return asc?c:-c}); rows.forEach(r=>body.appendChild(r));};th.addEventListener('click',sort);th.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();sort()}})});
const select=document.querySelector('#matrix-select'), filter=document.querySelector('#circuit-filter');
function show(){document.querySelectorAll('.matrix').forEach(m=>{m.hidden=m.id!==select.value; m.querySelectorAll('tbody tr').forEach(r=>{r.hidden=!r.textContent.toLowerCase().includes(filter.value.toLowerCase())})})}; select.addEventListener('change',show);filter.addEventListener('input',show);
"""


def export_selection(out, campaign, analysis, top_k):
    rows = analysis["leaderboard"]
    best_score = rows[0]["mean_gate_gain_pct"]
    best = [r for r in rows if r["mean_gate_gain_pct"] == best_score]
    cutoff = rows[min(top_k, len(rows)) - 1]["mean_gate_gain_pct"]
    shortlist = [r for r in rows if r["mean_gate_gain_pct"] >= cutoff]
    config_dir = out / "configs"
    config_dir.mkdir(exist_ok=True)
    selected = {r["policy_id"] for r in shortlist} | set(analysis["pareto_policy_ids"])
    exports = {}
    for policy in selected:
        info = analysis["methods"][policy]
        source = campaign / "configs" / f"{policy}.json"
        if read_json(source) != info["effective_config"]:
            raise ValueError("configuration file and job identity differ")
        destination = config_dir / f'{info["code"]}_{policy}.json'
        shutil.copyfile(source, destination)
        exports[policy] = {"file": destination.relative_to(out).as_posix(), "file_sha256": sha(destination),
                           "canonical_config_sha256": info["config_sha256"],
                           "original_config": os.path.relpath(source, out).replace("\\", "/"),
                           "method": info["method"]}
    selection = {"version": VERSION, "scope": "revised shared verified training cohort only",
                 "best_observed_proposal_ids": [r["policy_id"] for r in best],
                 "best_mean_gate_gain_pct": best_score,
                 "baseline_has_highest_mean_gate_score": best_score < 0,
                 "best_proposals_tie_baseline": best_score == 0,
                 "top_k_including_cutoff_ties": [r["policy_id"] for r in shortlist],
                 "pointwise_interval_excludes_zero_for_best": all(r["ci_low_pct"] > 0 for r in best),
                 "held_out_generalization_established": False,
                 "pareto_policy_ids_including_baseline": analysis["pareto_policy_ids"], "config_exports": exports,
                 "evidence": "analysis.json; tables/per_run.csv; ../evaluation/evaluation.json",
                 "original_complete_batch_promotion_claim": False}
    write_json(out / "selection.json", selection)
    return selection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--out", type=Path, help="new directory; default: CAMPAIGN/phase7")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--refresh", action="store_true", help="replace only an intact report from the same source snapshot")
    args = parser.parse_args(argv)
    campaign = args.campaign.resolve()
    out = args.out.resolve() if args.out else campaign / "phase7"
    if (out.exists() and not args.refresh) or out == campaign or out in campaign.parents:
        parser.error("output must be a new directory; existing campaign files are never overwritten")
    if args.top_k < 1:
        parser.error("top-k must be positive")
    print("Auditing frozen inputs and original paired results...", flush=True)
    frozen, evaluation, plan, audit, mapping = audit_campaign(campaign)
    if out.exists():
        previous = read_json(out / "provenance.json")
        if previous["campaign"] != str(campaign):
            parser.error("refresh requires the same source campaign")
        for name, expected in previous["source_sha256"].items():
            if sha(campaign / name) != expected:
                parser.error("source snapshot changed; use a new report directory")
        for name, expected in previous["outputs_sha256"].items():
            path = (out / name).resolve()
            if not path.is_relative_to(out) or sha(path) != expected:
                parser.error("generated output was edited; use a new report directory")
        known = set(previous["outputs_sha256"]) | {"provenance.json", "phase7_bundle.zip"}
        if {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - known:
            parser.error("unrecognized files in report directory; use a new directory")
    print("Building the shared verified cohort and family bootstrap summaries...", flush=True)
    analysis, order, names, lookup, circuits, run_rows = make_analysis(frozen, evaluation, plan, audit, mapping)
    tables = make_tables(analysis, order, names, lookup, circuits, run_rows)
    phase_table(evaluation, analysis, tables)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out / "tables" / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
    print("Rendering nine chart sets and the offline sortable report...", flush=True)
    charts = make_charts(out, analysis, order, names, lookup, tables)
    analysis["charts"] = charts
    for policy in analysis["methods"]:
        config = analysis["methods"][policy]["effective_config"]
        base_config = analysis["methods"][analysis["baseline_policy_id"]]["effective_config"]
        analysis["methods"][policy]["params_differing_from_base"] = {
            k: v for k, v in config["params"].items() if v != base_config["params"].get(k)}
    dispatches = [r["case_dispatch"] for r in evaluation["runs"].values() if r.get("case_dispatch")]
    analysis["runtime"] = {
        "observed_campaign_wall_hours": (max(r["finished_unix_ns"] for r in dispatches) - min(r["started_unix_ns"] for r in dispatches)) / 3.6e12 if dispatches else None,
        "optimizer_process_wall_hours_all_scheduled_runs": sum(r.get("process", {}).get("wall_s", 0) for r in evaluation["runs"].values()) / 3600,
        "verification_process_wall_hours_all_scheduled_runs": sum(r.get("verification_process", {}).get("wall_s", 0) for r in evaluation["runs"].values()) / 3600,
    }
    write_json(out / "analysis.json", analysis)
    selection = export_selection(out, campaign, analysis, args.top_k)
    make_html(out, analysis, order, tables, charts)
    import matplotlib
    sources = ["batch_plan.json", "batch_results.json", "collection_audit.json", "proposal_jobs.json",
               "manifest.json", "batch.json", "evaluation/evaluation_plan.json", "evaluation/evaluation.json"]
    provenance = {"version": VERSION, "report_script_sha256": sha(Path(__file__)),
                  "campaign": str(campaign), "source_sha256": {name: sha(campaign / name) for name in sources},
                  "integrity_checks": ["all frozen batch assets", "batch completion hashes", "evaluation plan hash",
                                       "complete scheduled job coverage", "original pair reconstruction", "exported configuration identities"],
                  "verification": "recorded numerical verdicts reused; no new optimizer or verifier executions",
                  "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__,
                  "outputs_sha256": {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*"))
                                     if p.is_file() and p.name not in {"provenance.json", "phase7_bundle.zip"}}}
    write_json(out / "provenance.json", provenance)
    with zipfile.ZipFile(out / "phase7_bundle.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix != ".zip":
                archive.write(path, path.relative_to(out))
    print(json.dumps({"out": str(out), "counts": analysis["counts"],
                      "best": [analysis["methods"][p]["method"] for p in selection["best_observed_proposal_ids"]],
                      "best_gate_gain_pct": selection["best_mean_gate_gain_pct"],
                      "tables": len(tables), "charts": len(charts)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
