"""Export the completed 300-second showdown in the reference leaderboard format."""

from __future__ import annotations

from archive_io import audit_archive, read_bytes

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from export_showdown_presentation_chart import (
    DEFAULT_CAMPAIGN, GREEN, MUTED, NAVY, RED, Image, plt,
)


HEADERS = (
    "Rank", "Heuristic", "Optimizer",
    "Mean Gate Reduction\n(from input)",
    "Mean Gate Gain\n(Primary ranker)",
    "Mean CX Gain", "Mean Depth Gain", "Wins", "Losses", "Ties",
)
FIELDS = (
    "rank", "heuristic", "optimizer", "mean_gate_reduction_from_input_pct", "mean_gate_gain_pct",
    "mean_cx_gain_pct", "mean_depth_gain_pct", "wins", "losses", "ties",
)
WIDTHS = (0.035, 0.27, 0.072, 0.125, 0.135, 0.092, 0.106, 0.055, 0.055, 0.055)
TIE_TOLERANCE = 1e-12


def table_results(campaign: Path) -> tuple[list[dict], dict]:
    """Recompute every method on the same verified circuit/seed cohort."""
    if (campaign / "ARCHIVE.json").is_file():
        audit_archive(campaign)
    sources = {
        "comparison": campaign / "comparison.json",
        "evaluation": campaign / "evaluation/evaluation.json",
        "plan": campaign / "evaluation/evaluation_plan.json",
        "selection": campaign / "selection.json",
        "manifest": campaign / "manifest.json",
    }
    data = {name: read_bytes(path) for name, path in sources.items()}
    hashes = {name: hashlib.sha256(value).hexdigest() for name, value in data.items()}
    comparison, evaluation, plan, selection, manifest = (
        json.loads(data[name]) for name in sources
    )
    if hashes["evaluation"] != comparison["raw_evaluation_sha256"] or hashes["plan"] != evaluation["plan_sha256"]:
        raise ValueError("The comparison's frozen evaluation or plan has changed.")
    if (not comparison["complete"] or not evaluation["complete"]
            or evaluation["pending_job_ids"] or comparison["budget_s"] != 300):
        raise ValueError("Expected a complete 300-second campaign.")
    baseline_policy, *policies = plan["policies"]
    if not policies or set(comparison["scores"]) != set(policies):
        raise ValueError("The leaderboard must include every scheduled heuristic.")
    methods = selection.get("methods", selection.get("reused_methods", []) + selection.get("new_methods", []))
    names = {row["policy_id"]: row["proposal"] for row in methods}
    configs, config_hashes = {}, {}
    for policy in plan["policies"]:
        config_bytes = (campaign / "configs" / f"{policy}.json").read_bytes()
        configs[policy] = config = json.loads(config_bytes)
        config_hashes[policy] = hashlib.sha256(config_bytes).hexdigest()
        if config["policy_id"] != policy or config["budget_s"] != 300:
            raise ValueError("A method configuration differs from the comparison.")
    seeds = configs[baseline_policy]["seeds"]
    jobs = plan.get("reused_jobs", []) + plan["jobs"]
    run_index = {}
    for job in jobs:
        identity = job["identity"]
        policy = identity["config"]["policy_id"]
        key = (policy, identity["input"]["sha256"], identity["seed"])
        if key in run_index or identity["budget_s"] != 300 or identity["config"] != configs[policy]:
            raise ValueError("Duplicate run or mismatched frozen configuration.")
        run_index[key] = evaluation["runs"][job["job_id"]]
    inputs = {row["sha256"]: row["total"] for row in manifest["circuits"]}
    grouped = {policy: defaultdict(list) for policy in policies}
    case_sets = {policy: set() for policy in policies}
    baseline_cases = {}
    for pair in comparison["paired_results"]:
        policy = pair["policy_id"]
        key = (pair["input_sha256"], pair["seed"])
        if key in case_sets[policy] or pair["budget_s"] != 300 or pair["seed"] not in seeds:
            raise ValueError("Duplicate or mismatched paired run.")
        if not pair["candidate_eligible"] or not pair["default_eligible"] or pair["penalized"]:
            raise ValueError("Every displayed pair must be verified and unpenalized.")
        for method, metric_key in ((policy, "candidate_metrics"), (baseline_policy, "default_metrics")):
            run = run_index[(method, *key)]
            if (not run["scoring_eligible"] or run["verification"]["verdict"] not in {"pass", "pass_rounding"}
                    or run["output_metrics"] != pair[metric_key]
                    or run["input_metrics"]["total"] != inputs[key[0]]):
                raise ValueError("Paired metrics differ from their verified run or input.")
        for metric in ("total", "cx", "depth"):
            baseline = pair["default_metrics"][metric]
            gain = (baseline - pair["candidate_metrics"][metric]) / max(baseline, 1)
            if not math.isclose(gain, pair["gains"][metric], abs_tol=1e-12):
                raise ValueError(f"Incorrect saved {metric} gain.")
        if inputs[key[0]] <= 0:
            raise ValueError("Gate reduction requires a positive input gate count.")
        case_sets[policy].add(key)
        grouped[policy][key[0]].append(pair)
        baseline_cases[key] = pair["default_metrics"]["total"]
    common_cases = case_sets[policies[0]]
    if (not common_cases or any(cases != common_cases for cases in case_sets.values())
            or len(common_cases) != comparison["retained_cases"]
            or len({key[0] for key in common_cases}) != comparison["retained_circuits"]):
        raise ValueError("Methods do not share the recorded retained cohort.")

    rows = []
    for policy, circuits in grouped.items():
        gains = [mean(pair["gains"]["total"] for pair in repeats) for repeats in circuits.values()]
        counts = {
            "wins": sum(value > TIE_TOLERANCE for value in gains),
            "losses": sum(value < -TIE_TOLERANCE for value in gains),
            "ties": sum(abs(value) <= TIE_TOLERANCE for value in gains),
        }
        score = comparison["scores"][policy]["metrics"]
        for field, rate in (("wins", "win_rate"), ("losses", "loss_rate"), ("ties", "tie_rate")):
            if not math.isclose(counts[field] / len(gains), score["total"][rate], abs_tol=1e-12):
                raise ValueError(f"Recomputed {field} differ from the saved score.")
        values = {}
        for metric in ("total", "cx", "depth"):
            value = mean(mean(pair["gains"][metric] for pair in repeats) for repeats in circuits.values())
            if not math.isfinite(value) or not math.isclose(value, score[metric]["mean_gain"], abs_tol=1e-12):
                raise ValueError(f"Recomputed {metric} mean differs from the saved score.")
            values[metric] = 100 * value
        reduction = 100 * mean(
            mean((inputs[sha] - pair["candidate_metrics"]["total"]) / inputs[sha] for pair in repeats)
            for sha, repeats in circuits.items()
        )
        rows.append({
            "rank": None, "heuristic": names[policy], "optimizer": configs[policy]["optimizer"],
            "mean_gate_reduction_from_input_pct": reduction,
            "mean_gate_gain_pct": values["total"], "mean_cx_gain_pct": values["cx"],
            "mean_depth_gain_pct": values["depth"], **counts,
        })
    baseline_reductions = defaultdict(list)
    for (sha, _), gates in baseline_cases.items():
        baseline_reductions[sha].append((inputs[sha] - gates) / inputs[sha])
    baseline = {
        "rank": None, "heuristic": "QALM Baseline", "optimizer": "qalm",
        "mean_gate_reduction_from_input_pct": 100 * mean(mean(values) for values in baseline_reductions.values()),
        "mean_gate_gain_pct": 0.0, "mean_cx_gain_pct": 0.0,
        "mean_depth_gain_pct": 0.0, "wins": None, "losses": None, "ties": None,
    }
    rows = sorted([*rows, baseline], key=lambda row: -row["mean_gate_gain_pct"])
    for row in rows:
        row["rank"] = 1 + sum(other["mean_gate_gain_pct"] > row["mean_gate_gain_pct"] for other in rows)
    excluded = sorted({(row["circuit"], row["seed"]) for row in comparison["excluded_cases"]})
    provenance = {
        "chart": "All completed 300-second heuristics versus QALM, with gate reduction from input",
        "campaign": campaign.name, "source_sha256": hashes, "config_sha256": config_hashes,
        "budget_s": 300, "circuits": len(baseline_reductions), "paired_cases": len(common_cases),
        "seeds": seeds, "heuristics": len(policies),
        "retained_seed_counts_per_circuit": sorted({len(values) for values in baseline_reductions.values()}),
        "excluded_cases": [{"circuit": name, "seed": seed} for name, seed in excluded],
        "columns": list(HEADERS), "rows": rows, "tie_tolerance": TIE_TOLERANCE,
        "ranking": "Mean total-gate gain relative to QALM; exact ties share rank.",
        "aggregation": "Average retained seeds within each circuit, then weight all circuits equally for every method.",
        "gate_reduction_formula": "100 * (input total gates - output total gates) / input total gates",
        "gain_formula": "100 * (QALM metric - heuristic metric) / max(QALM metric, 1)",
        "outcomes": "Circuit wins/losses/ties use seed-averaged paired total-gate gains versus QALM.",
        "baseline_outcomes": "Not applicable: QALM is the reference, not a self-comparison.",
        "selection": "Every heuristic evaluated in this 300-second campaign; proposals selected from the prior 60-second leaderboard.",
        "batch_note": "QALM and Sol results reused from the original campaign; other methods ran in the extension." if plan.get("reused_jobs") else "All methods ran in the original campaign.",
    }
    return rows, provenance


def export(campaign: Path, output: Path) -> None:
    rows, provenance = table_results(campaign)
    output.mkdir(parents=True, exist_ok=True)
    multiple = provenance["heuristics"] > 1
    stem = output / ("all_heuristics_vs_qalm_300s_leaderboard" if multiple else "top_heuristic_vs_qalm_300s_leaderboard")
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "path", "pdf.fonttype": 42})
    height = 4.7 + 0.6 * len(rows)
    fig = plt.figure(figsize=(20, height), dpi=240, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    title = "All 300-Second Heuristics vs QALM Baseline" if multiple else "Top Heuristic vs QALM Baseline"
    fig.text(0.025, 1 - 0.48 / height, title, fontsize=27, weight="bold", color=NAVY)
    seeds = ", ".join(map(str, provenance["seeds"]))
    fig.text(
        0.025, 1 - 0.98 / height,
        f"300-second runs  |  {provenance['circuits']} circuits  |  paired seeds {seeds}  |  {provenance['paired_cases']} shared verified cases",
        fontsize=13, color=MUTED,
    )
    display = []
    for row in rows:
        display.append([
            str(row["rank"]), row["heuristic"], row["optimizer"],
            f"{row['mean_gate_reduction_from_input_pct']:.3f}%",
            *[f"{row[field]:+.3f}%" if row[field] != 0 else "0.000%" for field in FIELDS[4:7]],
            *[str(row[field]) if row[field] is not None else "\N{EM DASH}" for field in FIELDS[7:]],
        ])
    table = ax.table(
        cellText=display, colLabels=HEADERS, colWidths=WIDTHS,
        cellLoc="center", colLoc="center", bbox=(0.025, 2.7 / height, 0.95, (0.6 * (len(rows) + 1)) / height),
    )
    table.auto_set_font_size(False)
    for (row_index, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d8e2eb")
        cell.set_linewidth(0.6)
        cell.PAD = 0.035
        text = cell.get_text()
        if row_index == 0:
            cell.set_facecolor(NAVY)
            cell.set_edgecolor("#93a8b8")
            text.set(color="white", fontsize=11.3 if column in (3, 4) else 12, weight="bold")
            continue
        row = rows[row_index - 1]
        is_baseline = row["heuristic"] == "QALM Baseline"
        cell.set_facecolor("#e6f3f0" if row["rank"] == 1 else "#f6f8fb" if is_baseline or row_index % 2 == 0 else "#eef5f8")
        text.set(color=NAVY, fontsize=13)
        if column == 0:
            text.set_weight("bold")
        if column in (3, 4, 5, 6):
            value = row[FIELDS[column]]
            text.set_color(MUTED if value == 0 else GREEN if value > 0 else RED)
            if column == 4:
                text.set_weight("bold")
        if column >= 7 and is_baseline:
            text.set_color(MUTED)
    footnotes = [
        "Mean Gate Reduction: percentage fewer gates than the original input circuit, including QALM's own reduction.",
        "Gains and W/L/T compare each heuristic with QALM. Positive gain = reduction; negative gain = regression. Gate gain remains the ranker.",
        "Seeds averaged within each circuit; circuits weighted equally. Wins / losses / ties use total gates.",
    ]
    if provenance["excluded_cases"]:
        excluded = "; ".join(f"{row['circuit']}, seed {row['seed']}" for row in provenance["excluded_cases"])
        footnotes.append(f"Shared cohort: {excluded} excluded for every method; all other circuit/seed cases retained.")
    footnotes.append("All heuristics evaluated at 300 seconds are shown. " + provenance["batch_note"])
    for index, note in enumerate(footnotes):
        fig.text(0.025, (2.12 - 0.39 * index) / height, note, fontsize=10.8, color=MUTED)

    # Validate actual rendered text, including the longest proposal and header.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for cell in table.get_celld().values():
        box = cell.get_window_extent(renderer)
        extent = cell.get_text().get_window_extent(renderer)
        if not box.contains(extent.x0, extent.y0) or not box.contains(extent.x1, extent.y1):
            raise ValueError(f"Text exceeds its table cell: {cell.get_text().get_text()}")
    for text in fig.texts:
        extent = text.get_window_extent(renderer)
        if not fig.bbox.contains(extent.x0, extent.y0) or not fig.bbox.contains(extent.x1, extent.y1):
            raise ValueError(f"Text exceeds the figure: {text.get_text()}")
    description = provenance["aggregation"] + " " + provenance["outcomes"]
    fig.savefig(stem.with_suffix(".png"), dpi=240, facecolor="white", metadata={"Description": description})
    for extension in (".svg", ".pdf"):
        metadata = {"Title": title, "Description" if extension == ".svg" else "Subject": description}
        fig.savefig(stem.with_suffix(extension), facecolor="white", metadata=metadata)
    plt.close(fig)
    pixels = [4800, round(height * 240)]
    with Image.open(stem.with_suffix(".png")) as picture:
        if list(picture.size) != pixels:
            raise ValueError("Unexpected leaderboard image dimensions.")
        picture.resize((2400, round(pixels[1] / 2)), Image.Resampling.LANCZOS).save(stem.with_name(stem.name + "_preview.png"))
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    provenance.update({
        "png_pixels": pixels,
        "export_sha256": {extension: hashlib.sha256(stem.with_suffix(extension).read_bytes()).hexdigest()
                          for extension in (".png", ".svg", ".pdf", ".csv")},
    })
    stem.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {stem.with_suffix('.png')} ({pixels[0]} x {pixels[1]})")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    export(args.campaign, args.output_dir or args.campaign / "exports/presentation")
