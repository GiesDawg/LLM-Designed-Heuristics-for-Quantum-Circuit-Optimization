"""Export the completed 300-second comparison as one three-column slide chart."""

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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from PIL import Image

from export_phase7_presentation_charts import GREEN, MUTED, NAVY, RED


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGN = ROOT / "results/final_showdown_train_300s_v1"
METRICS = (
    ("total", "Mean Gate Reduction"),
    ("cx", "Mean CNOT Reduction"),
    ("depth", "Mean Depth Reduction"),
)


def load_results(campaign: Path) -> tuple[dict, list[dict], dict]:
    """Check provenance and recalculate the plotted means from paired outputs."""
    if (campaign / "ARCHIVE.json").is_file():
        audit_archive(campaign)
    source = campaign / "comparison.json"
    source_bytes = source.read_bytes()
    comparison = json.loads(source_bytes)
    evaluation_bytes = read_bytes(campaign / "evaluation/evaluation.json")
    if hashlib.sha256(evaluation_bytes).hexdigest() != comparison["raw_evaluation_sha256"]:
        raise ValueError("The evaluation differs from the comparison's recorded source.")
    evaluation = json.loads(evaluation_bytes)
    if not comparison["complete"] or not evaluation["complete"] or evaluation["pending_job_ids"]:
        raise ValueError("The 300-second campaign must be complete.")
    if comparison["budget_s"] != 300 or len(comparison["scores"]) != 1:
        raise ValueError("Expected the single-heuristic 300-second comparison.")
    policy, score = next(iter(comparison["scores"].items()))
    selection = json.loads((campaign / "selection.json").read_bytes())
    method = next(row for row in selection["methods"] if row["policy_id"] == policy)
    if method["proposal"] != "Sol_annealing_cool_local_basins":
        raise ValueError("The selected heuristic differs from the recorded top proposal.")
    pairs = comparison["paired_results"]
    if len(pairs) != comparison["retained_cases"]:
        raise ValueError("Retained pair count differs from its summary.")
    seen = set()
    circuits = defaultdict(list)
    for pair in pairs:
        key = (pair["input_sha256"], pair["seed"])
        if key in seen or pair["policy_id"] != policy or pair["budget_s"] != 300:
            raise ValueError("Duplicate or mismatched paired run.")
        if not pair["candidate_eligible"] or not pair["default_eligible"] or pair["penalized"]:
            raise ValueError("Every plotted pair must be verified and unpenalized.")
        seen.add(key)
        circuits[pair["input_sha256"]].append(pair)
        for metric, _ in METRICS:
            baseline = pair["default_metrics"][metric]
            gain = (baseline - pair["candidate_metrics"][metric]) / max(baseline, 1)
            if not math.isclose(gain, pair["gains"][metric], abs_tol=1e-12):
                raise ValueError(f"Incorrect saved {metric} gain.")
    if len(circuits) != comparison["retained_circuits"]:
        raise ValueError("Retained circuit count differs from its summary.")
    seed_counts = sorted({len(rows) for rows in circuits.values()})
    rows = []
    for metric, label in METRICS:
        value = mean(mean(pair["gains"][metric] for pair in repeats) for repeats in circuits.values())
        if not math.isfinite(value) or not math.isclose(value, score["metrics"][metric]["mean_gain"], abs_tol=1e-12):
            raise ValueError(f"Recalculated {metric} mean differs from the summary.")
        rows.append({"metric": metric, "label": label, "mean_reduction_pct": 100 * value})
    provenance = {
        "comparison_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "evaluation_sha256": hashlib.sha256(evaluation_bytes).hexdigest(),
        "heuristic": method["proposal"], "policy_id": policy,
        "budget_s": 300, "circuits": len(circuits), "paired_cases": len(pairs),
        "seeds": sorted({pair["seed"] for pair in pairs}),
        "retained_seed_counts_per_circuit": seed_counts,
        "excluded_cases": len(comparison["excluded_cases"]),
        "aggregation": "Mean paired normalized reductions across seeds within each circuit, then equally across circuits.",
        "reduction_formula": "100 * (QALM - heuristic) / max(QALM, 1)",
        "selection": "Top heuristic by mean gate reduction in the prior 60-second batch; evaluated against QALM at 300 seconds.",
        "metrics": rows,
    }
    return comparison, rows, provenance


def export(campaign: Path, output: Path) -> None:
    comparison, rows, provenance = load_results(campaign)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "top_heuristic_vs_qalm_300s_presentation"
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "path", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(16, 9), dpi=240, facecolor="white")
    ax = fig.add_axes((0.065, 0.255, 0.915, 0.525))
    title = "Top Heuristic vs QALM"
    fig.text(0.065, 0.937, title, fontsize=31, weight="bold", color=NAVY)
    seed_text = ", ".join(str(seed) for seed in provenance["seeds"])
    fig.text(
        0.065, 0.884,
        f"300-second runs  |  {comparison['retained_circuits']} circuits  |  paired seeds {seed_text}",
        fontsize=16, color=MUTED,
    )
    fig.text(0.065, 0.823, "Reduction vs QALM (%)", fontsize=14, color=NAVY)
    fig.legend(
        handles=[Patch(color=GREEN, label="Improvement"), Patch(color=RED, label="Regression")],
        loc="center right", bbox_to_anchor=(0.985, 0.833), frameon=False,
        ncol=2, fontsize=14, handlelength=1.2, columnspacing=1.5,
    )
    values = [row["mean_reduction_pct"] for row in rows]
    colors = [GREEN if value >= 0 else RED for value in values]
    ax.bar(range(3), values, color=colors, width=0.54, zorder=3)
    ax.set_xlim(-0.65, 2.65)
    # One symmetric scale preserves the reference chart's centered baseline.
    limit = max(4.5, math.ceil(max(abs(value) for value in values) + 1))
    ax.set_ylim(-limit, limit)
    ax.set_yticks(range(-math.floor(limit), math.floor(limit) + 1))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "0%" if value == 0 else f"{value:+g}%"))
    ax.tick_params(axis="y", labelsize=13.5, colors=MUTED, length=0, pad=9)
    ax.set_xticks([])
    ax.grid(axis="y", color="#dce4eb", linewidth=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(0, color=NAVY, linewidth=2.1, zorder=4)
    ax.annotate(
        "QALM baseline \N{MIDDLE DOT} 0%", xy=(1, 0), xycoords=("axes fraction", "data"),
        xytext=(-2, 9), textcoords="offset points", ha="right", va="bottom",
        fontsize=14, color=NAVY, weight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
    )
    value_artists, label_artists = [], []
    for index, (row, value, color) in enumerate(zip(rows, values, colors)):
        value_artists.append(ax.annotate(
            f"{value:+.3f}%", (index, value), textcoords="offset points",
            xytext=(0, 9 if value >= 0 else -9), ha="center",
            va="bottom" if value >= 0 else "top", fontsize=24,
            color=color, weight="bold", annotation_clip=False,
        ))
        label_artists.append(ax.text(
            index, -0.065, row["label"], transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=19, weight="bold", color=NAVY,
        ))
    fig.text(
        0.065, 0.137, "Sol \N{MIDDLE DOT} Annealing \N{MIDDLE DOT} Cool local basins",
        fontsize=19, weight="bold", color=NAVY,
    )
    fig.text(
        0.065, 0.094, "Top heuristic selected by mean gate reduction in the 60-second comparison.",
        fontsize=12.5, color=MUTED,
    )
    fig.text(
        0.065, 0.047, "Equal weight per circuit \N{MIDDLE DOT} Seeds averaged within circuits \N{MIDDLE DOT} Negative reduction indicates regression",
        fontsize=12.5, color=MUTED,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in [*value_artists, *label_artists]:
        extent = artist.get_window_extent(renderer)
        if not fig.bbox.contains(extent.x0, extent.y0) or not fig.bbox.contains(extent.x1, extent.y1):
            raise ValueError(f"Chart text is clipped: {artist.get_text()}")
    for artist in value_artists:
        extent = artist.get_window_extent(renderer)
        if extent.y0 <= ax.bbox.y0 or extent.y1 >= ax.bbox.y1:
            raise ValueError(f"Value label exceeds the plotting area: {artist.get_text()}")
    extents = [artist.get_window_extent(renderer) for artist in label_artists]
    if any(left.overlaps(right) for left, right in zip(extents, extents[1:])):
        raise ValueError("Metric labels overlap.")
    description = provenance["aggregation"] + " Positive values favor the heuristic. " + provenance["selection"]
    fig.savefig(stem.with_suffix(".png"), dpi=240, facecolor="white", metadata={"Description": description})
    for extension in (".svg", ".pdf"):
        metadata = {"Title": title, "Description" if extension == ".svg" else "Subject": description}
        fig.savefig(stem.with_suffix(extension), facecolor="white", metadata=metadata)
    plt.close(fig)
    with Image.open(stem.with_suffix(".png")) as image:
        if image.size != (3840, 2160):
            raise ValueError("Unexpected presentation image dimensions.")
        image.resize((1920, 1080), Image.Resampling.LANCZOS).save(stem.with_name(stem.name + "_preview.png"))
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["metric", "label", "mean_reduction_pct"])
        writer.writeheader()
        writer.writerows(rows)
    provenance["axis_limits_pct"] = [-limit, limit]
    provenance["png_pixels"] = [3840, 2160]
    provenance["export_sha256"] = {
        extension: hashlib.sha256(stem.with_suffix(extension).read_bytes()).hexdigest()
        for extension in (".png", ".svg", ".pdf", ".csv")
    }
    stem.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {stem.with_suffix('.png')} (3840 x 2160)")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    export(args.campaign, args.output_dir or args.campaign / "exports/presentation")
