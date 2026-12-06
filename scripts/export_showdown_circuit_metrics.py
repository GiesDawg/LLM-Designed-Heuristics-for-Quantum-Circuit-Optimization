"""Combine the three reference circuit tables using verified 300-second results."""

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

from matplotlib.patches import Rectangle

from export_showdown_presentation_chart import (
    DEFAULT_CAMPAIGN, GREEN, MUTED, NAVY, RED, Image, load_results, plt,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SELECTION = ROOT / (
    "results/collected_round1_train_v2/phase7_exports/"
    "circuit_performance_compact_10_60s_selection.json"
)
FIELDS = (
    "circuit", "qalm_gate_reduction_from_input_pct", "heuristic_gate_reduction_from_input_pct",
    "qalm_cx_gain_vs_qalm_pct", "heuristic_cx_gain_vs_qalm_pct",
    "qalm_depth_gain_vs_qalm_pct", "heuristic_depth_gain_vs_qalm_pct",
)
GROUPS = (
    "Gate Reduction from Input (%)", "CX Gain vs QALM (%)", "Depth Gain vs QALM (%)",
)
WIDTHS = (0.292, 0.118, 0.118, 0.118, 0.118, 0.118, 0.118)


def circuit_results(campaign: Path, selection_path: Path) -> tuple[list[dict], dict]:
    comparison, _, provenance = load_results(campaign)
    selection_bytes = selection_path.read_bytes()
    charts = json.loads(selection_bytes)["charts"]
    names = charts[0]["circuits"]
    if len(names) != 10 or len(set(names)) != 10 or any(chart["circuits"] != names for chart in charts):
        raise ValueError("Expected the same ten reference circuits in all three tables.")
    evaluation = json.loads(read_bytes(campaign / "evaluation/evaluation.json"))
    grouped = defaultdict(list)
    for pair in comparison["paired_results"]:
        grouped[pair["circuit"]].append(pair)
    rows = []
    families = set()
    for name in names:
        pairs = grouped[name]
        if sorted(pair["seed"] for pair in pairs) != provenance["seeds"]:
            raise ValueError(f"Incomplete paired seeds for {name}.")
        if len({pair["input_sha256"] for pair in pairs}) != 1:
            raise ValueError(f"Ambiguous circuit name: {name}.")
        families.update(pair["family_group"] for pair in pairs)
        inputs = []
        for pair in pairs:
            run = evaluation["runs"][pair["job_id"]]
            if not run["scoring_eligible"] or run["verification"]["verdict"] not in {"pass", "pass_rounding"}:
                raise ValueError(f"Ineligible output for {name}.")
            if run["output_metrics"] != pair["candidate_metrics"]:
                raise ValueError(f"Saved output metrics differ for {name}.")
            inputs.append(run["input_metrics"]["total"])
        if len(set(inputs)) != 1 or inputs[0] <= 0:
            raise ValueError(f"Invalid or inconsistent input gate counts for {name}.")
        row = {
            "circuit": name,
            "qalm_gate_reduction_from_input_pct": 100 * mean(
                (inputs[0] - pair["default_metrics"]["total"]) / inputs[0] for pair in pairs
            ),
            "heuristic_gate_reduction_from_input_pct": 100 * mean(
                (inputs[0] - pair["candidate_metrics"]["total"]) / inputs[0] for pair in pairs
            ),
            "qalm_cx_gain_vs_qalm_pct": 0.0,
            "heuristic_cx_gain_vs_qalm_pct": 100 * mean(pair["gains"]["cx"] for pair in pairs),
            "qalm_depth_gain_vs_qalm_pct": 0.0,
            "heuristic_depth_gain_vs_qalm_pct": 100 * mean(pair["gains"]["depth"] for pair in pairs),
        }
        if not all(math.isfinite(row[field]) for field in FIELDS[1:]):
            raise ValueError(f"Nonfinite metric for {name}.")
        rows.append(row)
    provenance.update({
        "chart": "Three circuit metrics in one grouped comparison table",
        "selection": "Same ten circuits and order as the supplied 60-second figures; values recalculated at 300 seconds.",
        "selection_sha256": hashlib.sha256(selection_bytes).hexdigest(),
        "displayed_circuits": len(rows), "displayed_families": len(families),
        "displayed_paired_cases": sum(len(grouped[name]) for name in names),
        "families": sorted(families), "columns": list(FIELDS), "rows": rows,
        "gate_reduction_formula": "Mean across seeds of 100 * (input total gates - output total gates) / input total gates.",
        "cx_depth_gain_formula": "Mean across paired seeds of 100 * (QALM metric - heuristic metric) / max(QALM metric, 1).",
        "highlighting": "Higher reduction or gain within each circuit/metric pair; ties within 1e-10 percentage points share the highlight.",
    })
    return rows, provenance


def export(campaign: Path, selection_path: Path, output: Path) -> None:
    rows, provenance = circuit_results(campaign, selection_path)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "circuit_gate_cx_depth_300s_combined"
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "path", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(16, 9), dpi=240, facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    title = "Circuit Performance at 300 Seconds"
    fig.text(0.025, 0.947, title, fontsize=28, weight="bold", color=NAVY)
    fig.text(
        0.025, 0.887,
        f"Top heuristic vs QALM  |  {len(rows)} circuits across {provenance['displayed_families']} families  |  2 paired verified seeds",
        fontsize=14, color=MUTED,
    )
    display = []
    for row in rows:
        formatted = [row["circuit"]]
        for column, field in enumerate(FIELDS[1:], 1):
            value = row[field]
            formatted.append(f"{value:+.2f}%" if column > 2 and abs(value) > 1e-10 else f"{value:.2f}%")
        display.append(formatted)
    x, y, width, height = 0.025, 0.245, 0.95, 0.54
    group_height = 0.072
    table = ax.table(
        cellText=display, colLabels=("", "QALM", "Top Heuristic", "QALM", "Top Heuristic", "QALM", "Top Heuristic"),
        cellLoc="center", colLoc="center", colWidths=WIDTHS, bbox=(x, y, width, height),
    )
    table.auto_set_font_size(False)
    for (row_index, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d8e2eb")
        cell.set_linewidth(0.55)
        cell.PAD = 0.03
        text = cell.get_text()
        if row_index == 0:
            cell.set_facecolor(NAVY)
            cell.set_edgecolor("#93a8b8")
            text.set(color="white", fontsize=12.5, weight="bold")
            continue
        row = rows[row_index - 1]
        cell.set_facecolor("white" if row_index % 2 else "#f4f7fb")
        text.set(color=NAVY, fontsize=13.5)
        if column == 0:
            text.set_ha("left")
            text.set_fontsize(12.8)
            continue
        value = row[FIELDS[column]]
        text.set_color(GREEN if value > 1e-10 else RED if value < -1e-10 else MUTED)
        if column % 2:
            cell.set_facecolor("#edf2f7")
        first = column if column % 2 else column - 1
        best = max(row[FIELDS[first]], row[FIELDS[first + 1]])
        if math.isclose(value, best, abs_tol=1e-10, rel_tol=0):
            cell.set_facecolor("#dcefe6")
            text.set(weight="bold", color=GREEN if value >= 0 else RED)

    group_texts = []
    top = y + height
    first_column_width = width * WIDTHS[0]
    # A single spanning circuit header keeps all three measures aligned.
    header_height = height / (len(rows) + 1)
    ax.add_patch(Rectangle(
        (x, top - header_height), first_column_width, group_height + header_height,
        transform=ax.transAxes, facecolor=NAVY, edgecolor="#93a8b8", linewidth=0.55, zorder=4,
    ))
    group_texts.append(ax.text(
        x + 0.009, top + (group_height - header_height) / 2, "Circuit",
        transform=ax.transAxes, va="center", ha="left", fontsize=13, weight="bold", color="white", zorder=5,
    ))
    group_width = width * 2 * WIDTHS[1]
    for index, label in enumerate(GROUPS):
        left = x + first_column_width + index * group_width
        ax.add_patch(Rectangle(
            (left, top), group_width, group_height, transform=ax.transAxes,
            facecolor=NAVY, edgecolor="#93a8b8", linewidth=0.55,
        ))
        group_texts.append(ax.text(
            left + group_width / 2, top + group_height / 2, label,
            transform=ax.transAxes, va="center", ha="center", fontsize=13.5, weight="bold", color="white",
        ))
    notes = (
        (0.178, f"Top heuristic: {provenance['heuristic']} (annealing).", 12, "bold"),
        (0.132, "Same 10 circuits as the supplied 60-second figures. Seed means shown; green shading marks the better result within each pair.", 10.5, "normal"),
        (0.093, "Gate reduction = 100 \N{MULTIPLICATION SIGN} (input \N{MINUS SIGN} output) / input. CX/depth gain = mean[100 \N{MULTIPLICATION SIGN} (QALM \N{MINUS SIGN} heuristic) / max(QALM, 1)] across seeds.", 10.1, "normal"),
        (0.054, "Positive = reduction; negative = regression. QALM is the 0% reference for CX/depth gains; ties share the highlight.", 10.5, "normal"),
    )
    for note_y, text, size, weight in notes:
        fig.text(0.025, note_y, text, fontsize=size, color=NAVY if weight == "bold" else MUTED, weight=weight)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for cell in table.get_celld().values():
        box = cell.get_window_extent(renderer)
        extent = cell.get_text().get_window_extent(renderer)
        if not box.contains(extent.x0, extent.y0) or not box.contains(extent.x1, extent.y1):
            raise ValueError(f"Text exceeds a table cell: {cell.get_text().get_text()}")
    for text in [*fig.texts, *group_texts]:
        extent = text.get_window_extent(renderer)
        if not fig.bbox.contains(extent.x0, extent.y0) or not fig.bbox.contains(extent.x1, extent.y1):
            raise ValueError(f"Text exceeds figure boundaries: {text.get_text()}")
    description = provenance["selection"] + " " + provenance["cx_depth_gain_formula"]
    fig.savefig(stem.with_suffix(".png"), dpi=240, facecolor="white", metadata={"Description": description})
    for extension in (".svg", ".pdf"):
        metadata = {"Title": title, "Description" if extension == ".svg" else "Subject": description}
        fig.savefig(stem.with_suffix(extension), facecolor="white", metadata=metadata)
    plt.close(fig)
    with Image.open(stem.with_suffix(".png")) as picture:
        if picture.size != (3840, 2160):
            raise ValueError("Unexpected figure dimensions.")
        picture.resize((1920, 1080), Image.Resampling.LANCZOS).save(stem.with_name(stem.name + "_preview.png"))
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    provenance.update({
        "png_pixels": [3840, 2160],
        "export_sha256": {extension: hashlib.sha256(stem.with_suffix(extension).read_bytes()).hexdigest()
                          for extension in (".png", ".svg", ".pdf", ".csv")},
    })
    stem.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {stem.with_suffix('.png')} (3840 x 2160)")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    export(args.campaign, args.selection, args.output_dir or args.campaign / "exports/presentation")
