"""Export the 300-second wins/losses comparison as a compact portrait chart."""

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
    DEFAULT_CAMPAIGN, GREEN, MUTED, NAVY, RED, Image, Patch,
    FuncFormatter, load_results, plt,
)


LABELS = (("total", "Gates"), ("cx", "CNOTs"), ("depth", "Depth"))


def export(campaign: Path, output: Path) -> None:
    comparison, _, provenance = load_results(campaign)
    circuits = defaultdict(list)
    for pair in comparison["paired_results"]:
        circuits[pair["input_sha256"]].append(pair)
    count = len(circuits)
    score = comparison["scores"][provenance["policy_id"]]
    rows = []
    for metric, label in LABELS:
        gains = [mean(pair["gains"][metric] for pair in repeats) for repeats in circuits.values()]
        wins = sum(gain > 1e-12 for gain in gains)
        losses = sum(gain < -1e-12 for gain in gains)
        ties = count - wins - losses
        for field, value in (("win_rate", wins), ("loss_rate", losses), ("tie_rate", ties)):
            if not math.isclose(value / count, score["metrics"][metric][field], abs_tol=1e-12):
                raise ValueError(f"Recomputed {metric} {field} differs from the saved results.")
        rows.append({"metric": metric, "label": label, "wins": wins, "losses": losses, "ties": ties, "circuits": count})

    output.mkdir(parents=True, exist_ok=True)
    stem = output / "wins_losses_vs_qalm_300s_compact_vertical"
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "path", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(9, 11.25), dpi=240, facecolor="white")
    ax = fig.add_axes((0.10, 0.24, 0.85, 0.47))
    title = "Wins and Losses vs QALM"
    fig.text(0.065, 0.94, title, fontsize=29, color=NAVY, weight="bold")
    fig.text(0.065, 0.895, f"300-second runs  |  {count} circuits  |  2 paired seeds", fontsize=14, color=MUTED)
    fig.text(0.065, 0.845, "Sol \N{MIDDLE DOT} Annealing \N{MIDDLE DOT} Cool local basins", fontsize=16, color=NAVY, weight="bold")
    legend = fig.legend(
        handles=[Patch(color=GREEN, label="Wins (lower)"), Patch(color=RED, label="Losses (higher)")],
        loc="center left", bbox_to_anchor=(0.055, 0.785), frameon=False,
        ncol=2, fontsize=13, handlelength=1.2, columnspacing=1.8,
    )
    fig.text(0.10, 0.737, "Number of circuits", fontsize=12.5, color=NAVY)
    ax.bar(range(3), [row["wins"] for row in rows], width=0.54, color=GREEN, zorder=3)
    ax.bar(range(3), [-row["losses"] for row in rows], width=0.54, color=RED, zorder=3)
    ax.set_xlim(-0.65, 2.65)
    limit = math.ceil((max(max(row["wins"], row["losses"]) for row in rows) + 20) / 20) * 20
    ax.set_ylim(-limit, limit)
    ax.set_yticks(range(-((limit - 1) // 20) * 20, limit, 20))
    # Losses are counts; bar direction carries the win/loss distinction.
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: str(abs(int(value)))))
    ax.tick_params(axis="y", labelsize=12, colors=MUTED, length=0, pad=8)
    ax.set_xticks([])
    ax.grid(axis="y", color="#dce4eb", linewidth=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(0, color=NAVY, linewidth=2, zorder=4)
    value_artists = []
    for index, row in enumerate(rows):
        for field, color, direction in (("wins", GREEN, 1), ("losses", RED, -1)):
            value_artists.append(ax.annotate(
                str(row[field]), (index, direction * row[field]), textcoords="offset points",
                xytext=(0, direction * 8), ha="center", va="bottom" if direction > 0 else "top",
                fontsize=24, weight="bold", color=color, annotation_clip=False,
            ))
        ax.text(index, -0.065, row["label"], transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=20, weight="bold", color=NAVY)
        ax.text(index, -0.145, f"{row['ties']} ties", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=13, color=MUTED)
    fig.text(0.065, 0.095, "Circuit outcomes use seed-averaged reductions.", fontsize=11.5, color=MUTED)
    fig.text(0.065, 0.062, "Ties are omitted from bars and listed beneath each measure.", fontsize=11.5, color=MUTED)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in [*fig.texts, *ax.texts, legend]:
        extent = artist.get_window_extent(renderer)
        if not fig.bbox.contains(extent.x0, extent.y0) or not fig.bbox.contains(extent.x1, extent.y1):
            raise ValueError("Chart text exceeds the figure boundaries.")
    for artist in value_artists:
        extent = artist.get_window_extent(renderer)
        if extent.y0 <= ax.bbox.y0 or extent.y1 >= ax.bbox.y1:
            raise ValueError("A count label exceeds the plotting area.")

    description = (
        "Sol annealing (Cool local basins) versus QALM at 300 seconds on 150 circuits and two paired seeds. "
        "For each metric, classify each circuit by its mean paired normalized reduction across seeds. "
        "Green upward bars show wins (lower counts or depth); red downward bars show losses (higher counts or depth). "
        "Ties within 1e-12 are omitted from bars and stated below each measure."
    )
    fig.savefig(stem.with_suffix(".png"), dpi=240, facecolor="white", metadata={"Description": description})
    for extension in (".svg", ".pdf"):
        metadata = {"Title": title, "Description" if extension == ".svg" else "Subject": description}
        fig.savefig(stem.with_suffix(extension), facecolor="white", metadata=metadata)
    plt.close(fig)
    with Image.open(stem.with_suffix(".png")) as image:
        if image.size != (2160, 2700):
            raise ValueError("Unexpected compact portrait image dimensions.")
        image.resize((1080, 1350), Image.Resampling.LANCZOS).save(stem.with_name(stem.name + "_preview.png"))
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    provenance.update({
        "chart": "wins and losses by metric", "layout": "compact portrait 4:5",
        "png_pixels": [2160, 2700], "axis_limits_circuits": [-limit, limit],
        "tie_tolerance": 1e-12, "counts": rows,
        "export_sha256": {extension: hashlib.sha256(stem.with_suffix(extension).read_bytes()).hexdigest()
                          for extension in (".png", ".svg", ".pdf", ".csv")},
    })
    stem.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {stem.with_suffix('.png')} (2160 x 2700)")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    export(args.campaign, args.output_dir or args.campaign / "exports/presentation")
