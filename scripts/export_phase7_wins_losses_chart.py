"""Export wins and losses against QALM as a 16:9 presentation figure."""

from __future__ import annotations

import csv
import argparse
import hashlib
import json
from pathlib import Path

from export_phase7_presentation_charts import (
    DEFAULT_CAMPAIGN, DETAIL_LABELS, GREEN, MUTED, NAVY, RED,
    FuncFormatter, Image, Patch, np, plt,
)


def export(campaign=DEFAULT_CAMPAIGN, output=None) -> None:
    source_bytes = (campaign / "phase7/analysis.json").read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    provenance = json.loads((campaign / "phase7/provenance.json").read_text())
    if digest != provenance["outputs_sha256"]["analysis.json"]:
        raise ValueError("The analysis does not match its recorded provenance.")
    analysis = json.loads(source_bytes)
    ranked = sorted(analysis["leaderboard"], key=lambda row: (-row["wins"], row["method"]))
    circuits = analysis["counts"]["retained_circuits"]
    assert len(ranked) == 15 and circuits == 150
    assert set(row["method"] for row in ranked) == set(DETAIL_LABELS)
    assert all(row["wins"] + row["losses"] + row["ties"] == circuits for row in ranked)
    assert all(left["wins"] >= right["wins"] for left, right in zip(ranked, ranked[1:]))
    output = output or campaign / "phase7_exports/presentation"
    output.mkdir(parents=True, exist_ok=True)
    stem = output / "wins_losses_vs_qalm_60s_presentation"
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "path"})
    fig = plt.figure(figsize=(16, 9), dpi=240, facecolor="white")
    ax = fig.add_axes((0.065, 0.265, 0.915, 0.525))
    title = "Wins and Losses vs QALM Base"
    fig.text(0.065, 0.937, title, fontsize=31, weight="bold", color=NAVY)
    fig.text(0.065, 0.884, f"60-second runs  |  {circuits} circuits  |  ranked by wins", fontsize=16, color=MUTED)
    fig.text(0.065, 0.823, "Number of circuits", fontsize=14, color=NAVY)
    fig.legend(
        handles=[Patch(color=GREEN, label="Wins (fewer gates)"), Patch(color=RED, label="Losses (more gates)")],
        loc="center right", bbox_to_anchor=(0.985, 0.833), frameon=False,
        ncol=2, fontsize=14, handlelength=1.2, columnspacing=1.5,
    )
    positions = np.arange(len(ranked))
    ax.bar(positions, [row["wins"] for row in ranked], width=0.70, color=GREEN, zorder=3)
    ax.bar(positions, [-row["losses"] for row in ranked], width=0.70, color=RED, zorder=3)
    ax.set_xlim(-0.65, 14.65)
    ax.set_ylim(-85, 85)
    ax.set_yticks(np.arange(-80, 81, 20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: str(abs(int(value)))))
    ax.tick_params(axis="y", labelsize=13.5, colors=MUTED, length=0, pad=9)
    ax.set_xticks([])
    ax.grid(axis="y", color="#dce4eb", linewidth=0.8, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.axhline(0, color=NAVY, linewidth=2.1, zorder=4)
    label_artists = []
    value_artists = []
    for index, row in enumerate(ranked):
        for value, color, direction in ((row["wins"], GREEN, 1), (row["losses"], RED, -1)):
            value_artists.append(ax.annotate(
                str(value), (index, direction * value), textcoords="offset points",
                xytext=(0, direction * 7), ha="center", va="bottom" if direction == 1 else "top",
                fontsize=16, weight="bold", color=color, annotation_clip=False,
            ))
        source_name = row["method"].split("_", 1)[0]
        optimizer = row["optimizer"]
        optimizer = optimizer.upper() if optimizer in {"qalm", "mcts", "vns"} else optimizer.title()
        for y, label, size, weight, color in (
            (-0.050, f"{index + 1} · {source_name}", 14, "bold", NAVY),
            (-0.110, optimizer, 12.8, "normal", MUTED),
            (-0.166, DETAIL_LABELS[row["method"]], 12.5, "normal", NAVY),
        ):
            label_artists.append(ax.text(
                index, y, label, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=size, weight=weight, color=color, linespacing=1.10, clip_on=False,
            ))
    fig.text(
        0.065, 0.047,
        "Based on paired gate reduction per circuit · ties omitted · failed cases excluded",
        fontsize=12.5, color=MUTED,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    column_width = ax.bbox.width / 15.3
    for artist in label_artists:
        extent = artist.get_window_extent(renderer)
        assert extent.width < column_width * 0.98, artist.get_text()
        assert fig.bbox.contains(extent.x0, extent.y0) and fig.bbox.contains(extent.x1, extent.y1)
    for artist in value_artists:
        extent = artist.get_window_extent(renderer)
        assert extent.y0 > ax.bbox.y0 and extent.y1 < ax.bbox.y1
    description = (
        "Ranked by circuit wins in descending order. Wins (green, above zero) and losses "
        "(red, below zero) compare paired normalized total-gate gain with QALM on each circuit, "
        "after averaging the shared verified seeds. Counts are nonnegative; downward bars "
        "encode losses. Ties are omitted from the bars and retained in the CSV. "
        "Failed cases are excluded equally from every method without penalties."
    )
    fig.savefig(stem.with_suffix(".png"), dpi=240, facecolor="white", metadata={"Description": description})
    fig.savefig(stem.with_suffix(".svg"), facecolor="white", metadata={"Title": title, "Description": description})
    plt.close(fig)
    with Image.open(stem.with_suffix(".png")) as preview:
        assert preview.size == (3840, 2160)
        preview.resize((1920, 1080), Image.Resampling.LANCZOS).save(stem.with_name(stem.name + "_preview.png"))
    with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["Rank", "Heuristic", "Optimizer", "Wins", "Losses", "Ties", "Circuits"])
        writer.writerows((index + 1, row["method"], row["optimizer"], row["wins"], row["losses"], row["ties"], circuits) for index, row in enumerate(ranked))
    stem.with_suffix(".json").write_text(json.dumps({
        "source_analysis_sha256": digest, "circuits": circuits,
        "ranking_rule": "wins descending", "comparison_metric": "seed-mean paired normalized total-gate gain vs QALM",
        "failed_cases": "excluded equally without penalties", "ties": "omitted from bars; retained in CSV",
        "ranking": [row["method"] for row in ranked],
        "wins": [row["wins"] for row in ranked], "losses": [row["losses"] for row in ranked],
        "ties_count": [row["ties"] for row in ranked],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {stem.name}.png (3840 x 2160)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    export(args.campaign, args.output_dir)
