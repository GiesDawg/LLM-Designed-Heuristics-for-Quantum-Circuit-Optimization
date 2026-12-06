"""Export the verified 60-second leaderboard as three 16:9 slide figures."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGN = ROOT / "results/collected_round1_train_v2"
NAVY = "#17354f"
GREEN = "#087f62"
RED = "#c63d51"
MUTED = "#526579"
DETAIL_LABELS = {
    "Sol_annealing_cool_local_basins": "Cool local\nbasins",
    "Neon_qalm_static_twoway": "Static\ntwo-way",
    "Neon_annealing_multiscale_hop": "Multiscale\nhop",
    "Neon_bandit_ducb_adaptive": "Adaptive\nDUCB",
    "Opus_annealing_fixedk_lowtemp": "Fixed k\nlow temp",
    "Opus_bandit_local_global_depth": "Local /\nglobal\ndepth",
    "Opus_qalm_stall_reducing": "Stall\nreducing",
    "Sol_bandit_selective_global": "Selective\nglobal",
    "Sol_mcts_delayed_widening": "Delayed\nwidening",
    "Opus_mcts_fixedk_restart_enqueue": "Fixed k\nrestart\nenqueue",
    "Neon_vns_hybrid_escape": "Hybrid\nescape",
    "Sol_vns_short_global_sweep": "Short global\nsweep",
    "Neon_qalm_stall_guided": "Stall\nguided",
    "Sol_qalm_narrow_static": "Narrow\nstatic",
    "Opus_vns_global_fallback": "Global\nfallback",
}
METRICS = (
    ("gate", "Mean Gate Reduction", "mean_gate_gain_pct", 1.75),
    ("cnot", "Mean CNOT Gate Reduction", "mean_cx_gain_pct", 2.5),
    ("depth", "Mean Depth Reduction", "mean_depth_gain_pct", 1.5),
)


def export(campaign: Path, output: Path) -> None:
    source = campaign / "phase7/analysis.json"
    source_bytes = source.read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    provenance = json.loads((campaign / "phase7/provenance.json").read_text())
    if digest != provenance["outputs_sha256"]["analysis.json"]:
        raise ValueError("The analysis does not match its recorded provenance.")
    analysis = json.loads(source_bytes)
    rows = analysis["leaderboard"]
    assert len(rows) == len(DETAIL_LABELS) == 15
    assert set(row["method"] for row in rows) == set(DETAIL_LABELS)
    circuits = analysis["counts"]["retained_circuits"]
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "path"})
    exports = []

    for metric, title, field, limit in METRICS:
        ranked = sorted(rows, key=lambda row: (-row[field], row["method"]))
        values = np.array([row[field] for row in ranked], dtype=float)
        assert np.isfinite(values).all() and (np.diff(values) <= 0).all()
        colors = [GREEN if value >= 0 else RED for value in values]
        fig = plt.figure(figsize=(16, 9), dpi=240, facecolor="white")
        ax = fig.add_axes((0.065, 0.265, 0.915, 0.525))
        fig.text(0.065, 0.937, title, fontsize=31, weight="bold", color=NAVY)
        fig.text(
            0.065, 0.884,
            f"60-second runs  |  {circuits} circuits  |  ranked by this measure",
            fontsize=16, color=MUTED,
        )
        fig.text(0.065, 0.823, "Reduction vs QALM (%)", fontsize=14, color=NAVY)
        fig.legend(
            handles=[Patch(color=GREEN, label="Improvement"), Patch(color=RED, label="Regression")],
            loc="center right", bbox_to_anchor=(0.985, 0.833), frameon=False,
            ncol=2, fontsize=14, handlelength=1.2, columnspacing=1.5,
        )
        ax.bar(np.arange(15), values, color=colors, width=0.70, zorder=3)
        ax.set_xlim(-0.65, 14.65)
        ax.set_ylim(-limit, limit)
        ticks = np.arange(-int(limit / 0.5), int(limit / 0.5) + 1) * 0.5
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: "0%" if value == 0 else f"{value:+g}%")
        )
        ax.tick_params(axis="y", labelsize=13.5, colors=MUTED, length=0, pad=9)
        ax.set_xticks([])
        ax.grid(axis="y", color="#dce4eb", linewidth=0.8, zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.axhline(0, color=NAVY, linewidth=2.1, zorder=4)
        ax.annotate(
            "QALM baseline Â· 0%", xy=(1, 0), xycoords=("axes fraction", "data"),
            xytext=(-2, 9), textcoords="offset points", ha="right", va="bottom",
            fontsize=14, color=NAVY, weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
        label_artists = []
        value_artists = []
        for index, (row, value, color) in enumerate(zip(ranked, values, colors)):
            value_artists.append(ax.annotate(
                f"{value:+.3f}%", (index, value), textcoords="offset points",
                xytext=(0, 7 if value >= 0 else -7), ha="center",
                va="bottom" if value >= 0 else "top", fontsize=14,
                color=color, weight="bold", annotation_clip=False,
            ))
            source_name = row["method"].split("_", 1)[0]
            optimizer = row["optimizer"]
            optimizer = optimizer.upper() if optimizer in {"qalm", "mcts", "vns"} else optimizer.title()
            for y, label, size, weight, label_color in (
                (-0.050, f"{index + 1} Â· {source_name}", 14, "bold", NAVY),
                (-0.110, optimizer, 12.8, "normal", MUTED),
                (-0.166, DETAIL_LABELS[row["method"]], 12.5, "normal", NAVY),
            ):
                label_artists.append((index, ax.text(
                    index, y, label, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=size, weight=weight,
                    color=label_color, linespacing=1.10, clip_on=False,
                )))
        fig.text(
            0.065, 0.047,
            "Equal weight per circuit Â· failed cases excluded Â· vertical scale adjusted for each measure",
            fontsize=12.5, color=MUTED,
        )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        column_width = ax.bbox.width / 15.3
        for index, artist in label_artists:
            extent = artist.get_window_extent(renderer)
            assert extent.width < column_width * 0.98, (metric, index, artist.get_text())
            assert fig.bbox.contains(extent.x0, extent.y0)
            assert fig.bbox.contains(extent.x1, extent.y1)
        for artist in value_artists:
            extent = artist.get_window_extent(renderer)
            assert extent.y0 > ax.bbox.y0 and extent.y1 < ax.bbox.y1
            assert extent.width < column_width
        stem = output / f"mean_{metric}_reduction_vs_qalm_60s_presentation"
        description = (
            "Mean paired normalized reduction: average retained seeds within each circuit, "
            "then weight circuits equally. Positive values favor the heuristic. "
            "All methods use the same verified cohort; failures are excluded without penalties. "
            "Ranked independently by this metric; symmetric vertical limits center QALM at zero."
        )
        fig.savefig(stem.with_suffix(".png"), dpi=240, facecolor="white", metadata={"Description": description})
        fig.savefig(stem.with_suffix(".svg"), facecolor="white", metadata={"Title": title, "Description": description})
        plt.close(fig)
        with Image.open(stem.with_suffix(".png")) as preview:
            assert preview.size == (3840, 2160)
            preview.resize((1920, 1080), Image.Resampling.LANCZOS).save(stem.with_name(stem.name + "_preview.png"))
        with stem.with_suffix(".csv").open("w", encoding="utf-8", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["Rank", "Heuristic", "Optimizer", "Mean Reduction vs QALM %"])
            writer.writerows((index + 1, row["method"], row["optimizer"], row[field]) for index, row in enumerate(ranked))
        exports.append({
            "metric": metric, "png": stem.with_suffix(".png").name,
            "axis_limits_pct": [-limit, limit],
            "ranking": [row["method"] for row in ranked],
            "values_pct": values.tolist(),
        })
        print(f"Saved {stem.name}.png (3840 x 2160)")
    (output / "presentation_charts.json").write_text(json.dumps({
        "source_analysis_sha256": digest, "circuits": circuits,
        "retained_cases_per_method": analysis["counts"]["retained_cases_per_method"],
        "methods": len(rows), "aspect_ratio": "16:9", "charts": exports,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    export(args.campaign, args.output_dir or args.campaign / "phase7_exports/presentation")
