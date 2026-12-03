"""Generate paper figures & tables: Fig. 3 (Compression/Pruning), Table II, and Fig. 4 (EDP/Latency)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CONTROLLER_ORDER = [
    "Baseline",
    "PCSTALL",
    "F-LEMMA",
    "SSMDVFS(without Calibrator)",
    "SSMDVFS(with Calibrator)",
    "SSMDVFS(compressed)",
]

CONTROLLER_COLORS = {
    "Baseline": "#4C72B0",
    "PCSTALL": "#DD8452",
    "F-LEMMA": "#55A868",
    "SSMDVFS(without Calibrator)": "#8172B3",
    "SSMDVFS(with Calibrator)": "#C44E52",
    "SSMDVFS(compressed)": "#937860",
}


def plot_fig3(training_report: dict, out_path: Path) -> None:
    layer_pts = sorted(training_report.get("fig3_layer_curve", []), key=lambda x: x["flops"])
    prune_pts = sorted(training_report.get("fig3_pruning_curve", []), key=lambda x: x["flops"])
    if not layer_pts and not prune_pts:
        return

    fig, ax1 = plt.subplots(figsize=(8.0, 4.6))
    ax2 = ax1.twinx()

    if layer_pts:
        lx = [p["flops"] for p in layer_pts]
        la = [p["acc"] for p in layer_pts]
        lm = [p["mape"] for p in layer_pts]
        ax1.plot(lx, la, "-o", color="#C44E52", label="Layer-wise Accuracy (%)")
        ax2.plot(lx, lm, "--x", color="#2B6CB0", label="Layer-wise MAPE (%)")

    if prune_pts:
        px = [p["flops"] for p in prune_pts]
        pa = [p["acc"] for p in prune_pts]
        pm = [p["mape"] for p in prune_pts]
        ax1.plot(px, pa, "-s", color="#E69F00", label="Pruning Accuracy (%)")
        ax2.plot(px, pm, "--^", color="#2F855A", label="Pruning MAPE (%)")

    ax1.set_xlabel("FLOPs")
    ax1.set_ylabel("Classification Accuracy (%)", color="#C44E52")
    ax2.set_ylabel("Calibrator Regression MAPE (%)", color="#2B6CB0")
    ax1.set_title("Fig. 3 Reproduction: FLOPs vs Accuracy and MAPE")
    ax1.grid(True, linestyle=":", alpha=0.5)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def write_table_ii(training_report: dict, out_path: Path) -> None:
    t = training_report["table_ii"]
    b = t["before_compression"]
    a = t["after_compression"]
    md = [
        "# Table II Reproduction: Final Model Information",
        "",
        "| Model Information | Before Compression | After Compression |",
        "| :--- | :---: | :---: |",
        f"| DM Hidden Structure | `{b['dm_hidden_dims']}` | `{a['dm_hidden_dims']}` |",
        f"| Calibrator Hidden Structure | `{b['cal_hidden_dims']}` | `{a['cal_hidden_dims']}` |",
        f"| FLOPs (Active) | `{b['flops']}` | `{a['active_flops']}` (-{a['flops_reduction_pct']}%) |",
        f"| Accuracy (%) | `{b['accuracy_pct']}` | `{a['accuracy_pct']}` |",
        f"| MAPE (%) | `{b['mape_pct']}` | `{a['mape_pct']}` |",
        "",
    ]
    out_path.write_text("\n".join(md), encoding="utf-8")


def plot_fig4(eval_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(eval_csv)
    presets = sorted(df["preset"].unique().tolist())
    benchmarks = list(dict.fromkeys(df["benchmark"].tolist()))

    fig, axes = plt.subplots(2, len(presets), figsize=(7.0 * len(presets), 6.5), squeeze=False)
    x = np.arange(len(benchmarks))
    width = 0.13

    for col_idx, preset in enumerate(presets):
        sub = df[df["preset"] == preset]
        pct = int(round(preset * 100))

        for row_idx, (metric_col, ylabel, title_prefix) in enumerate(
            [
                ("norm_edp", "Normalized EDP", "Normalized EDP"),
                ("norm_latency", "Normalized Latency", "Normalized Latency"),
            ]
        ):
            ax = axes[row_idx][col_idx]
            for i, ctrl in enumerate(CONTROLLER_ORDER):
                c_sub = sub[sub["controller"] == ctrl].set_index("benchmark")
                vals = [float(c_sub.loc[b, metric_col]) if b in c_sub.index else 0.0 for b in benchmarks]
                offset = (i - (len(CONTROLLER_ORDER) - 1) / 2.0) * width
                ax.bar(x + offset, vals, width, label=ctrl, color=CONTROLLER_COLORS[ctrl])

            ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8, alpha=0.6)
            if metric_col == "norm_latency":
                ax.axhline(1.0 + preset, color="red", linestyle=":", linewidth=1.0, alpha=0.8)

            ax.set_xticks(x)
            ax.set_xticklabels(benchmarks, rotation=28, ha="right", fontsize=8.5)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title_prefix} (Preset {pct}%)", fontsize=10)
            ax.grid(True, axis="y", linestyle=":", alpha=0.4)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8.5, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def generate_all_artifacts(model_dir: Path, eval_dir: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    report_path = model_dir / "training_report.json"
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        plot_fig3(report, fig_dir / "fig3_compression_pruning.png")
        write_table_ii(report, fig_dir / "table_ii_model_info.md")

    eval_csv = eval_dir / "eval_results.csv"
    if eval_csv.exists():
        plot_fig4(eval_csv, fig_dir / "fig4_edp_latency.png")

    print(f"[Plot] Saved figures & tables -> {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Fig. 3, Table II, and Fig. 4.")
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/models"))
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    parser.add_argument("--fig-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    generate_all_artifacts(args.model_dir, args.eval_dir, args.fig_dir)


if __name__ == "__main__":
    main()
