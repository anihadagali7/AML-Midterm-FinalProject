"""Rebuild the three single-column report figures from checked result tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
P1 = HERE.parent / "part 1" / "results"
P2 = HERE.parent / "part 2" / "results"
FIG = HERE / "fig"
INK, TEAL, RUST = "#193449", "#006d70", "#a94417"
plt.rcParams.update(
    {
        "font.size": 8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "grid.color": "#dce3e7",
        "grid.linewidth": 0.6,
    }
)


def save(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=400, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def reasons():
    table = pd.read_csv(P1 / "q3_reason_errors.csv", index_col="group")
    data = table.loc[["Efficacy", "Other", "Safety", "Recruitment", "Funding"]]
    y = np.arange(len(data))[::-1]
    fig, ax = plt.subplots(figsize=(3.55, 1.48))
    fig.subplots_adjust(left=0.26, right=0.87, bottom=0.17, top=0.98)
    ax.set_yticks(y, [f"{r}  {int(v.false_success)}/{int(v.n)}" for r, v in data.iterrows()])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x")
    ax.axvline(table.loc["All annotated failures", "rate"], color="#687883", lw=1, ls="--")
    ax.errorbar(
        data.rate,
        y,
        xerr=[data.rate - data.wilson_low, data.wilson_high - data.rate],
        fmt="o",
        ms=4.5,
        color=TEAL,
        capsize=2.5,
        lw=1.3,
    )
    for i, v in zip(y, data.rate):
        ax.text(1.06, i, f"{v:.1%}", ha="left", va="center", fontweight="bold")
    ax.set(xlim=(0, 1), ylim=(-0.55, 4.55))
    save(fig, "q3_reason_errors")


def attribution():
    data = pd.read_csv(P2 / "attribution.csv", index_col=0)
    data = (
        -1000
        * data.loc[["pooling", "neighbors", "program", "weights"], ["forward", "official"]]
    )
    fig, ax = plt.subplots(figsize=(3.45, 1.7))
    y = np.arange(len(data))[::-1]
    ax.set_yticks(y, ["Trial pooling", "Neighbors", "Program trees", "Base weights"])
    for k, name, off, color in [
        ("forward", "Forward", 0.17, TEAL),
        ("official", "Official", -0.17, RUST),
    ]:
        ax.barh(y + off, data[k], height=0.27, color=color, label=name)
    ax.axvline(0, color=INK, lw=0.75)
    ax.set_xticks([-1, 0, 1, 2, 3])
    ax.set_xlim(-1, 3.6)
    ax.grid(axis="x")
    ax.set_xlabel("Reduction in log loss (× 1,000)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 0.96), ncol=2, handlelength=1.3)
    save(fig, "attribution")


def tuning():
    scan = pd.read_csv(P2 / "catboost_scan.csv")
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.45), sharey=True)
    for ax, penalty in zip(axes, (3, 10)):
        ax.set_title(f"L2 penalty {penalty}", fontsize=8, pad=3)
        for depth, marker, color in [(4, "s", INK), (6, "o", TEAL), (8, "^", RUST)]:
            data = scan.loc[(scan.depth == depth) & (scan.l2_leaf_reg == penalty)].sort_values(
                "iterations"
            )
            ax.plot(
                data.iterations,
                data.all_mean,
                marker=marker,
                ms=3.8,
                lw=1.1,
                color=color,
                label=f"Depth {depth}",
            )
        ax.set_xticks([400, 800, 1500])
        ax.set_yticks([0.554, 0.558, 0.562, 0.566])
        ax.set_xlim(285, 1615)
        ax.grid(axis="y")
    axes[0].set_ylabel("Mean log loss")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.53, -0.02),
        ncol=3,
        handlelength=1.2,
        columnspacing=1.0,
    )
    save(fig, "tuning")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    reasons()
    attribution()
    tuning()
