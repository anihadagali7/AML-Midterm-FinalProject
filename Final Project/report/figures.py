"""Build the figures used in the final report, sized for the CVPR two-column layout.

Outputs, written to fig/ next to this file:
  fig/q3_reason_errors.png  false-success rate by stopping reason (Part 1, Q3)
  fig/tuning.png            CatBoost capacity scan (Part 2), sized for one column

The reason figure redraws the recorded Part 1 analysis at report scale from
``part 1/results/q3_reason_errors.csv``, produced by ``q3_stopping_reason_errors.py``;
the scan reads ``part 2/results/catboost_scan.csv``. Nothing here recomputes a model.

Run from this folder:  python figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P1 = ROOT / "part 1"
FIG = HERE / "fig"
BINS = 10  # the bin count used by q4_alternative_metrics.py
PHASES = ["I", "II", "III"]



def reason_figure():
    table = pd.read_csv(P1 / "results" / "q3_reason_errors.csv").set_index("group")
    reasons = table.loc[["Efficacy", "Other", "Safety", "Recruitment", "Funding"]]
    overall = table.loc["All annotated failures", "rate"]
    labels = [f"{r} ({int(v.false_success)}/{int(v.n)})" for r, v in reasons.iterrows()]
    y = np.arange(len(reasons))[::-1]

    fig, ax = plt.subplots(figsize=(3.35, 1.45))
    ax.barh(y, reasons.rate, color="#1f77b4", height=.62)
    ax.errorbar(reasons.rate, y, xerr=[reasons.rate - reasons.wilson_low,
                                       reasons.wilson_high - reasons.rate],
                fmt="none", ecolor="#333333", elinewidth=.9, capsize=2.5)
    ax.axvline(overall, color="gray", ls="--", lw=.9)
    ax.text(overall + .02, 4.52, f"all annotated: {overall:.0%}", color="gray", fontsize=6.5,
            va="center")
    ax.set_ylim(-.6, 4.9)
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.set_xlim(0, 1)
    ax.set_xticks(np.arange(0, 1.01, .25))
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlabel("failed trials predicted successful ($p \\geq 0.5$)", fontsize=8)
    ax.grid(axis="x", alpha=.3)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=.4)
    fig.savefig(FIG / "q3_reason_errors.png", dpi=320)
    plt.close(fig)


def tuning_figure():
    scan = pd.read_csv(ROOT / "part 2" / "results" / "catboost_scan.csv")
    fig, left = plt.subplots(figsize=(3.35, 1.7))

    colors = {4: "#1f77b4", 6: "#d62728", 8: "#2ca02c"}
    for (depth, l2), g in scan.groupby(["depth", "l2_leaf_reg"]):
        g = g.sort_values("iterations")
        left.plot(g.iterations, g.all_mean, marker="o", ms=3.5, lw=1.2, color=colors[depth],
                  ls="-" if l2 == 3 else "--", label=f"depth {depth}, $\\lambda_{{L2}}={l2}$")
    left.set_xscale("log")
    left.set_xticks([400, 800, 1500])
    left.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    left.minorticks_off()
    left.set_xlabel("boosting iterations", fontsize=8)
    left.set_ylabel("four-split mean log loss", fontsize=8)
    left.legend(fontsize=6, ncol=2, frameon=False, loc="upper center",
                columnspacing=.7, handlelength=1.3)
    left.tick_params(labelsize=7)
    left.grid(alpha=.3)

    fig.tight_layout(pad=.4)
    fig.savefig(FIG / "tuning.png", dpi=320)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    reason_figure()
    tuning_figure()
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()
