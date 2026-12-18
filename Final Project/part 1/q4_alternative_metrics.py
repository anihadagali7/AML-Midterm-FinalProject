"""Part 1 Q4: evaluation beyond Log Loss for the Midterm model on outcome_val.csv.

Models compared (all fit on the 8,037 training rows, scored on the 1,013 validation rows):
  - Midterm final (file 13 recipe)            midterm_file13_val_predictions.csv
  - Eligibility-text LR baseline (Midterm)    midterm_baseline_val_predictions.csv
  - Constant prior: training success rate of the trial's phase (no features)
Metrics: discrimination (ROC-AUC, PR-AUC, bootstrap CI), calibration (ECE, calibration-in-the-large,
calibration slope, reliability diagram), Brier score with Murphy decomposition and skill vs. the prior,
and threshold metrics at 0.5 (F1, failure recall = specificity, balanced accuracy).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUTPUT = HERE / "generated" / "results"
PHASES = ["I", "II", "III"]
BINS, BOOT, SEED = 10, 2000, 0


def load_validation():
    """Use training success rates as a constant baseline within each phase."""
    val = pd.read_csv(DATA / "outcome_val.csv", usecols=["ID", "phase", "label"])
    train = pd.read_csv(DATA / "outcome_train.csv", usecols=["phase", "label"])
    mid = pd.read_csv(HERE / "inputs" / "midterm_file13_val_predictions.csv")
    base = pd.read_csv(HERE / "inputs" / "midterm_baseline_val_predictions.csv")
    assert mid.ID.equals(val.ID) and base.ID.equals(val.ID)
    models = {
        "Midterm final": mid.probability.to_numpy(),
        "Eligibility LR baseline": base.probability.to_numpy(),
        "Constant phase prior": val.phase.map(train.groupby("phase").label.mean()).to_numpy(),
    }

    return val, models


def quantile_bins(p):
    edges = np.unique(np.quantile(p, np.linspace(0, 1, BINS + 1)))
    return np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)


def calibration(y, p):
    """Compare observed and predicted rates within each probability bin."""
    b = quantile_bins(p)
    df = (
        pd.DataFrame(dict(y=y, p=p, b=b))
        .groupby("b")
        .agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
    )
    w = df.n / len(y)
    ece = float((w * (df.obs - df.pred).abs()).sum())
    rel = float((w * (df.pred - df.obs) ** 2).sum())  # Murphy reliability (lower is better)
    res = float((w * (df.obs - y.mean()) ** 2).sum())  # resolution (higher is better)
    return ece, rel, res, df


def cal_slope(y, p):
    if np.ptp(p) < 1e-9:
        return np.nan  # constant predictor: slope undefined
    z = np.log(p / (1 - p)).reshape(-1, 1)
    return float(LogisticRegression(C=1e6).fit(z, y).coef_[0, 0])


def boot_ci(y, p, fn, rng):
    """Resample rows and skip draws with a single class, where ROC AUC is undefined."""
    idx = rng.integers(0, len(y), (BOOT, len(y)))
    vals = [fn(y[i], p[i]) for i in idx if 0 < y[i].sum() < len(i)]
    return np.percentile(vals, [2.5, 97.5])


def evaluate(val, models):
    """Evaluate each phase separately and then all validation rows together."""
    rng = np.random.default_rng(SEED)
    rows, curves = [], {}
    for name, prob in models.items():
        for phase in PHASES + ["All"]:
            m = np.ones(len(val), bool) if phase == "All" else (val.phase == phase).to_numpy()
            y, p = val.label.to_numpy()[m], prob[m]
            prior = models["Constant phase prior"][m]
            ece, rel, res, table = calibration(y, p)
            brier = brier_score_loss(y, p)
            yhat = (p >= 0.5).astype(int)
            const = np.ptp(p) < 1e-9
            auc_lo, auc_hi = (np.nan, np.nan) if const else boot_ci(y, p, roc_auc_score, rng)
            rows.append(
                dict(
                    model=name,
                    phase=phase,
                    n=int(m.sum()),
                    base_rate=y.mean(),
                    log_loss=log_loss(y, p, labels=[0, 1]),
                    roc_auc=np.nan if const else roc_auc_score(y, p),
                    roc_auc_lo=auc_lo,
                    roc_auc_hi=auc_hi,
                    pr_auc=average_precision_score(y, p),
                    brier=brier,
                    brier_skill=1 - brier / brier_score_loss(y, prior),
                    reliability=rel,
                    resolution=res,
                    uncertainty=y.mean() * (1 - y.mean()),
                    ece=ece,
                    mean_pred_minus_rate=p.mean() - y.mean(),
                    cal_slope=cal_slope(y, p),
                    f1_at_05=f1_score(y, yhat, zero_division=0),
                    failure_recall_at_05=recall_score(y, yhat, pos_label=0, zero_division=0),
                    balanced_acc_at_05=balanced_accuracy_score(y, yhat),
                    predicted_success_share=yhat.mean(),
                )
            )
            curves[(name, phase)] = table

    return pd.DataFrame(rows), curves


def plot_reliability(res_df, curves):
    """Compare observed and predicted success in each quantile bin."""
    colors = {"Midterm final": "#257de0", "Eligibility LR baseline": "#f47230"}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, phase in zip(axes, PHASES):
        ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="Perfect calibration")
        for name, c in colors.items():
            t = curves[(name, phase)]
            ax.plot(t.pred, t.obs, color=c, lw=2, marker="o", ms=4, label=name)
        r = res_df[(res_df.model == "Midterm final") & (res_df.phase == phase)].iloc[0]
        ax.set(
            title=f"Phase {phase} (n={r.n}, ECE={r.ece:.3f})",
            xlim=(0, 1),
            ylim=(0, 1),
            xlabel="Mean predicted P(success)",
        )
        ax.grid(color="#e5e5e5", lw=0.8)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Observed success rate")
    axes[0].legend(fontsize=7, loc="upper left", frameon=False)
    fig.suptitle(
        "Reliability diagram on validation (10 quantile bins; ECE shown for Midterm final)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT / "q4_reliability.png", dpi=200)
    plt.close(fig)


def main():
    """Check the Brier decomposition and write the Q4 diagnostics."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    val, models = load_validation()
    res_df, curves = evaluate(val, models)

    # Self-checks: Murphy decomposition is close to the Brier score; constant prior has zero skill on itself.
    d = res_df
    assert np.allclose(d.reliability - d.resolution + d.uncertainty, d.brier, atol=0.01)
    assert np.allclose(
        d[d.model == "Constant phase prior"].query("phase != 'All'").brier_skill, 0
    )
    res_df.to_csv(OUTPUT / "q4_metrics.csv", index=False)
    with pd.option_context(
        "display.width", 250, "display.max_columns", 30, "display.precision", 3
    ):
        print(
            res_df.drop(columns=["roc_auc_lo", "roc_auc_hi", "uncertainty"]).to_string(
                index=False
            )
        )
        print(
            res_df[["model", "phase", "roc_auc", "roc_auc_lo", "roc_auc_hi"]].to_string(
                index=False
            )
        )

    plot_reliability(res_df, curves)


if __name__ == "__main__":
    main()
