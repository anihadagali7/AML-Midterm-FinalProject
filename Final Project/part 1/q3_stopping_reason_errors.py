"""Part 1 Q3: Midterm model false-success rate by ground-truth stopping reason (validation set).

Predictions: Midterm file 13 recipe fit on the 8,037 training rows only, scored on outcome_val.csv
(restored from the Midterm experiment record; validation phase-mean log loss 0.55328).
Run from anywhere: python "q3_stopping_reason_errors.py"
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUTPUT = HERE / "generated" / "results"
REASONS = ["Safety", "Funding", "Efficacy", "Recruitment", "Other"]
THRESHOLD = 0.5


def wilson(k, n, z=1.96):
    """Return the Wilson interval for a binomial proportion."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - half) / (1 + z * z / n), (centre + half) / (1 + z * z / n)


def summarize(rows, name):
    k, n = int(rows.false_success.sum()), len(rows)
    lo, hi = wilson(k, n)
    return dict(
        group=name,
        n=n,
        false_success=k,
        rate=k / n if n else np.nan,
        wilson_low=lo,
        wilson_high=hi,
        mean_prob=rows.probability.mean(),
    )


def load_validation():
    """Align Midterm predictions with annotations by ID. An unannotated row is not a negative tag."""
    val = pd.read_csv(DATA / "outcome_val.csv", usecols=["ID", "trial_id", "phase", "label"])
    reasons = pd.read_csv(DATA / "part1_only" / "stopping_reason_val.csv")
    pred = pd.read_csv(
        HERE / "inputs" / "midterm_file13_val_predictions.csv", usecols=["ID", "probability"]
    )
    assert pred.ID.equals(val.ID), "predictions must align with outcome_val.csv"

    df = val.merge(pred, on="ID", validate="one_to_one").merge(reasons, on="ID", how="left")
    df["annotated"] = df[REASONS].notna().all(axis=1)
    df[REASONS] = df[REASONS].fillna(0).astype(int)
    df["false_success"] = (df.label == 0) & (df.probability >= THRESHOLD)
    ann = df[df.annotated]
    assert ann.trial_id.nunique() == 171 and df.loc[df.label == 0, "trial_id"].nunique() == 398
    assert len(ann) == 198 and (ann.label == 0).all()  # every annotated trial is a failure

    return df, ann, reasons


def error_tables(df, ann, reasons):
    """Count each failure in every applicable category, but only once in the total."""
    # Overall table: one row per category (multi-label trials count in each), plus context rows.
    rows = [summarize(ann[ann[r] == 1], r) for r in REASONS]
    rows += [
        summarize(ann, "All annotated failures"),
        summarize(df[(df.label == 0) & ~df.annotated], "Unannotated failures"),
        summarize(df[df.label == 0], "All failed validation rows"),
    ]
    overall = pd.DataFrame(rows)

    # Per-phase breakdown of the five categories.
    by_phase = pd.DataFrame(
        [
            dict(phase=p, **summarize(ann[(ann.phase == p) & (ann[r] == 1)], r))
            for p in ["I", "II", "III"]
            for r in REASONS
        ]
    )

    # Self-check: category counts match the label file; rates match a direct recount.
    assert (
        overall.set_index("group").loc[REASONS, "n"].tolist() == reasons[REASONS].sum().tolist()
    )
    assert overall.loc[0, "false_success"] == int(
        ((ann.Safety == 1) & (ann.probability >= 0.5)).sum()
    )

    return overall, by_phase


def plot_errors(overall):
    """Show false-success rates with 95% Wilson intervals and category counts."""
    plot = overall.iloc[:5].sort_values("rate")
    ref = overall.set_index("group").loc["All annotated failures"]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    y = np.arange(len(plot))
    ax.barh(y, plot.rate, height=0.55, color="#257de0")
    ax.errorbar(
        plot.rate,
        y,
        xerr=[plot.rate - plot.wilson_low, plot.wilson_high - plot.rate],
        fmt="none",
        ecolor="#191919",
        elinewidth=1,
        capsize=3,
    )
    ax.axvline(ref.rate, color="#666666", lw=1, ls="--")
    ax.text(
        ref.rate + 0.01,
        -0.45,
        f"all annotated: {ref.rate:.0%}",
        color="#666666",
        fontsize=8,
        va="center",
    )
    ax.set_yticks(
        y, [f"{g} ({k}/{n})" for g, k, n in zip(plot.group, plot.false_success, plot.n)]
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of failed rows predicted successful (p ≥ 0.5)")
    ax.set_ylim(-0.75, len(plot) - 0.5)
    fig.suptitle(
        "Midterm false-success rate by stopping reason (validation, 95% CI)", fontsize=10
    )
    ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUTPUT / "q3_reason_errors.png", dpi=200)
    plt.close(fig)


def main():
    """Save the validation tables and diagnostic figure for Q3."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    df, ann, reasons = load_validation()
    overall, by_phase = error_tables(df, ann, reasons)

    overall.to_csv(OUTPUT / "q3_reason_errors.csv", index=False)
    by_phase.to_csv(OUTPUT / "q3_reason_errors_by_phase.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(overall.to_string(index=False))
        print()
        print(by_phase.to_string(index=False))
        print("\nMulti-label annotated rows:", int((ann[REASONS].sum(axis=1) > 1).sum()))

    plot_errors(overall)


if __name__ == "__main__":
    main()
