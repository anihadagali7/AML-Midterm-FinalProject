"""Reproduce the ablations, error counts and oracle comparisons in the paper."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "part 2"
sys.path.insert(0, str(P2 / "src"))

from common import load
from compare_finalists import predict
from evaluation.splits import CV, GAPS, TIME, folds
from evaluation.validation import components, loss, recipes, signal
from submission_26 import adaptive_blend, with_history

CORE = ["mid_file13", "knowtext_cb", "kt2_nn", "program_tree", "program_year", "hint_lite"]


CONTROLS = ["adaptive", "earlier_only", "equal_pool", "unpooled"]


def official_checks(ev, final):
    old = pd.read_csv(ROOT / "part 1/inputs/midterm_file13_val_predictions.csv")
    for key in ["ID", "trial_id", "phase", "label"]:
        assert old[key].equals(ev[key])
    old["final"] = expit(final)
    cols = ["probability", "final"]
    pairs = old.loc[old.trial_id.duplicated(False)]
    assert pairs.trial_id.nunique() == 112
    disagree = pairs[cols].ge(0.5).groupby(pairs.trial_id).nunique().eq(2).sum()
    assert disagree.tolist() == [20, 0]
    print("Paired trials with opposite decisions", disagree.to_dict())
    # Join reasons only after every held-out forecast has been made.
    reasons = pd.read_csv(ROOT / "data/part1_only/stopping_reason_val.csv")
    ann = old.merge(reasons, on="ID", validate="one_to_one")
    assert len(ann) == 198 and ann.label.eq(0).all()
    for name, group in [("Annotated", ann), ("Efficacy", ann[ann.Efficacy == 1])]:
        print(name, len(group), "predicted successes", group[cols].ge(0.5).sum().to_dict())


def measure(df, uploads):
    """Score actual uploads and the hindsight choice of one model per trial."""
    # Each phase gets 1/3 of the total, including after pooling the folds of a CV repeat.
    assert df.ID.is_unique and df.groupby("trial_id").label.nunique().max() == 1
    weights = 1 / (3 * df.groupby("phase").phase.transform("size"))
    np.testing.assert_allclose(weights.sum(), 1)
    trial = (
        df[uploads + CORE + ["earlier"] + CONTROLS]
        .mul(weights, axis=0)
        .groupby(df.trial_id)
        .sum()
    )
    scores = trial[uploads + CONTROLS].sum()
    # Minimize AFTER grouping, so both phase rows use the same model.
    for label, keys in [("uploads", uploads), ("six", CORE), ("seven", CORE + ["earlier"])]:
        scores[label] = trial[keys].min(axis=1).sum()
        assert scores[label] <= trial[keys].sum().min() + 1e-12
    return scores


def evaluate_models(show_errors=False):
    """Recompute the four validation summaries, ablations and hindsight controls."""
    recorded = pd.read_csv(
        P2 / "results/validation/scored.csv", dtype={"model": str}
    ).set_index("model")
    uploads = recorded.index.tolist()
    assert len(uploads) == 14
    records = {}
    with np.load(P2 / "predictions/final.npz") as saved:
        for name, (train, ev) in folds(load()).items():
            rows = ev.drop(columns="label")
            frame = components(name, rows, "full")
            controls, final, _ = predict(name, train, rows, saved)
            early = recipes(frame, rows, signal(train, rows))
            base = {k: logit(frame[k].clip(1e-5, 1 - 1e-5).to_numpy()) for k in CORE}
            logits = {**early, **controls, **final, **base, "earlier": saved[name][0]}

            # Table 4 changes one input at a time. Start from the fixed 10% blend
            # for the history-only control and omit history for the adaptive control.
            logits["adaptive"] = adaptive_blend(train, rows, controls["15"], base["hint_lite"])
            logits["earlier_only"] = with_history(controls["18"], logits["earlier"])
            np.testing.assert_array_equal(
                with_history(logits["adaptive"], logits["earlier"]), final["26"]
            )

            # Hold the file 15 components fixed when comparing phase pooling rules.
            unpooled = recipes(frame, rows, 0, pool=False)["15"]
            logits["unpooled"] = unpooled
            logits["equal_pool"] = (
                pd.Series(unpooled).groupby(rows.trial_id).transform("mean").to_numpy()
            )
            records[name] = pd.concat(
                [ev[["ID", "trial_id", "phase", "label"]], loss(ev, logits)], axis=1
            )
            if name == "official" and show_errors:
                official_checks(ev, final["26"])

    # Combine each repeat before computing its phase means.
    for i in range(2):
        records[f"repeat{i}"] = pd.concat(
            [records[k] for k in CV[3 * i : 3 * i + 3]], ignore_index=True
        )
    suites = {
        "official": ["official"],
        "forward": TIME,
        "gap": GAPS,
        "cv": ["repeat0", "repeat1"],
    }
    result = pd.DataFrame(
        {
            suite: pd.concat([measure(records[k], uploads) for k in keys], axis=1).mean(axis=1)
            for suite, keys in suites.items()
        }
    )
    np.testing.assert_allclose(result.loc[uploads], recorded[list(suites)], rtol=0, atol=6e-9)
    return result


def main():
    result = evaluate_models(show_errors=True)
    print(
        result.loc[
            [
                "unpooled",
                "equal_pool",
                "15",
                "18",
                "adaptive",
                "earlier_only",
                "26",
                "uploads",
                "six",
                "seven",
            ]
        ]
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    main()
