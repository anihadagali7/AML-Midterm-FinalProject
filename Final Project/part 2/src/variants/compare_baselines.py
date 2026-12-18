"""Reproduce the report comparisons from saved component probabilities, without fitting."""

import numpy as np
import pandas as pd
from common import (
    EVAL_SPLITS,
    HERE,
    SCORED,
    USE_REFIT,
    WINDOWS,
    load,
    phase_logloss,
    pool_trial_phases,
    preds,
    score_table,
    split,
)
from variants.early_blends import BASELINE
from scipy.optimize import brentq
from scipy.special import expit, logit


def phase_one_adjustment(train, rows, z):
    """Transfer the Part 1 half-step, estimating the prior within each fit."""
    history = train.loc[train.phase.eq("I") & train.start_year.notna()]
    weights = np.exp((history.start_year - history.start_year.max()) / 3)
    prior = np.average(history.label, weights=weights)
    mask = rows.phase.eq("I").to_numpy()
    target = (prior + expit(z[mask]).mean()) / 2
    shift = brentq(lambda b: expit(z[mask] + b).mean() - target, -20, 20)
    return z + mask * shift


def compare():
    data = load()
    results = {}
    for name in [*EVAL_SPLITS, "test"]:
        train, rows = split(name, data)
        assert set(train.trial_id).isdisjoint(rows.trial_id)

        def z(component, split_name=name):
            return logit(np.clip(preds(component, split_name, data), 1e-5, 1 - 1e-5))

        def history(prefix):
            return 0.225 * z(prefix + "_tree") + 0.15 * z(prefix + "_year")

        mid = z("mid_file13")
        base = 0.3875 * mid + 0.225 * z("kt2_nn") + 0.0125 * z("knowtext_cb")
        unpooled = base + history("program")
        final = pool_trial_phases(unpooled, rows)
        if name == "test":
            if not USE_REFIT:
                first = sum(w * z(c) for c, w in BASELINE.items())
                for filename, logits, tolerance in [
                    ("p2_01_mid70_knowtext30.csv", first, 1e-14),
                    ("p2_15_history_step.csv", final, 5.1e-11),
                ]:
                    saved = pd.read_csv(SCORED / filename)
                    assert saved.ID.equals(rows.ID)
                    np.testing.assert_allclose(
                        saved.label, expit(logits), atol=tolerance, rtol=0
                    )
            continue
        variants = {
            "midterm_refit": mid,
            "15_without_program_history": pool_trial_phases(
                base + history("program_control"), rows
            ),
            "15_without_pooling": unpooled,
            "15_as_submitted": final,
            "15_plus_phase_I_adjustment": phase_one_adjustment(train, rows, final),
        }
        results[name] = {key: phase_logloss(rows, expit(v)) for key, v in variants.items()}

    table = pd.DataFrame(results)
    table["window_mean"] = table[list(WINDOWS)].mean(axis=1)
    table["all_mean"] = table[EVAL_SPLITS].mean(axis=1)
    return table.rename_axis("variant").reset_index(), data


if __name__ == "__main__":
    comparisons, data = compare()
    names = pd.read_csv(HERE / "predictions/official.csv.gz", nrows=0).columns.drop("ID")
    components = score_table(names, data)
    dest = HERE / "generated"
    dest.mkdir(exist_ok=True)
    for name, table in [("comparisons", comparisons), ("components", components)]:
        table.to_csv(dest / f"{name}.csv", index=False, float_format="%.8f")
        if not USE_REFIT:
            saved = pd.read_csv(HERE / "results" / f"{name}.csv")
            pd.testing.assert_frame_equal(saved, table, atol=5.1e-9, rtol=0)
    print(comparisons.round(6).to_string(index=False))
