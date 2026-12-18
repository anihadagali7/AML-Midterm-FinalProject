"""Compare the selected model (26) with two follow-up experiments (27 and 28).

For the selected model alone, run submission_26.py. This script also scores
all three variants on the same 13 splits and verifies the three test exports.
"""

import numpy as np
import pandas as pd
from common import DATA, HERE, export, load, pool_trial_phases, split
from evaluation.saved_inputs import check
from evaluation.score_v1 import controls, evaluate, save
from evaluation.splits import ROOT, folds
from evaluation.validation import components, loss, recipes, report
from models.companion_refit import swap_phase
from scipy.special import expit
from submission_26 import FILENAME, predict_logits, saved_trial_logits, with_history

FILES = {"26": FILENAME, "27": "p2_27_distribution_shift", "28": "p2_28_phase_companion"}


def cohort_blend(reference, posterior):
    """File 27 raises the neural share from 10% to at most 30% on single phases."""
    # Files 18 and 24 differ by ten percentage points of neural weight.
    # The classifier estimates membership in the target cohort, not trial success.
    extra = 2 * np.maximum(0, 2 * posterior - 1)
    return reference["18"] + extra * (reference["24"] - reference["18"])


def complete_phases(name, rows, missing, unpooled, selected, saved):
    """File 28 reconstructs the other phase when only one row of a mixed trial is present."""
    if name != "test":
        # Historical pairs are complete, so this modification only affects test data.
        assert not missing.any()
        return selected.copy()

    assert missing.sum() == len(saved["companion"]) == 140
    companions = swap_phase(rows.loc[missing])
    both = pd.concat([rows, companions], ignore_index=True)
    pooled = pool_trial_phases(np.r_[unpooled, saved["companion"]], both)[: len(rows)]

    # Only the base model changes. Both rows share the same earlier-trial estimate.
    completed = selected.copy()
    completed[missing] += 0.95 * (pooled[missing] - unpooled[missing])
    assert np.array_equal(selected != completed, missing)
    return completed


def predict(name, train, rows, saved):
    """Return the six controls, actual predictions and simulated missing-phase predictions."""
    history, posterior = saved_trial_logits(saved, name, rows)
    assert np.isfinite(history).all() and np.all((posterior >= 0) & (posterior <= 1))
    frame = components(name, rows, "full")
    reference = controls(frame, rows)

    selected = predict_logits(train, rows, frame, history)
    shifted = cohort_blend(reference, posterior)
    mixed = rows.phase_detail.str.contains("/").to_numpy()
    missing = mixed & ~rows.trial_id.duplicated(False).to_numpy()
    unpooled = recipes(frame, rows, 0, pool=False)["15"]
    completed = complete_phases(name, rows, missing, unpooled, selected, saved)

    predictions = {"26": selected, "27": shifted, "28": completed}
    for logits in predictions.values():
        assert pd.Series(logits).groupby(rows.trial_id.to_numpy()).nunique().max() == 1

    # Estimate how each model behaves if only one phase is observed. File 28
    # can still use the complete pair to simulate a reconstructed companion.
    single = np.where(mixed, with_history(unpooled, history), selected)
    np.testing.assert_allclose(pool_trial_phases(single, rows), selected, rtol=0, atol=1e-12)
    alone = {"26": single, "27": np.where(mixed, unpooled, shifted), "28": completed}
    return reference, predictions, alone


def validate(data, saved):
    """Withhold labels until prediction, then compute per-row log losses."""
    records, rule = {}, {}
    for name, (train, held) in folds(data).items():
        reference, predictions, alone = predict(name, train, held.drop(columns="label"), saved)
        records[name] = (held, loss(held, predictions), loss(held, alone))
        rule[name] = pd.concat(
            [held[["ID", "trial_id", "phase"]], loss(held, {**reference, **predictions})],
            axis=1,
        )
    return records, rule


def verify_exports(test, predictions):
    """Regenerate the three CSVs in sample order and compare every byte."""
    destination = ROOT / "candidates"
    sample = pd.read_csv(DATA / "sample_submission.csv")
    for key, filename in FILES.items():
        export(filename, expit(predictions[key]), test, sample, destination)
        path = filename + ".csv"
        if (destination / path).read_bytes() != (HERE / "submissions" / path).read_bytes():
            raise ValueError(f"Replay differs from submission {key}")


def main():
    check()
    data = load()
    with np.load(HERE / "predictions/final.npz") as saved:
        records, rule = validate(data, saved)
        train, test = split("test", data)
        _, predictions, _ = predict("test", train, test, saved)

    verify_exports(test, predictions)
    report(records, test, ROOT / "final", "26", bootstrap=False)

    # The selection rule uses only validation losses. Public results are
    # joined separately in evaluation/leaderboard.py.
    result = evaluate(rule)
    save(ROOT / "score_v1", result)
    print(result[0].round(7).to_string())
    draws = result[-1]
    print("Fraction beating 24", (draws["26"] < draws["24"]).mean())
    print("Fraction beating 26", (draws["27"] < draws["26"]).mean())


if __name__ == "__main__":
    main()
