"""Evaluate historical phase priors and export logit-shift experiments on frozen HINT."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parents[2]
DATA = HERE.parent / "data"
PHASES = ("I", "II", "III")
WINDOWS = (2007, 2009, 2011)


def phase_priors(history, cutoff):
    eligible = history.loc[history.start_year.le(cutoff)]
    pooled = eligible.groupby("phase").label.mean().reindex(PHASES)
    weighted = eligible.assign(weight=np.exp((eligible.start_year - cutoff) / 3))
    recent = (
        (weighted.label * weighted.weight).groupby(weighted.phase).sum()
        / weighted.groupby("phase").weight.sum()
    ).reindex(PHASES)
    return {"pooled": pooled, "recency_tau3": recent, "half_recency": (pooled + recent) / 2}


def score_history(history):
    rows = []
    for year in WINDOWS:
        evaluation = history.loc[history.start_year.between(year + 1, year + 2)]
        rates = evaluation.groupby("phase").label.mean().reindex(PHASES)
        counts = evaluation.groupby("phase").size().reindex(PHASES)
        for name, predicted in phase_priors(history, year).items():
            loss = -(rates * np.log(predicted) + (1 - rates) * np.log1p(-predicted))
            for phase in PHASES:
                rows.append(
                    {
                        "train_through": year,
                        "prior": name,
                        "phase": phase,
                        "n": counts.loc[phase],
                        "observed_rate": rates.loc[phase],
                        "forecast_rate": predicted.loc[phase],
                        "constant_log_loss": loss.loc[phase],
                    }
                )
    return pd.DataFrame(rows)


def align(frame, template):
    assert frame.ID.is_unique and set(frame.ID) == set(template.ID)
    return frame.set_index("ID").loc[template.ID].reset_index()


def intercept_for_mean(z, target):
    return brentq(lambda shift: expit(z + shift).mean() - target, -20, 20)


def sharpen_phases(probabilities, phases, strength=1.25):
    sharpened = probabilities.copy()
    for phase in ("II", "III"):
        selected = phases.eq(phase).to_numpy()
        target = probabilities[selected].mean()
        z = strength * logit(probabilities[selected])
        sharpened[selected] = expit(z + intercept_for_mean(z, target))
    return sharpened


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "generated" / "hint_prior_trials")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    columns = ["trial_id", "start_year", "phase", "label"]
    history = pd.concat(
        [
            pd.read_csv(DATA / f"outcome_{split}.csv", usecols=columns)
            for split in ("train", "val")
        ],
        ignore_index=True,
    )
    assert not history.start_year.ge(2014).any()
    for cutoff in WINDOWS:
        fit = set(history.loc[history.start_year.le(cutoff), "trial_id"])
        heldout = history.loc[history.start_year.between(cutoff + 1, cutoff + 2), "trial_id"]
        assert not heldout.isin(fit).any()
    prior_scores = score_history(history)
    prior_scores.to_csv(args.output / "historical_prior_scores.csv", index=False)

    forecasts = phase_priors(history, 2013)
    template = pd.read_csv(DATA / "sample_submission.csv")
    test = align(pd.read_csv(DATA / "outcome_test.csv", usecols=["ID", "phase"]), template)
    original = align(pd.read_csv(HERE / "hint_part1_submission.csv"), template).label
    logits = logit(original)
    assert len(test) == 1500 and test.phase.value_counts().to_dict() == dict.fromkeys(
        PHASES, 500
    )

    # Move the phase mean toward a prior without changing its within-phase ranking.
    # The smallest candidate isolates the strongest and most consistent direction.
    recipes = {
        "01_phase1_to_pooled": ("pooled", ("I",), 1.0),
        "02_phase1_half_recent": ("recency_tau3", ("I",), 0.5),
        "03_phase1_and_3_half_recent": ("recency_tau3", ("I", "III"), 0.5),
        "04_phase1_full_recent": ("recency_tau3", ("I",), 1.0),
    }
    summary = []
    phase1_moderate = None
    for name, (prior, affected, fraction) in recipes.items():
        updated = original.to_numpy(copy=True)
        for phase in PHASES:
            selected = test.phase.eq(phase)
            z = logits[selected].to_numpy()
            before = original[selected].mean()
            estimate = forecasts[prior].loc[phase]
            target = before + fraction * (estimate - before) if phase in affected else before
            shift = intercept_for_mean(z, target) if phase in affected else 0
            if phase in affected:
                updated[selected] = expit(z + shift)
            # Adding a constant to the logits changes mean log loss by
            # A - shift * prevalence, exactly, regardless of which trials succeed.
            normalizer = (np.logaddexp(0, z + shift) - np.logaddexp(0, z)).mean()
            summary.append(
                {
                    "variant": name,
                    "phase": phase,
                    "original_mean": before,
                    "shifted_mean": target,
                    "logit_shift": shift,
                    "break_even_rate": normalizer / shift if shift else np.nan,
                    "forecast_rate": estimate,
                    "delta_if_forecast_is_correct": normalizer - shift * estimate,
                }
            )
        assert np.isfinite(updated).all() and ((0 < updated) & (updated < 1)).all()
        template.assign(label=updated).to_csv(args.output / f"{name}.csv", index=False)
        if name == "02_phase1_half_recent":
            phase1_moderate = updated
    for name, base in (
        ("05_sharpen_phases2_3", original.to_numpy()),
        ("06_phase1_uplift_sharpen", phase1_moderate),
    ):
        template.assign(label=sharpen_phases(base, test.phase)).to_csv(
            args.output / f"{name}.csv", index=False
        )
    sensitivity = pd.DataFrame(summary)
    sensitivity.to_csv(args.output / "sensitivity.csv", index=False)
    print("Historical forward splits, phase-mean constant forecast log loss")
    print(prior_scores.groupby("prior").constant_log_loss.mean().round(5).to_string())
    print("\nEstimated test prevalence by phase from historical data")
    print(pd.DataFrame(forecasts).round(4).to_string())
    print("\nExact prevalence sensitivity of the exported candidates")
    print(sensitivity.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
