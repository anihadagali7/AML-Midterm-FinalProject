"""Reproduce the selected Part 2 ensemble from saved component probabilities.

Start at predict_logits() to follow one prediction. All blends operate on log
odds. Only the export step converts the ensemble back to probabilities.

Run from Part 2 with `python src/submission_26.py`. Training the component
models is a separate step described in the README.
"""

from functools import cache
from hashlib import sha256

import numpy as np
import pandas as pd
from common import DATA, HERE, export, load, pool_trial_phases, split
from models.knowledge import entity_keys
from scipy.special import expit, logit

FILENAME = "p2_26_adaptive_history"


def predict_logits(train, rows, probabilities, earlier):
    """Return one logit per input row, in the original row order.

    The first six models produce row probabilities. The earlier-trial model
    in models/trial_history.py already supplies raw CatBoost logits, one per trial.
    """
    assert "label" not in rows
    assert set(train.trial_id).isdisjoint(rows.trial_id)

    # 1. Blend the Midterm, text and program models. Both phase rows of a
    # combined trial describe the same outcome, so give them a shared estimate.
    logits = component_logits(probabilities)
    pooled = pool_trial_phases(base_ensemble(logits), rows)

    # 2. Increase HINT-lite's weight when there is no matching drug and
    # indication in this split's fitting data. Mixed designs keep the pooled value.
    adaptive = adaptive_blend(train, rows, pooled, logits["hint_lite"])

    # 3. Add a small contribution from similar trials that started earlier.
    return with_history(adaptive, earlier)


def component_logits(probabilities):
    """Clip extreme probabilities before taking log odds."""
    values = logit(probabilities.clip(1e-5, 1 - 1e-5).to_numpy())
    return dict(zip(probabilities.columns, values.T, strict=True))


def base_ensemble(logits):
    """File 15 before phase pooling. The two program trees differ by the year feature."""
    program = 0.60 * logits["program_tree"] + 0.40 * logits["program_year"]
    return (
        0.3875 * logits["mid_file13"]
        + 0.2250 * logits["kt2_nn"]  # CatBoost with nearest-neighbor features
        + 0.0125 * logits["knowtext_cb"]
        + 0.3750 * program
    )


@cache
def program_pairs():
    """Index label-free drug and indication pairs once for all validation splits."""
    trials = load()["all"].drop_duplicates("trial_id")
    pairs = {}
    for trial_id, keys in zip(trials.trial_id, entity_keys(trials), strict=True):
        drugs = {
            drug
            for drug in keys["drug"] | keys["matched_drug"]
            if "placebo" not in drug and drug != "control"
        }
        indications = keys["disease"] | keys["icd3"]
        pairs[trial_id] = {(drug, indication) for drug in drugs for indication in indications}
    return pairs


def neural_weights(train, rows):
    """Choose the neural weight from coverage in the fitting trials only."""
    pairs = program_pairs()
    seen = set().union(*(pairs[trial] for trial in train.trial_id.unique()))
    no_match = np.array([seen.isdisjoint(pairs[trial]) for trial in rows.trial_id])
    mixed = rows.phase_detail.str.contains("/").to_numpy()

    return np.where(mixed, 0.0, np.where(no_match, 0.20, 0.10))


def adaptive_blend(train, rows, pooled, neural):
    """Keep the pooled estimate for mixed designs and blend HINT-lite for single phases."""
    weight = neural_weights(train, rows)
    known = 0.90 * pooled + 0.10 * neural  # File 18
    unseen = 0.80 * pooled + 0.20 * neural  # File 24
    return np.where(weight == 0, pooled, np.where(weight == 0.20, unseen, known))


def with_history(base, earlier):
    """Use the same 5% history weight for the final model and its Table 4 control."""
    return 0.95 * base + 0.05 * earlier


def saved_trial_logits(saved, name, rows):
    """Check row order before combining saved arrays with the component CSV."""
    digest = sha256("\n".join(rows.ID).encode()).hexdigest()
    if saved[name + "_order"].item() != digest:
        raise ValueError(f"Saved trial predictions are out of order for {name}")
    return saved[name]


def main():
    train, test = split("test", load())
    components = pd.read_csv(HERE / "predictions/test.csv.gz")
    if not components.ID.equals(test.ID):
        raise ValueError("Component predictions are out of order")

    with np.load(HERE / "predictions/final.npz") as saved:
        earlier = saved_trial_logits(saved, "test", test)[0]
    logits = predict_logits(train, test, components.drop(columns="ID"), earlier)

    sample = pd.read_csv(DATA / "sample_submission.csv")
    destination = HERE / "generated/benchmark/candidates"
    export(FILENAME, expit(logits), test, sample, destination)
    output = destination / f"{FILENAME}.csv"
    if output.read_bytes() != (HERE / "submissions" / output.name).read_bytes():
        raise ValueError("Predictions differ from the submitted file 26")
    print(f"Verified {len(test)} predictions in {output}")


if __name__ == "__main__":
    main()
