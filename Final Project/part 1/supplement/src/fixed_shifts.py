"""Exploratory post-processing only. Keep the assignment's raw HINT file intact."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

PART1 = Path(__file__).resolve().parents[2]
OUT = PART1 / "generated" / "fixed_shifts"
DATA = PART1.parent / "data"
SOURCE = PART1 / "hint_part1_submission.csv"


def export(name, p, original, raw):
    assert np.isfinite(p).all() and ((0 < p) & (p < 1)).all()
    changed = p != raw
    out = original.copy()
    out.loc[changed, "label"] = [str(v) for v in p[changed]]
    path = OUT / (name + ".csv")
    out.to_csv(path, index=False)
    check = pd.read_csv(path, float_precision="round_trip")
    assert check.ID.equals(original.ID)
    np.testing.assert_array_equal(check.label.to_numpy(), p)
    print(path.name, changed.sum(), "changed", hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert (
        hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        == "6c476ab27b3ecd09b5834ea229df8687e9ee262f48f80fdd5d5abb6f78dc6d7b"
    )
    original = pd.read_csv(SOURCE, dtype=str)
    sample = pd.read_csv(DATA / "sample_submission.csv")
    assert list(original) == list(sample) == ["ID", "label"]
    assert len(original) == 1500 and original.ID.is_unique and original.ID.equals(sample.ID)
    test = pd.read_csv(DATA / "outcome_test.csv").set_index("ID").loc[original.ID].reset_index()
    assert test.phase.value_counts().sort_index().to_dict() == {"I": 500, "II": 500, "III": 500}
    assert np.array_equal(test.ID.str.split("_").str[-1], test.phase)
    raw = original.label.map(float).to_numpy()
    train = pd.read_csv(DATA / "outcome_train.csv")
    assert train.groupby("trial_id").label.nunique().max() == 1
    print(train.groupby("phase_detail").label.agg(["mean", "size"]))

    # Fixed, approximate log-odds gap between 0.50 and 0.60.
    # Do not apply the Phase I correction to early-phase or combined trials.
    single = test.phase_detail.eq("phase 1").to_numpy()
    first = raw.copy()
    first[single] = expit(logit(raw[single]) + 0.40)
    assert single.sum() == 340 and np.all(test.phase[single] == "I")
    export("hint_01_phase1", first, original, raw)

    # Retain the first correction. Treat two rows of one trial as a single
    # outcome. Average probabilities, then damp excess optimism for II/III.
    pairs = test.trial_id.duplicated(keep=False).to_numpy()
    assert pairs.sum() == 116 and test.trial_id[pairs].nunique() == 58
    assert test.groupby("trial_id").phase_detail.nunique().max() == 1
    assert not (single & pairs).any()
    second = first.copy()
    means = pd.Series(first).groupby(test.trial_id).transform("mean").to_numpy()
    second[pairs] = means[pairs]
    mixed = test.phase_detail.eq("phase 2/phase 3").to_numpy()
    second[mixed] = expit(logit(second[mixed]) - 0.50)
    assert pd.Series(second).groupby(test.trial_id).nunique().max() == 1
    export("hint_02_phase1_and_mixed", second, original, raw)
    print(
        pd.DataFrame(dict(raw=raw, first=first, second=second))
        .groupby(test.phase_detail)
        .mean()
    )


if __name__ == "__main__":
    main()
