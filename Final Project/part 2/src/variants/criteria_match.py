"""Add a smoothed outcome signal from trials sharing uncommon eligibility lines with 15."""

import re
from collections import defaultdict
from functools import cache

import numpy as np
import pandas as pd
from common import (
    DATA,
    EVAL_SPLITS,
    SAVE_DIR,
    SCORED,
    WINDOWS,
    export,
    load,
    phase_logloss,
    pool_trial_phases,
    preds,
    split,
)
from scipy.special import expit, logit


@cache
def lines(criteria):
    return {
        re.sub("[^a-z]+", " ", line.lower()).strip()
        for line in str(criteria).splitlines()
        if len(line.strip()) >= 35
    }


def signal(train, rows):
    ref = train.drop_duplicates("trial_id")
    assert not set(ref.trial_id).intersection(rows.trial_id)
    matches = defaultdict(list)
    for i, text in enumerate(ref.criteria):
        for line in sorted(lines(text)):
            matches[line].append(i)
    y = ref.label.to_numpy()
    result = []
    for text in rows.criteria:
        total = 0.0
        support = 0.0
        for line in sorted(lines(text)):
            ids = matches.get(line, [])
            if 0 < len(ids) <= 30:
                weight = len(ids) ** -0.5
                total += weight * (y[ids] - 0.55).sum()
                support += weight * len(ids)
        result.append(0.4 * total / (2 + support))
    return np.array(result)


def main():
    data = load()
    weights = dict(
        mid_file13=0.3875,
        kt2_nn=0.225,
        knowtext_cb=0.0125,
        program_tree=0.225,
        program_year=0.15,
    )
    dest = SAVE_DIR
    results = []
    for s in [*EVAL_SPLITS, "test"]:
        train, rows = split(s, data)
        z = sum(
            w * logit(np.clip(preds(c, s, data), 1e-5, 1 - 1e-5)) for c, w in weights.items()
        )
        z = pool_trial_phases(z, rows)
        delta = signal(train, rows)
        p = expit(z + delta)
        if s != "test":
            results.append([phase_logloss(rows, expit(z)), phase_logloss(rows, p)])
            print(s, results[-1])
            continue
        old = pd.read_csv(SCORED / "p2_15_history_step.csv").set_index("ID").label.loc[rows.ID]
        np.testing.assert_allclose(expit(z), old, atol=5.1e-11, rtol=0)
        sample = pd.read_csv(DATA / "sample_submission.csv")
        name = "p2_17_criteria_match"
        export(name, p, rows, sample, dest)
        check = pd.read_csv(dest / f"{name}.csv")
        assert (
            check.ID.equals(sample.ID) and check.label.between(0, 1, inclusive="neither").all()
        )
        assert check.label.groupby(check.ID.str.split("_").str[0]).nunique().max() == 1
        print(
            "changed",
            np.count_nonzero(delta),
            "mean absolute change",
            np.mean(abs(p - expit(z))),
        )
    table = pd.DataFrame(
        results, index=EVAL_SPLITS, columns=["p2_15_history_step", "p2_17_criteria_match"]
    ).T
    table["window_mean"] = table[list(WINDOWS)].mean(axis=1)
    table["all_mean"] = table[EVAL_SPLITS].mean(axis=1)
    table.rename_axis("variant").to_csv(dest / "CRITERIA_SCORES.csv", float_format="%.8f")
    print(table.round(6).to_string())


if __name__ == "__main__":
    main()
