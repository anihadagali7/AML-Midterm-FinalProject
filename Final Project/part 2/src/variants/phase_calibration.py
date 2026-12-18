"""Reproduce Part 2 submission 07, evaluate follow-ups and write upload CSVs."""

from functools import cache

import numpy as np
import pandas as pd
from common import (
    DATA,
    EVAL_SPLITS,
    SAVE_DIR,
    SCORED,
    export,
    load,
    pool_trial_phases,
    preds,
    split,
)
from variants.early_blends import NEIGHBOR, logit_blend, score
from scipy.special import expit, logit

DEST = SAVE_DIR


def main():
    data = load()
    rows = {s: split(s, data)[1] for s in [*EVAL_SPLITS, "test"]}
    sample = pd.read_csv(DATA / "sample_submission.csv")

    @cache
    def get(c, s):
        return logit(np.clip(preds(c, s, data), 1e-5, 1 - 1e-5))

    @cache
    def program(s, weight=0.25, pool=True):
        base = logit_blend(NEIGHBOR, lambda c: get(c, s))
        tree = 0.6 * get("program_tree", s) + 0.4 * get("program_year", s)
        z = (1 - weight) * base + weight * tree
        return pool_trial_phases(z, rows[s]) if pool else z

    def adjust(s, pool=True):
        mixed = rows[s].phase_detail.eq("phase 2/phase 3").to_numpy()
        return np.where(mixed, program(s, pool=pool) - 0.50, 1.10 * program(s, pool=pool))

    def specialized(s, pool=True, hint=0.0, slope=1.0):
        # Trials spanning phases share outcomes. Use more program history there.
        detail = rows[s].phase_detail
        single = (1 - hint) * program(s, 0.20, pool) + hint * get("hint_lite", s)
        z = np.where(detail.str.contains("/"), program(s, 0.50, pool), single)
        return np.where(detail.eq("phase 2/phase 3"), z - 0.50, slope * z)

    saved = pd.read_csv(SCORED / "p2_07_program_history.csv")
    assert saved.ID.equals(sample.ID)
    expected = pd.Series(expit(program("test")), index=rows["test"].ID).loc[saved.ID]
    np.testing.assert_allclose(expected, saved.label, atol=5.1e-11, rtol=0)
    variants = {
        "p2_07_program_history": lambda s, pool=True: program(s, pool=pool),
        "p2_08_calibrated": adjust,
        "p2_09_mixed_program": specialized,
        "p2_10_single_hint": lambda s, pool=True: specialized(s, pool, hint=0.20),
        "p2_11_combined": lambda s, pool=True: specialized(s, pool, hint=0.20, slope=1.10),
    }
    # Simulate missing companion rows and the test distribution of phase designs.
    # Use only unlabeled test counts. Each phase retains one third of the metric.
    test = rows["test"]
    counts = test.groupby(["phase", "phase_detail", test.trial_id.duplicated(False)]).size()

    def matched_loss(s, fn):
        r = rows[s]
        losses = {}
        for pool in (False, True):
            z = fn(s, pool=pool)
            loss = np.logaddexp(0, z) - r.label * z
            losses[pool] = loss.groupby([r.phase, r.phase_detail]).mean()
        return (
            sum(
                n * losses[paired].loc[ph, detail] / test.phase.eq(ph).sum()
                for (ph, detail, paired), n in counts.items()
            )
            / 3
        )

    results = []
    for name, fn in variants.items():
        results.append(score(name, lambda s, fn=fn: expit(fn(s)), rows))
        results[-1]["test_mix_mean"] = np.mean([matched_loss(s, fn) for s in EVAL_SPLITS])
        if name == "p2_07_program_history":
            continue
        export(name, expit(fn("test")), rows["test"], sample, DEST)
        check = pd.read_csv(DEST / f"{name}.csv")
        assert check.ID.equals(sample.ID) and list(check) == ["ID", "label"]
        assert check.label.between(0, 1, inclusive="neither").all()
        assert check.label.groupby(check.ID.str.split("_").str[0]).nunique().max() == 1
    table = pd.DataFrame(results)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    table.to_csv(SAVE_DIR / "FOLLOWUP_SCORES.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
