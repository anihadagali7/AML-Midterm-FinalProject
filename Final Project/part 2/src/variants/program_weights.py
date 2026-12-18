"""Test changes to 07 while retaining the original shared-trial pooling."""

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
from variants.early_blends import score
from scipy.special import expit, logit


def main():
    data = load()
    rows = {s: split(s, data)[1] for s in [*EVAL_SPLITS, "test"]}
    sample = pd.read_csv(DATA / "sample_submission.csv")

    @cache
    def z(c, s):
        return logit(np.clip(preds(c, s, data), 1e-5, 1 - 1e-5))

    def predict(s, program=0.25, neighbor=0.15, text=0.1125, year=0.4, slope=1.0):
        history = (1 - year) * z("program_tree", s) + year * z("program_year", s)
        base = (
            (1 - program - neighbor - text) * z("mid_file13", s)
            + neighbor * z("kt2_nn", s)
            + text * z("knowtext_cb", s)
        )
        return expit(slope * pool_trial_phases(base + program * history, rows[s]))

    variants = {
        "p2_07_program_history": {},
        "p2_12_more_history": dict(program=0.3125, neighbor=0.1875, text=0.0625),
        "p2_13_softer": dict(slope=0.94),
        "p2_14_year_only": dict(year=1.0),
        # Repeat the change from 07 to 12 in logit space. Then vary year weighting only.
        "p2_15_history_step": dict(program=0.375, neighbor=0.225, text=0.0125),
        "p2_16_history_year": dict(program=0.375, neighbor=0.225, text=0.0125, year=0.75),
    }
    results = []
    for name, params in variants.items():
        results.append(score(name, lambda s, params=params: predict(s, **params), rows))
        p = predict("test", **params)
        if not params:
            ref = pd.read_csv(SCORED / f"{name}.csv").set_index("ID")
            np.testing.assert_allclose(p, ref.label.loc[rows["test"].ID], rtol=0, atol=5.1e-11)
            continue
        dest = SAVE_DIR
        export(name, p, rows["test"], sample, dest)
        out = pd.read_csv(dest / f"{name}.csv")
        assert out.ID.equals(sample.ID) and out.label.between(0, 1, inclusive="neither").all()
        assert out.label.groupby(out.ID.str.split("_").str[0]).nunique().max() == 1
    table = pd.DataFrame(results)
    print(table.round(6).to_string(index=False))
    table.to_csv(SAVE_DIR / "PROGRAM_SCORES.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
