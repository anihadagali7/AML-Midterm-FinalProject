"""Retrospective attribution on the four original Final splits, with fixed weights."""

from itertools import permutations

import numpy as np
import pandas as pd
from common import (
    EVAL_SPLITS,
    HERE,
    WINDOWS,
    load,
    phase_logloss,
    pool_trial_phases,
    split,
)
from evaluation.validation import components, recipes
from variants.early_blends import BASELINE_MIDTERM_WEIGHT
from scipy.special import expit, logit

DEST = HERE / "generated/final"


def decompose(frame, ev):
    """Attribute the change from file 01 to file 07 across all 24 feature orders."""
    z = logit(frame.clip(1e-5, 1 - 1e-5))
    mid, text, neighbor = (z[k].to_numpy() for k in ("mid_file13", "knowtext_cb", "kt2_nn"))
    w = BASELINE_MIDTERM_WEIGHT

    def model(active):
        m = 0.65 if "weights" in active else w
        base = m * mid + (1 - m) * text
        if "neighbors" in active:
            base += 0.20 * (neighbor - text)
        if "program" in active:
            prefix = "program_control" if "remove_history" in active else "program"
            tree = 0.6 * z[prefix + "_tree"] + 0.4 * z[prefix + "_year"]
            base = 0.75 * base + 0.25 * tree.to_numpy()
        return pool_trial_phases(base, ev) if "pooling" in active else base

    keys = ("weights", "neighbors", "pooling", "program")
    known = recipes(frame, ev, 0)
    np.testing.assert_allclose(model(()), known["01"], atol=1e-12)
    np.testing.assert_allclose(model(keys), known["07"], atol=1e-12)
    path = {
        "Ani_recency": z.mid_ani_stack,
        "Mid10": z.mid_file10,
        "Mid13": mid,
        "01": model(()),
        "01_reweighted": model(keys[:1]),
        "02": model(keys[:2]),
        "05": model(keys[:3]),
        "07_without_history": model((*keys, "remove_history")),
        "07": model(keys),
        "07_without_pooling": model(("weights", "neighbors", "program")),
        "15": known["15"],
        "18": np.where(
            ev.phase_detail.str.contains("/"),
            known["15"],
            0.9 * known["15"] + 0.1 * z.hint_lite,
        ),
    }
    metrics = {k: phase_logloss(ev, expit(np.asarray(value))) for k, value in path.items()}

    # Average the change on insertion over all orders so interactions are shared.
    effects = {k: [] for k in keys}
    for order in permutations(keys):
        previous = metrics["01"]
        for j, k in enumerate(order):
            value = phase_logloss(ev, expit(model(order[: j + 1])))
            effects[k].append(value - previous)
            previous = value
    effects_mean = {k: np.mean(v) for k, v in effects.items()}
    np.testing.assert_allclose(sum(effects_mean.values()), metrics["07"] - metrics["01"])

    return metrics, effects_mean


def audit():
    data = load()
    result, attributions = {}, {}
    for name in EVAL_SPLITS:
        _, ev = split(name, data)
        frame = components(name, ev, "saved")
        result[name], attributions[name] = decompose(frame, ev)

    DEST.mkdir(parents=True, exist_ok=True)
    for key, rows in [("ladder", result), ("attribution", attributions)]:
        frame = pd.DataFrame(rows)
        frame["forward"] = frame[list(WINDOWS)].mean(axis=1)
        print(frame.round(7).to_string())
        frame.to_csv(DEST / f"{key}.csv", float_format="%.10f")


if __name__ == "__main__":
    audit()
