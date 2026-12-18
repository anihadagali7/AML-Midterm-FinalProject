"""Compare the five December 16 uploads with file 15."""

import argparse

import numpy as np
from scipy.special import logit

from common import EVAL_SPLITS, load, split
from submission_sprint import pool_trial_phases
from validation import (
    components,
    loss,
    recipes,
    report,
    signal,
)
from validation_splits import ALL, ROOT, folds


def changes(frame, ev, ref, pooled, delta):
    # File 11 changed weights, confidence, and calibration at once. Isolate them.
    mixed = ev.phase_detail.str.contains("/").to_numpy()
    late = ev.phase_detail.eq("phase 2/phase 3").to_numpy()

    def z(key):
        return logit(frame[key].clip(1e-5, 1 - 1e-5).to_numpy())

    def pool(x):
        return pool_trial_phases(x, ev) if pooled else x

    more_year = ref + 0.35 * 0.375 * pool(z("program_year") - z("program_tree"))
    neural = z("hint_lite")
    return {
        "reference": ref,
        "late_half": ref - 0.25 * late,
        "confidence_single": np.where(mixed, ref, 1.05 * ref),
        "criteria": ref + delta,
        "without_pooling_control": z("mid_file13"),
        "hint_single": np.where(mixed, ref, 0.9 * ref + 0.1 * neural),
        "hint_20": np.where(mixed, ref, 0.8 * ref + 0.2 * neural),
        "hint_year": np.where(mixed, more_year, 0.9 * more_year + 0.1 * neural),
    }


def run(mode, bootstrap):
    data = load()
    pairs = folds(data)
    records = {}
    for name in EVAL_SPLITS if mode == "saved" else ALL:
        tr, ev = split(name, data) if mode == "saved" else pairs[name]
        assert set(tr.trial_id).isdisjoint(ev.trial_id)
        rows = ev.drop(columns="label")
        frame = components(name, ev, mode)
        raw = recipes(frame, rows, 0, False)["15"]
        delta = signal(tr, rows)
        pooled = changes(frame, rows, pool_trial_phases(raw, rows), True, delta)
        alone = changes(frame, rows, raw, False, delta)
        records[name] = ev, loss(ev, pooled), loss(ev, alone)
    return report(records, data["test"], ROOT / ("directions_" + mode), "reference", bootstrap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["saved", "full", "refit"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(args.mode, not args.quick)
