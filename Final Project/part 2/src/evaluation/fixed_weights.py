"""Compare the five December 16 uploads with file 15."""

import argparse
import hashlib

import numpy as np
import pandas as pd
from common import DATA, EVAL_SPLITS, export, load, pool_trial_phases, split
from evaluation.splits import ALL, ROOT, folds
from evaluation.validation import (
    components,
    loss,
    recipes,
    report,
    signal,
    validate_test,
)
from scipy.special import expit, logit

CANDIDATES = {
    "p2_18_hint_single": "hint_single",
    "p2_19_mixed_23": "late_half",
    "p2_20_confidence_single": "confidence_single",
    "p2_23_hint_year": "hint_year",
    "p2_24_hint_twenty": "hint_20",
}


def export_candidates():
    """Regenerate files 18 through 24 and audit ID order, bounds and changed rows."""
    data = load()
    ref = validate_test(data)["15"]
    _, ev = split("test", data)
    frame = components("test", ev, "saved")
    values = changes(frame, ev, ref, True, 0)
    sample = pd.read_csv(DATA / "sample_submission.csv")
    dest = ROOT / "candidates"
    summary = []
    for name, key in CANDIDATES.items():
        export(name, expit(values[key]), ev, sample, dest)
        path = dest / f"{name}.csv"
        saved = pd.read_csv(path)
        assert list(saved) == ["ID", "label"] and saved.ID.equals(sample.ID)
        assert saved.label.between(0, 1, inclusive="neither").all()
        p = saved.set_index("ID").label.loc[ev.ID].to_numpy()
        assert pd.Series(p).groupby(ev.trial_id).nunique().max() == 1
        np.testing.assert_allclose(p, expit(values[key]), atol=5.1e-11, rtol=0)
        diff = np.abs(expit(ref) - p)
        summary.append(
            {
                "candidate": name,
                "changed": int((diff > 1e-9).sum()),
                "mean_abs": diff.mean(),
                "maximum": diff.max(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    result = pd.DataFrame(summary)
    result.to_csv(ROOT / "candidate_audit.csv", index=False)
    print(result.to_string(index=False))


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
