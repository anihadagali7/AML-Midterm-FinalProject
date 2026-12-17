"""Check changes to file 15 and run a separate screen without PubMedBERT."""

import argparse

import numpy as np
from scipy.special import expit, logit

from common import EVAL_SPLITS, load, split
from submission_sprint import pool_trial_phases
from validation import (
    archived,
    components,
    loss,
    read,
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

    program = pool(0.6 * z("program_tree") + 0.4 * z("program_year"))
    out = {
        "reference": ref,
        "confidence": 1.1 * ref,
        "late_phase": ref - 0.50 * late,
        "confidence_single": np.where(mixed, ref, 1.05 * ref),
        "late_half": ref - 0.25 * late,
        "more_year": ref + (0.75 - 0.4) * 0.375 * pool(z("program_year") - z("program_tree")),
        "criteria": ref + delta,
        "more_history_mixed": np.where(mixed, 0.8 * ref + 0.2 * program, ref),
        "without_pooling_control": z("mid_file13"),
        "pooled_control": pool(z("mid_file13")),
    }
    out["year_soft"] = np.where(mixed, out["more_year"], 0.95 * out["more_year"])
    if "hint_lite" in frame:
        out["hint_single"] = np.where(mixed, ref, 0.9 * ref + 0.1 * z("hint_lite"))
        out["hint_and_mixed"] = out["hint_single"] - 0.25 * late
        out["hint_and_confidence"] = np.where(mixed, ref, 1.05 * out["hint_single"])
        # Round two keeps all 18 predictions as the comparison point.
        out["hint_20"] = np.where(mixed, ref, 0.8 * ref + 0.2 * z("hint_lite"))
        # Post-batch diagnostic, chosen after inspecting the phase breakdown.
        out["hint_phase_i"] = np.where(ev.phase.eq("I").to_numpy(), out["hint_20"], out["hint_single"])
        out["hint_year"] = np.where(mixed, out["more_year"], 0.9 * out["more_year"] + 0.1 * z("hint_lite"))
        out["year_soft"] = np.where(mixed, out["hint_year"], 0.95 * out["hint_year"])
        out["hint_prob"] = np.where(mixed, ref, logit(0.9 * expit(ref) + 0.1 * expit(z("hint_lite"))))
        out["hint_mixed"] = np.where(mixed, 0.9 * ref + 0.1 * pool(z("hint_lite")), out["hint_single"])
        out["hint_soft"] = np.where(mixed, ref, 0.95 * out["hint_single"])
        out["more_neighbors"] = ref + 0.1 * pool(z("kt2_nn") - z("mid_file13"))
        out["more_program"] = ref + 0.1 * (program - pool(z("mid_file13")))
    return out


def run(mode, bootstrap):
    data = load()
    pairs = folds(data)
    records = {}
    for name in EVAL_SPLITS if mode == "saved" else ALL:
        tr, ev = split(name, data) if mode == "saved" else pairs[name]
        assert set(tr.trial_id).isdisjoint(ev.trial_id)
        rows = ev.drop(columns="label")
        if mode in ("strict", "published"):
            # Use the archived Midterm OOF probabilities + Final program refit.
            # This tests mechanisms, not the submitted blend scores.
            if name == "official":
                frame = components(name, ev, "saved")[["program_year", "program_tree"]].copy()
            else:
                frame = read(ROOT / "program" / f"{name}.csv", ev)
            frame["mid_file13"] = archived(name, mode, ev)
            raw = logit(frame.clip(1e-5, 1 - 1e-5).to_numpy()) @ np.array(
                [{"program_tree": 0.225, "program_year": 0.15, "mid_file13": 0.625}[k] for k in frame]
            )
        else:
            frame = components(name, ev, mode)
            raw = recipes(frame, rows, 0, False)["15"]
        delta = signal(tr, rows)
        pooled = changes(frame, rows, pool_trial_phases(raw, rows), True, delta)
        alone = changes(frame, rows, raw, False, delta)
        records[name] = ev, loss(ev, pooled), loss(ev, alone)
    return report(records, data["test"], ROOT / ("directions_" + mode), "reference", bootstrap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["saved", "strict", "published", "full", "refit"])
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(args.mode, not args.quick)
