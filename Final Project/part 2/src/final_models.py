"""Replay submissions 26–28 and their restored held-out tests without fitted models."""

from functools import cache
from hashlib import sha256

import numpy as np
import pandas as pd
from scipy.special import expit

from common import DATA, HERE, load, split
from companion_refit import swap_phase
from knowledge import entity_keys
from score_v1 import controls, evaluate, save
from submission_sprint import export, pool_trial_phases
from validation import components, loss, recipes, report
from validation_pack import check
from validation_splits import ROOT, folds

FILES = {"26": "p2_26_adaptive_history", "27": "p2_27_distribution_shift", "28": "p2_28_phase_companion"}


@cache
def programs():
    rows = load()["all"].drop_duplicates("trial_id")
    out = {}
    for trial, row in zip(rows.trial_id, entity_keys(rows)):
        drugs = {d for d in row["drug"] | row["matched_drug"] if "placebo" not in d and d != "control"}
        out[trial] = {(d, i) for d in drugs for i in row["disease"] | row["icd3"]}
    return out


def predict(name, train, rows, saved):
    assert "label" not in rows and set(train.trial_id).isdisjoint(rows.trial_id)
    assert saved[name + "_order"].item() == sha256("\n".join(rows.ID).encode()).hexdigest()
    history, posterior = saved[name]
    assert np.isfinite(history).all() and np.all((posterior >= 0) & (posterior <= 1))
    frame = components(name, rows, "full")
    old = controls(frame, rows)
    p = programs()
    seen = set().union(*(p[t] for t in train.trial_id.unique()))
    novel = np.array([seen.isdisjoint(p[t]) for t in rows.trial_id])
    mixed = rows.phase_detail.str.contains("/").to_numpy()
    base = np.where(novel, old["24"], old["18"])
    z26 = 0.95 * base + 0.05 * history
    z27 = old["18"] + 2 * np.maximum(0, 2 * posterior - 1) * (old["24"] - old["18"])
    raw = recipes(frame, rows, 0, pool=False)["15"]
    alone26 = np.where(mixed, 0.95 * raw + 0.05 * history, z26)
    np.testing.assert_allclose(pool_trial_phases(alone26, rows), z26, rtol=0, atol=1e-12)
    missing = mixed & ~rows.trial_id.duplicated(False).to_numpy()
    z28 = z26.copy()
    if name == "test":
        assert missing.sum() == len(saved["companion"]) == 140
        other = swap_phase(rows.loc[missing])
        both = pd.concat([rows, other], ignore_index=True)
        pooled = pool_trial_phases(np.r_[raw, saved["companion"]], both)[: len(rows)]
        z28[missing] += 0.95 * (pooled[missing] - raw[missing])
        assert np.array_equal(z26 != z28, missing)
    else:
        assert not missing.any()
    values = {"26": z26, "27": z27, "28": z28}
    for z in values.values():
        assert pd.Series(z).groupby(rows.trial_id.to_numpy()).nunique().max() == 1
    # Matched scores simulate hiding one phase of each complete historical pair.
    alone = {"26": alone26, "27": np.where(mixed, raw, z27), "28": z28}
    return old, values, alone


def main():
    check()
    data = load()
    records, rule = {}, {}
    with np.load(HERE / "predictions/final.npz") as saved:
        for name, (train, ev) in folds(data).items():
            old, values, alone = predict(name, train, ev.drop(columns="label"), saved)
            records[name] = (ev, loss(ev, values), loss(ev, alone))
            rule[name] = pd.concat([ev[["ID", "trial_id", "phase"]], loss(ev, {**old, **values})], axis=1)
        train, test = split("test", data)
        _, values, _ = predict("test", train, test, saved)
    dest = ROOT / "candidates"
    sample = pd.read_csv(DATA / "sample_submission.csv")
    for key, filename in FILES.items():
        export(filename, expit(values[key]), test, sample, dest)
        path = filename + ".csv"
        if (dest / path).read_bytes() != (HERE / "submissions" / path).read_bytes():
            raise ValueError(f"Replay differs from submission {key}")

    report(records, test, ROOT / "final", "26", bootstrap=False)
    result = evaluate(rule)
    save(ROOT / "score_v1", result)
    print(result[0].round(7).to_string())
    draws = result[-1]
    print("Fraction beating 24", (draws["26"] < draws["24"]).mean())
    print("Fraction beating 26", (draws["27"] < draws["26"]).mean())


if __name__ == "__main__":
    main()
