"""Use unlabeled cohort membership to adjust HINT-lite's single-phase weight."""

import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from variants.exploratory import shift
from common import DATA, load, split
from evaluation.score_v1 import controls, run, save
from common import export
from evaluation.validation import components

OUT = shift.OUTPUT / "gate"


def fit_gate(train, rows, design):
    assert "label" not in rows and "label" not in train
    assert set(train.trial_id).isdisjoint(rows.trial_id)
    train = train.drop_duplicates("trial_id")
    target = rows.drop_duplicates("trial_id")
    n = len(train)
    both = pd.concat([train, target], ignore_index=True)
    detail = pd.factorize(both.phase_detail)[0]
    x = shift.encode(both, n, design)
    _, auc, _, prob = shift.adapt(x, n, detail, np.ones(n))
    chance_adjusted = max(0.0, 2 * auc - 1)
    p = rows.trial_id.map(pd.Series(prob, index=target.trial_id)).to_numpy()
    return pd.DataFrame({"ID": rows.ID, "posterior": p, "strength": chance_adjusted})


def candidates(rows, pred, old):
    assert pred.ID.equals(rows.ID)
    assert pred[["posterior", "strength"]].apply(lambda c: c.between(0, 1).all()).all()
    # HINT-lite gets 10% on ordinary rows, up to 30% on shifted single-phase rows.
    strength = pred.strength.to_numpy()
    surprise = np.maximum(0.0, 2 * pred.posterior.to_numpy() - 1)
    single = ~rows.phase_detail.str.contains("/").to_numpy()
    increment = 2 * (old["24"] - old["18"])
    weights = {
        "shift_local": surprise,
        "shift_flat": surprise[single].mean(),
        "shift_batch": strength,
        "fixed30": 1.0,
    }
    out = {name: old["18"] + v * increment for name, v in weights.items()}
    np.testing.assert_allclose(out["shift_local"][~single], old["18"][~single], atol=1e-11)
    for v in out.values():
        assert pd.Series(v).groupby(rows.trial_id.to_numpy()).nunique().max() == 1
    return out


def main(replay):
    OUT.mkdir(parents=True, exist_ok=True)
    diagnostics = []
    if not replay:
        rows = load()["all"]
        design = shift.raw_design(rows).set_axis(rows.ID)

    def callback(name, train, rows, frame, old):
        path = OUT / f"{name}.csv"
        if not replay:
            fit_gate(train.drop(columns="label"), rows, design).to_csv(path, index=False)
        pred = pd.read_csv(path)
        p = pred.posterior[~rows.phase_detail.str.contains("/")]
        w = 0.1 + 0.2 * np.maximum(0, 2 * p - 1)
        diagnostics.append(
            {
                "split": name,
                "batch": 0.1 + 0.2 * pred.strength.iloc[0],
                "local_mean": w.mean(),
                "local_p90": w.quantile(0.9),
            }
        )
        print(name, diagnostics[-1], flush=True)
        return candidates(rows, pred, old)

    results = run(callback)
    save(OUT, results)
    table, _, _, draws = results
    draws.to_csv(OUT / "draws.csv", index=False)
    print(table.to_string())
    contrasts = []
    for key in ("shift_local", "shift_flat", "shift_batch", "fixed30"):
        for ref in ["18", "24", "shift_flat"]:
            d = draws[key] - draws[ref]
            contrasts.append(
                {
                    "model": key,
                    "reference": ref,
                    "score": table.score[key] - table.score[ref],
                    "lower": d.quantile(0.025),
                    "upper": d.quantile(0.975),
                    "beats": (d < 0).mean(),
                }
            )
    pd.DataFrame(contrasts).to_csv(OUT / "paired.csv", index=False)
    train, rows = split("test", load())
    frame = components("test", rows, "full")
    old = controls(frame, rows)
    test = callback("test", train, rows, frame, old)
    pd.DataFrame(diagnostics).to_csv(OUT / "weights.csv", index=False)
    sample = pd.read_csv(DATA / "sample_submission.csv")
    export("shift_local", expit(test["shift_local"]), rows, sample, OUT)
    saved = pd.read_csv(OUT / "shift_local.csv")
    assert saved.ID.equals(sample.ID)
    saved_p = rows.ID.map(saved.set_index("ID").label)
    assert saved_p.groupby(rows.trial_id).nunique().max() == 1
    np.testing.assert_allclose(saved_p, expit(test["shift_local"]), atol=5.1e-11, rtol=0)
    for key, v in test.items():
        print(key, [np.mean(abs(expit(v) - expit(old[r]))) for r in ("18", "24")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    with threadpool_limits(limits=2):
        main(parser.parse_args().replay)
