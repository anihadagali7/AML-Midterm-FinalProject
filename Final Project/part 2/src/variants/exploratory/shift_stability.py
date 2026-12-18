"""Re-split the cohort classifier and check concentration of held-out gains."""

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from variants.exploratory import shift
from variants.exploratory import shift_gate
from common import load, split
from evaluation.score_v1 import controls, run, save
from evaluation.validation import components, loss
from evaluation.splits import GAPS, TIME, folds

SEEDS = [71, 157, 313, 511, 911]
OUT = shift.OUTPUT / "stability"


def trimmed(rows, trial, delta, k):
    keep = ~rows.trial_id.isin(trial.nsmallest(k).index)
    return delta[keep].groupby(rows.phase[keep]).mean().mean()


def main():
    data = load()
    design = shift.raw_design(data["all"]).set_axis(data["all"].ID)
    by_split = {}

    def callback(name, train, rows, frame, old):
        assert set(train.trial_id).isdisjoint(rows.trial_id)
        target = rows.drop_duplicates("trial_id")
        source = train.drop(columns="label").drop_duplicates("trial_id")
        both = pd.concat([source, target], ignore_index=True)
        assert "label" not in both
        n = len(source)
        x = shift.encode(both, n, design)
        detail = pd.factorize(both.phase_detail)[0]
        out = {}
        for seed in SEEDS:
            _, _, _, prob = shift.adapt(x, n, detail, np.ones(n), seed=seed)
            p = rows.trial_id.map(pd.Series(prob, index=target.trial_id)).to_numpy()
            if seed == 71:
                cached = pd.read_csv(shift_gate.OUT / f"{name}.csv")
                assert cached.ID.equals(rows.ID)
                np.testing.assert_allclose(cached.posterior, p, atol=1e-9)
            out[f"seed{seed}"] = old["18"] + 2 * np.maximum(0, 2 * p - 1) * (
                old["24"] - old["18"]
            )
        by_split[name] = pd.DataFrame(
            {"ID": rows.ID, "anchor": old["18"], "local": out["seed71"]}
        )
        return out

    results = run(callback)
    save(OUT, results)
    scores, checks, _, draws = results
    seeds = [f"seed{s}" for s in SEEDS]
    table = scores.loc[seeds].copy()
    table["beats24"] = draws[seeds].lt(draws["24"], axis=0).mean()
    table.to_csv(OUT / "seeds.csv")
    print(table.to_string())

    # Outcome labels enter only after all out-of-sample predictions are frozen.
    focus = []
    for name, (_, rows) in folds(data).items():
        if name not in (*TIME, *GAPS):
            continue
        pred = by_split[name]
        assert pred.ID.equals(rows.ID)
        losses = loss(rows, {"local": pred.local, "anchor": pred.anchor})
        delta = losses.local - losses.anchor
        trial = (
            (delta / rows.groupby("phase").ID.transform("size") / 3)
            .groupby(rows.trial_id)
            .sum()
        )
        np.testing.assert_allclose(trial.sum(), checks.loc["seed71", name], atol=1e-10)

        focus.append(
            {
                "split": name,
                "trials": len(trial),
                "delta": trial.sum(),
                "without_best": trimmed(rows, trial, delta, 1),
                "without_best5": trimmed(rows, trial, delta, 5),
            }
        )
    table = pd.DataFrame(focus)
    print(table.to_string())
    table.to_csv(OUT / "influence.csv", index=False)

    train, rows = split("test", data)
    frame = components("test", rows, "full")
    old = controls(frame, rows)
    variants = callback("test", train, rows, frame, old)
    ref = expit(variants["seed71"])
    for key, v in {**variants, **{k: old[k] for k in ("18", "24")}}.items():
        print(
            key,
            "mean absolute probability change vs seed71",
            np.mean(np.abs(expit(v) - ref)),
            "flips",
            np.sum((v > 0) != (variants["seed71"] > 0)),
        )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
