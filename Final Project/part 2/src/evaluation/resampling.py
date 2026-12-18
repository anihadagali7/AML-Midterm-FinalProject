"""Illustrate sampling variability with the test design and historical held-out losses."""

import numpy as np
import pandas as pd
from common import PHASES, WINDOWS, load, split
from evaluation.fixed_weights import CANDIDATES, changes
from evaluation.splits import ROOT
from evaluation.validation import components, loss, recipes, signal


def historical(data):
    pieces = []
    for name in WINDOWS:
        tr, ev = split(name, data)
        rows = ev.drop(columns="label")
        frame = components(name, rows, "saved")
        delta = signal(tr, rows)
        for pool in (True, False):
            values = recipes(frame, rows, delta, pool)
            variants = changes(frame, rows, values["15"], pool, delta)
            values.update({key[3:5]: variants[field] for key, field in CANDIDATES.items()})
            losses = loss(ev, values)
            diff = losses.subtract(losses["15"], axis=0)
            pieces.append(
                pd.concat([rows[["phase_detail", "trial_id", "phase"]], diff], axis=1).assign(
                    pool=pool
                )
            )
    return pd.concat(pieces, ignore_index=True)


def simulate(history, test, fraction, reps=3000):
    rng = np.random.default_rng(5785)
    models = list(history.columns[3:-1])
    # A paired trial has one draw and contributes loss to both phases.
    designs = test.groupby("trial_id").agg(
        detail=("phase_detail", "first"), phases=("phase", lambda x: tuple(sorted(x)))
    )
    sizes = designs.groupby(["detail", "phases"]).size()
    groups = []
    for (detail, phases), size in sizes.items():
        subset = history[
            (history.phase_detail == detail) & (history.pool == (len(phases) == 2))
        ]
        views = [
            subset[subset.phase == p].set_index("trial_id").sort_index()[models] for p in phases
        ]
        assert all(v.index.equals(views[0].index) and v.index.is_unique for v in views)
        groups.append((phases, size, [v.to_numpy() for v in views]))
    draws = []
    for _ in range(reps // 100):
        sums = np.zeros((2, 100, 3, len(models)))
        counts = np.zeros((2, 100, 3))
        for phases, size, views in groups:
            ids = rng.integers(len(views[0]), size=(100, size))
            first = rng.random(ids.shape) < fraction
            for ph, losses in zip(phases, views):
                for j, mask in enumerate((first, ~first)):
                    i = PHASES.index(ph)
                    sums[j, :, i] += np.einsum("ij,ijk->ik", mask, losses[ids])
                    counts[j, :, i] += mask.sum(axis=1)
        assert counts.min() > 0
        draws.append((sums / counts[..., None]).mean(axis=2))
    first, second = np.concatenate(draws, axis=1)
    return pd.DataFrame(
        {
            "model": models,
            "first_fraction": fraction,
            "repetitions": reps,
            "first_p025": np.quantile(first, 0.025, axis=0),
            "first_median": np.median(first, axis=0),
            "first_p975": np.quantile(first, 0.975, axis=0),
            "opposite_sign": ((first * second) < 0).mean(axis=0),
        }
    )


if __name__ == "__main__":
    data = load()
    history = historical(data)
    table = pd.concat(
        [simulate(history, data["test"], f) for f in (1 / 3, 0.5)], ignore_index=True
    )
    ROOT.mkdir(parents=True, exist_ok=True)
    table.to_csv(ROOT / "resampling.csv", index=False, float_format="%.8f")
    print(table.round(5).to_string(index=False))
