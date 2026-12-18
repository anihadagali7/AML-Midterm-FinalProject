"""File 13 refit. Compute only the two stacks used in the submission."""

import time

import numpy as np
import pandas as pd
from common import load
from evaluation.splits import CV, GAPS, ROOT, TIME, folds
from models.m00_midterm_control import AniFeatures, LegacySubmissions
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

# m00 initializes the archived Midterm module path.
# isort: off
from ani_models import BASES, fit_base, predict_base, subset
from extension_neighbors import neighbor_predictions, x_meta
from improvement_models import recency_weights
# isort: on


def file13(train, ev, space, index, features):
    """Reuse the published label-free matrices across splits and recency settings."""
    ids = index.get_indexer(pd.concat([train.ID, ev.ID]))
    assert min(ids) >= 0
    n = len(train)
    weights = [recency_weights(train, tau, space.year_median) for tau in (3.0, 2.0)]
    bank = np.zeros((2, len(ids), len(BASES)))
    neighbors = np.zeros((len(ids), 8))
    inner = list(GroupKFold(5).split(train, groups=train.trial_id))
    for a, b in inner + [(np.arange(n), np.arange(n, len(ids)))]:
        tr = train.iloc[a]
        held = ev if b[0] >= n else train.iloc[b]
        assert set(tr.trial_id).isdisjoint(held.trial_id)
        fa, fb = subset(features, ids[a]), subset(features, ids[b])
        for j, (name, blocks, c) in enumerate(BASES):
            for k, w in enumerate(weights):
                if k == 1 and name == "criteria kNN":
                    bank[1, b, j] = bank[0, b, j]
                    continue
                model = fit_base(name, blocks, c, fa, tr, w[a])
                bank[k, b, j] = predict_base(name, blocks, model, fb, held)
        neighbors[b] = neighbor_predictions(fa, fb, tr, held)
        del fa, fb

    def sides(x):
        return {"oof": x[:n], "eval": x[n:]}

    old = {
        "bank": {"recent": sides(bank[0])},
        "year_median": space.year_median,
        "year_cap": train.start_year.max() + 2,
    }
    extra = {"fast": {"fast2": sides(bank[1])}, "neighbors": sides(neighbors)}
    outputs = []
    for k, key in enumerate(("recent", "fast2")):
        recipe = {"bank": key, "trend": False, "neighbors": bool(k)}
        x = x_meta(old, extra, train, "oof", recipe)
        test = x_meta(old, extra, ev, "eval", recipe)
        meta = LogisticRegression(C=(1.0, 0.3)[k], max_iter=3000).fit(
            x, train.label, sample_weight=weights[k]
        )
        outputs.append(meta.predict_proba(test)[:, 1])
    print("Stacks complete", time.ctime(), flush=True)
    legacy = LegacySubmissions().fit(train).predict(ev)["01_balanced_ensemble"]
    return np.clip(0.7 * np.mean(outputs, axis=0) + 0.3 * legacy, 0.001, 0.999)


def main():
    data = load()
    pairs = folds(data)
    rows = data["all"]
    dest = ROOT / "mid"
    dest.mkdir(parents=True, exist_ok=True)
    space = AniFeatures().fit(rows)
    features = space.transform(rows)
    for name in [*GAPS, *CV, *TIME]:
        path = dest / (name + ".csv")
        if path.exists():
            continue
        tr, ev = pairs[name]
        print("Starting", name, time.ctime(), flush=True)
        p = file13(tr, ev.drop(columns="label"), space, pd.Index(rows.ID), features)
        tmp = path.with_suffix(".tmp")
        pd.DataFrame({"ID": ev.ID, "mid_file13": p}).to_csv(tmp, index=False)
        tmp.replace(path)
        print("Saved", name, time.ctime(), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
