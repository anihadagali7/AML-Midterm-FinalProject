"""Hyperparameter scan for the knowledge+text CatBoost (single seed), on all four evaluation splits.

Features are built once per split. Writes tuning/catboost_scan.csv (one row per config) for a
performance-vs-hyperparameter figure. Note: configs are compared on the same splits later used for
blend selection, so the chosen config's LOSO blend score is mildly optimistic.
"""
import itertools
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from common import EVAL_SPLITS, HERE, load, phase_logloss, split
from features import pca_blocks, recency, tabular

GRID = dict(depth=[4, 6, 8], iterations=[400, 800, 1500], l2_leaf_reg=[3, 10], learning_rate=[0.03])

d = load()
pcas = pca_blocks(d["all"].ID)
data = {}
for s in EVAL_SPLITS:
    tr, ev = split(s, d)
    xtr, xev = tabular(tr, ev, d["all"], pcas=pcas)
    data[s] = (xtr, tr.label.to_numpy(), recency(tr), xev, ev)

rows = []
for depth, iters, l2, lr in itertools.product(*GRID.values()):
    r = dict(depth=depth, iterations=iters, l2_leaf_reg=l2, learning_rate=lr)
    for s, (xtr, y, w, xev, ev) in data.items():
        m = CatBoostClassifier(iterations=iters, depth=depth, learning_rate=lr, l2_leaf_reg=l2, random_seed=0,
                               verbose=False, allow_writing_files=False, thread_count=4)
        r[s] = phase_logloss(ev, m.fit(xtr, y, sample_weight=w).predict_proba(xev)[:, 1])
    r["window_mean"] = np.mean([r[s] for s in EVAL_SPLITS if s != "official"])
    r["all_mean"] = np.mean([r[s] for s in EVAL_SPLITS])
    rows.append(r)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

(HERE / "tuning").mkdir(exist_ok=True)
pd.DataFrame(rows).sort_values("all_mean").to_csv(HERE / "tuning" / "catboost_scan.csv", index=False)
