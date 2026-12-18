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
from models.features import pca_blocks, recency, tabular

GRID = dict(
    depth=[4, 6, 8], iterations=[400, 800, 1500], l2_leaf_reg=[3, 10], learning_rate=[0.03]
)


def prepare_splits():
    """Reuse identical feature matrices for each configuration in the grid."""
    data = load()
    projections = pca_blocks(data["all"].ID)
    prepared = {}
    for name in EVAL_SPLITS:
        train, held = split(name, data)
        x_train, x_held = tabular(train, held, data["all"], pcas=projections)
        prepared[name] = (x_train, train.label.to_numpy(), recency(train), x_held, held)
    return prepared


def evaluate(config, splits):
    """Keep the seed fixed and report both forward-only and four-split means."""
    results = config.copy()
    for name, (x_train, labels, weights, x_held, held) in splits.items():
        model = CatBoostClassifier(
            **config, random_seed=0, verbose=False, allow_writing_files=False, thread_count=4
        )
        model.fit(x_train, labels, sample_weight=weights)
        results[name] = phase_logloss(held, model.predict_proba(x_held)[:, 1])

    results["window_mean"] = np.mean([results[key] for key in EVAL_SPLITS if key != "official"])
    results["all_mean"] = np.mean([results[key] for key in EVAL_SPLITS])
    return results


def main():
    splits = prepare_splits()
    rows = []
    for values in itertools.product(*GRID.values()):
        config = dict(zip(GRID, values, strict=True))
        result = evaluate(config, splits)
        rows.append(result)
        print({k: round(v, 4) for k, v in result.items()}, flush=True)

    output = HERE / "tuning"
    output.mkdir(exist_ok=True)
    pd.DataFrame(rows).sort_values("all_mean").to_csv(output / "catboost_scan.csv", index=False)


if __name__ == "__main__":
    main()
