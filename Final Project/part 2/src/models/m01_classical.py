"""Measure the effect of biomedical text and historical success rates.

The two logistic regressions use text or historical rates. Comparing the
CatBoost models know_cb and knowtext_cb isolates the contribution of text
projections and counts while keeping the historical features.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
from catboost import CatBoostClassifier
from common import run
from models.features import embeddings, pca_blocks, phase_onehot, recency, tabular
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def emb_matrix(df):
    blocks, counts = embeddings(df.ID)
    return np.hstack(
        [blocks[k] for k in ("inclusion", "exclusion", "disease", "drug")] + [counts]
    )


def catboost(xtr, y, w, xev, seed=0):
    m = CatBoostClassifier(
        iterations=800,
        depth=6,
        learning_rate=0.03,
        l2_leaf_reg=6,
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
    )
    return m.fit(xtr, y, sample_weight=w).predict_proba(xev)[:, 1]


def fit_predict(train, ev, all_rows):
    y, w = train.label.to_numpy(), recency(train)
    out = {}

    scaler = StandardScaler().fit(
        emb_matrix(all_rows)
    )  # label-free scaling on all supplied rows
    xtr = np.hstack([scaler.transform(emb_matrix(train)), 3 * phase_onehot(train)])
    xev = np.hstack([scaler.transform(emb_matrix(ev)), 3 * phase_onehot(ev)])
    out["emb_lr"] = (
        LogisticRegression(C=3e-4, max_iter=3000)
        .fit(xtr, y, sample_weight=w)
        .predict_proba(xev)[:, 1]
    )

    ktr, kev = tabular(train, ev, all_rows, use_text=False)
    ks = StandardScaler().fit(ktr)
    out["know_lr"] = (
        LogisticRegression(C=0.03, max_iter=3000)
        .fit(ks.transform(ktr), y, sample_weight=w)
        .predict_proba(ks.transform(kev))[:, 1]
    )
    out["know_cb"] = catboost(ktr, y, w, kev)

    ttr, tev = tabular(train, ev, all_rows, pcas=pca_blocks(all_rows.ID))
    out["knowtext_cb"] = np.mean([catboost(ttr, y, w, tev, seed=s) for s in range(3)], axis=0)
    return out


if __name__ == "__main__":
    run("classical", fit_predict)
