"""Train fresh complementary experts inside each restored split for neural stacking."""

import os

for variable in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[variable] = "2"

import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from common import HERE, load, split
from models.features import phase_onehot, recency
from models.knowledge import entity_keys
from models.m05_protocol_stack import design_features, protocol_blocks
from evaluation.splits import folds

ROOT = HERE / "generated" / "neural_stacking"
EXPERTS = ["text", "entities", "embedding", "tree"]


def features(rows):
    """As in the published reference, global transforms use unlabeled covariates only."""
    assert "label" not in rows and rows.ID.is_unique
    keys = entity_keys(rows)
    design = design_features(rows, *protocol_blocks(rows), keys).drop(columns="year")
    topics = [
        " ".join(f"{k}_{v.replace(' ', '_')}" for k in sorted(e) for v in sorted(e[k]))
        for e in keys
    ]
    phase = phase_onehot(rows)
    mixed = rows.phase_detail.str.contains("/").to_numpy(dtype=float)
    extra = csr_matrix(np.column_stack([phase, mixed]), dtype=np.float64)

    def tfidf(docs):
        x = TfidfVectorizer(min_df=2, sublinear_tf=True, max_features=55000, ngram_range=(1, 2))
        return hstack([x.fit_transform(docs), extra], format="csr")

    text = tfidf(rows.criteria.fillna(""))
    entities = tfidf(topics)
    pieces = []
    with np.load(HERE / "cache/emb_pubmedbert.npz", allow_pickle=True) as cache:
        ix = pd.Index(cache["ID"]).get_indexer(rows.ID)
        assert ix.min() >= 0
        for block in ("inclusion", "exclusion", "disease", "drug"):
            pcs = PCA(48, svd_solver="randomized", random_state=75).fit_transform(
                cache[block][ix]
            )
            pieces.append(pcs)
    dense = np.column_stack([normalize(np.column_stack(pieces)), phase, mixed])
    tree = np.column_stack([design.to_numpy(), *[p[:, :12] for p in pieces]])
    return text, entities, dense, tree


def fit_predict(data, train, query, index):
    assert "label" not in query and set(train.trial_id).isdisjoint(query.trial_id)
    i = index.get_indexer(train.ID)
    j = index.get_indexer(query.ID)
    assert i.min() >= 0 and j.min() >= 0
    y = train.label.to_numpy()
    w = recency(train)
    out = []
    for x, c in zip(data[:3], (3.0, 1.0, 0.6), strict=True):
        m = LogisticRegression(C=c, max_iter=300, tol=1e-4, random_state=7)
        m.fit(x[i], y, sample_weight=w)
        out.append(m.decision_function(x[j]))
    tree = CatBoostClassifier(
        iterations=230,
        depth=5,
        learning_rate=0.05,
        l2_leaf_reg=8,
        random_seed=38,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    tree.fit(data[3][i], y, sample_weight=w)
    out.append(tree.predict(data[3][j], prediction_type="RawFormulaVal"))
    return np.column_stack(out)


def generate():
    ROOT.mkdir(parents=True, exist_ok=True)
    data = load()
    index = pd.Index(data["all"].ID)
    pairs = folds(data)
    pairs["test"] = split("test", data)
    X = features(data["all"])
    print("Features built. Fitting four experts inside each partition.", flush=True)
    audit = []
    for name, (tr, ev) in pairs.items():
        start = time.monotonic()
        query = ev.drop(columns="label", errors="ignore")
        oof = np.full((len(tr), len(EXPERTS)), np.nan)
        inner = np.full(len(tr), -1)
        assert set(tr.trial_id).isdisjoint(query.trial_id)
        for k, (fit, held) in enumerate(GroupKFold(3).split(tr, groups=tr.trial_id)):
            assert (inner[held] == -1).all()
            oof[held] = fit_predict(X, tr.iloc[fit], tr.iloc[held].drop(columns="label"), index)
            inner[held] = k
            audit.append(
                [
                    name,
                    k,
                    len(fit),
                    len(held),
                    len(query),
                    len(set(tr.trial_id.iloc[fit]) & set(tr.trial_id.iloc[held])),
                    len(set(tr.trial_id) & set(query.trial_id)),
                ]
            )
        outer = fit_predict(X, tr, query, index)
        z = np.vstack([oof, outer])
        assert (inner >= 0).all() and np.isfinite(z).all()
        ids = np.r_[tr.ID, query.ID]
        pd.DataFrame(z, columns=EXPERTS).assign(
            ID=ids, fold=np.r_[inner, np.full(len(query), -1)]
        ).to_csv(ROOT / f"{name}.csv", index=False)
        print(
            f"{name} train={len(tr)} eval={len(query)} {time.monotonic() - start:.1f}s",
            flush=True,
        )
    pd.DataFrame(
        audit,
        columns=["split", "fold", "train", "held", "eval", "inner_overlap", "outer_overlap"],
    ).to_csv(ROOT / "fold_audit.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        generate()
