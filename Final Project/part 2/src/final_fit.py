"""Refit the two trial-level components for submissions 26 and 27."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import HERE, load, split
from features import embeddings
from knowledge import entity_keys
from m05_protocol_stack import design_features, protocol_blocks
from validation_splits import folds


def neighborhoods(rows):
    keys = entity_keys(rows)
    drugs = [
        " ".join(sorted(d for d in k["drug"] | k["matched_drug"] if "placebo" not in d and d != "control"))
        for k in keys
    ]
    disease = [" ".join(sorted(k["disease"] | k["icd3"])) for k in keys]
    mechanism = [" ".join(sorted(k["target"] | k["action"])) for k in keys]

    def tf(docs, char=False):
        return TfidfVectorizer(
            analyzer="char_wb" if char else "word",
            ngram_range=(3, 4) if char else (1, 2),
            min_df=2,
            max_df=0.25,
            max_features=55000,
            sublinear_tf=True,
            dtype=np.float32,
        ).fit_transform(docs)

    X = [tf(disease, True), tf(drugs, True), tf(mechanism), tf(rows.criteria.fillna(""))]
    n = len(rows)
    banks = {}
    for start in range(0, n, 192):
        sl = slice(start, start + 192)
        a, b, c, d = [(x[sl] @ x.T).toarray() for x in X]
        b = 0.8 * b + 0.2 * c
        sim = {
            "joint": 0.35 * a + 0.35 * b + 0.3 * d + 0.8 * a * b,
            "treatment": b,
            "disease": a,
            "protocol": d,
        }
        for key, s in sim.items():
            i, j = banks.setdefault(
                key, (np.empty((n, 128), dtype="int32"), np.empty((n, 128), dtype="float32"))
            )
            ids = np.argpartition(-s, 127, axis=1)[:, :128]
            i[sl] = ids
            j[sl] = np.take_along_axis(s, ids, axis=1)
    design = design_features(rows, *protocol_blocks(rows), keys).drop(
        columns=["year", "phase_I", "phase_II", "phase_III"]
    )
    design = pd.concat([design, pd.get_dummies(rows.phase_detail, dtype=float)], axis=1)
    return banks, design


def history(rows, banks, design, tr, ev):
    assert set(tr.trial_id).isdisjoint(ev.trial_id) and "label" not in ev
    assert tr.groupby("trial_id").label.nunique().max() == 1
    tr = tr.drop_duplicates("trial_id")
    ix = pd.Index(rows.trial_id)
    fit_ids = ix.get_indexer(tr.trial_id)
    test = ix.get_indexer(ev.trial_id)
    q = np.r_[fit_ids, np.unique(test)]
    assert q.min() >= 0
    n = len(fit_ids)
    y = np.zeros(len(rows))
    y[fit_ids] = tr.label
    eligible = np.zeros(len(rows), dtype=bool)
    eligible[fit_ids] = True
    years = rows.start_year.to_numpy()
    phase = pd.factorize(rows.phase_detail)[0]
    freq = tr.start_year.fillna(tr.start_year.median()).to_numpy()
    weights = np.exp((freq - freq.max()) / 3)
    weights /= weights.mean()
    table = {}
    for key, (index, sim) in banks.items():
        i = index[q]
        s = sim[q]
        age = years[q, None] - years[i]
        mask = eligible[i] & (s > 1e-5) & (age > 0)
        w = mask * np.exp(-np.nan_to_num(age, nan=4) / 4) * s**2
        same = phase[q, None] == phase[i]
        table[key + "_best"] = (s * mask).max(axis=1)
        table[key + "_mass"] = np.log1p(w.sum(axis=1))
        for tag, ww in [("all", w), ("phase", w * same), ("sharp", w * s**3)]:
            table[key + tag] = ((y[i] - 0.5) * ww).sum(axis=1) / (0.12 + ww.sum(axis=1))

    x = np.column_stack([design.iloc[q].to_numpy(), pd.DataFrame(table).to_numpy()])
    model = CatBoostClassifier(
        depth=5,
        iterations=350,
        learning_rate=0.045,
        l2_leaf_reg=8,
        random_seed=71,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(x[:n], y[fit_ids], sample_weight=weights)
    raw = model.predict(x[n:], prediction_type="RawFormulaVal")
    return pd.Series(raw, index=q[n:]).loc[test].to_numpy()


def phase_balance(source, target, detail):
    """Scale each cohort to the same mixture of phase designs, limited to overlap."""
    counts = np.stack([np.bincount(detail[x], minlength=detail.max() + 1) for x in (source, target)])
    common = counts.min(axis=0)
    mass = common / common.sum() * (len(source) + len(target)) * 0.5
    by_group = mass / counts.clip(1)
    weights = np.zeros(len(detail))
    for ids, w in zip((source, target), by_group):
        weights[ids] = w[detail[ids]]
    return weights


def domain_probability(x, n, detail, seed=71):
    """Cohort membership is the domain task's only label. One row per trial."""
    target = (np.arange(len(x)) >= n).astype(int)
    pred = np.full(len(x), np.nan)
    for fit, held in StratifiedKFold(3, shuffle=True, random_state=seed).split(x, target):
        assert not np.intersect1d(fit, held).size
        train_weight = phase_balance(fit[fit < n], fit[fit >= n], detail)
        model = LogisticRegression(C=0.02, max_iter=500, tol=1e-6)
        model.fit(x[fit], target[fit], sample_weight=train_weight[fit])
        pred[held] = model.decision_function(x[held])
    assert np.isfinite(pred).all()
    return expit(pred[n:])


def raw_design(rows):
    """Counts for individual trials, independent of all other examples."""
    assert "label" not in rows
    return design_features(rows, *protocol_blocks(rows), entity_keys(rows)).drop(
        columns=[
            "year",
            "combined_phase",
            "early_phase",
            "phase_I",
            "phase_II",
            "phase_III",
        ]
    )


def encode(rows, n, design_table=None):
    """Learn projections on source trials only. IDs index the cached text vectors."""
    blocks, counts = embeddings(rows.ID)
    pcs = []
    for block in blocks.values():
        model = PCA(n_components=24, random_state=71, svd_solver="randomized").fit(block[:n])
        pcs.append(model.transform(block))
    design = raw_design(rows) if design_table is None else design_table.loc[rows.ID].to_numpy()
    x = np.column_stack([*pcs, counts, design])
    return StandardScaler().fit(x[:n]).transform(x).clip(-5, 5)


def fit_gate(train, rows, design):
    assert "label" not in rows and "label" not in train
    assert set(train.trial_id).isdisjoint(rows.trial_id)
    train = train.drop_duplicates("trial_id")
    target = rows.drop_duplicates("trial_id")
    n = len(train)
    both = pd.concat([train, target], ignore_index=True)
    detail = pd.factorize(both.phase_detail)[0]
    x = encode(both, n, design)
    prob = domain_probability(x, n, detail)
    return rows.trial_id.map(pd.Series(prob, index=target.trial_id)).to_numpy()


def main():
    data = load()
    rows = data["all"].drop_duplicates("trial_id").reset_index(drop=True)
    banks, design = neighborhoods(rows)
    features = raw_design(data["all"]).set_axis(data["all"].ID)
    dest = HERE / "generated/refit_final"
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(HERE / "predictions/final.npz") as saved:
        for name, (train, ev) in {**folds(data), "test": split("test", data)}.items():
            query = ev.drop(columns="label", errors="ignore")
            z = history(rows, banks, design, train, query)
            p = fit_gate(train.drop(columns="label"), query, features)
            pd.DataFrame({"ID": query.ID, "earlier": z, "posterior": p}).to_csv(
                dest / f"{name}.csv", index=False
            )
            print(name, "maximum absolute errors", np.max(abs(saved[name] - [z, p]), axis=1), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
