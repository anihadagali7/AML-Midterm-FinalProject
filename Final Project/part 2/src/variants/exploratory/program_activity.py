"""Matched test of earlier program activity in file 26's trial-level learner."""

from collections import defaultdict

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from common import HERE, load, split
from models.knowledge import entity_keys
from models.m05_protocol_stack import design_features, protocol_blocks
from evaluation.splits import folds

DEST = HERE / "generated/last_two"


def groups(row):
    drugs = {
        x for x in row["drug"] | row["matched_drug"] if "placebo" not in x and x != "control"
    }
    diseases = row["disease"] | row["icd3"]
    return drugs, diseases, {(d, i) for d in drugs for i in diseases}


def activity(rows, keys):
    """Count each earlier trial once per family. Same-year order is unknown."""
    assert "label" not in rows and rows.trial_id.is_unique
    years = rows.start_year.to_numpy()
    phase = rows.phase_detail.map(
        {
            "early phase 1": 1,
            "phase 1": 1,
            "phase 1/phase 2": 1.5,
            "phase 2": 2,
            "phase 2/phase 3": 2.5,
            "phase 3": 3,
        }
    ).to_numpy()
    assert np.isfinite(phase).all()
    result = np.zeros((len(rows), 3, 8))
    history = defaultdict(set)
    for year in np.unique(years[np.isfinite(years)]):
        batch = np.flatnonzero(years == year)
        for i in batch:
            for family, terms in enumerate(groups(keys[i])):
                previous = set().union(*(history[family, term] for term in terms))
                if not previous:
                    continue
                idx = np.fromiter(previous, dtype=int)
                age = year - years[idx]
                assert age.min() > 0
                level = phase[idx]
                result[i, family] = (
                    len(idx),
                    age.min(),
                    age.max(),
                    level.max(),
                    sum(age <= 2),
                    sum((age > 2) & (age <= 4)),
                    sum(level == phase[i]),
                    sum(level > phase[i]),
                )
        for i in batch:
            for family, terms in enumerate(groups(keys[i])):
                for term in terms:
                    history[family, term].add(i)
    return result.reshape(len(rows), -1)


# Preserve the exact neighbor construction and column order used by file 26.
def neighborhoods(rows):
    keys = entity_keys(rows)
    drugs = [
        " ".join(
            sorted(
                d
                for d in k["drug"] | k["matched_drug"]
                if "placebo" not in d and d != "control"
            )
        )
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


def fit(rows, banks, design, extra, tr, ev):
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

    base = np.column_stack([design.iloc[q].to_numpy(), pd.DataFrame(table).to_numpy()])
    out = {}
    for name, x in [("earlier", base), ("activity", np.column_stack([base, extra[q]]))]:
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
        out[name] = pd.Series(raw, index=q[n:]).loc[test].to_numpy()
    return pd.DataFrame({"ID": ev.ID, **out})


def main():
    data = load()
    rows = data["all"].drop_duplicates("trial_id").reset_index(drop=True)
    pairs = folds(data)
    pairs["test"] = split("test", data)
    extra = activity(rows, entity_keys(rows))
    banks, design = neighborhoods(rows)
    DEST.mkdir(parents=True, exist_ok=True)
    for name, (tr, ev) in pairs.items():
        pred = fit(rows, banks, design, extra, tr, ev.drop(columns="label", errors="ignore"))
        prior = HERE / "generated/trial_history" / f"{name}.csv"
        if prior.exists():
            known = pd.read_csv(prior)
            assert known.ID.equals(pred.ID)
            np.testing.assert_allclose(known.earlier, pred.earlier, atol=1e-10, rtol=0)
        pred.to_csv(DEST / f"{name}.csv", index=False)
        print(name, flush=True)


if __name__ == "__main__":
    main()
