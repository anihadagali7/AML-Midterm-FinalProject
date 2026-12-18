"""Refit two components that operate on distinct trials.

File 26 uses the earlier-trial logit from history(). File 27 separately uses
the probability of belonging to the target cohort from fit_gate(). Their
outputs share the same row order so the replay can check both at once.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from common import HERE, load, split
from evaluation.splits import folds
from models.features import embeddings
from models.knowledge import entity_keys
from models.m05_protocol_stack import design_features, protocol_blocks
from scipy.special import expit
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def neighborhoods(rows):
    """Find 128 nearest candidates per trial for each label-free similarity measure."""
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

    # Compute similarities in batches to avoid keeping four full square matrices.
    views = [tf(disease, True), tf(drugs, True), tf(mechanism), tf(rows.criteria.fillna(""))]
    n = len(rows)
    banks = {}
    for start in range(0, n, 192):
        sl = slice(start, start + 192)
        disease_sim, drug_sim, mechanism_sim, protocol_sim = [
            (view[sl] @ view.T).toarray() for view in views
        ]
        treatment_sim = 0.8 * drug_sim + 0.2 * mechanism_sim
        # Reward matches that agree on both the indication and the treatment.
        sim = {
            "joint": (
                0.35 * disease_sim
                + 0.35 * treatment_sim
                + 0.3 * protocol_sim
                + 0.8 * disease_sim * treatment_sim
            ),
            "treatment": treatment_sim,
            "disease": disease_sim,
            "protocol": protocol_sim,
        }

        for key, s in sim.items():
            indices, similarities = banks.setdefault(
                key, (np.empty((n, 128), dtype="int32"), np.empty((n, 128), dtype="float32"))
            )
            ids = np.argpartition(-s, 127, axis=1)[:, :128]
            indices[sl] = ids
            similarities[sl] = np.take_along_axis(s, ids, axis=1)

    # Encode the declared phase design once for the entire trial.
    design = design_features(rows, *protocol_blocks(rows), keys).drop(
        columns=["year", "phase_I", "phase_II", "phase_III"]
    )
    design = pd.concat([design, pd.get_dummies(rows.phase_detail, dtype=float)], axis=1)
    return banks, design


def earlier_features(rows, banks, query, fit_ids, outcomes):
    """Summarize similar fitting trials that started strictly before each query.

    Start year establishes ordering only. It cannot tell us when an outcome
    became available. Missing years and same-year matches contribute no history.
    """
    eligible = np.zeros(len(rows), dtype=bool)
    eligible[fit_ids] = True
    years = rows.start_year.to_numpy()
    phase = pd.factorize(rows.phase_detail)[0]
    table = {}

    for key, (indices, similarities) in banks.items():
        neighbors = indices[query]
        similarity = similarities[query]
        age = years[query, None] - years[neighbors]
        valid = eligible[neighbors] & (similarity > 1e-5) & (age > 0)
        weights = valid * np.exp(-np.nan_to_num(age, nan=4) / 4) * similarity**2

        table[key + "_best"] = (similarity * valid).max(axis=1)
        table[key + "_mass"] = np.log1p(weights.sum(axis=1))

        # The denominator shrinks sparse histories toward a neutral effect.
        same_phase = phase[query, None] == phase[neighbors]
        for tag, weight in (
            ("all", weights),
            ("phase", weights * same_phase),
            ("sharp", weights * similarity**3),
        ):
            evidence = ((outcomes[neighbors] - 0.5) * weight).sum(axis=1)
            table[key + tag] = evidence / (0.12 + weight.sum(axis=1))

    return pd.DataFrame(table).to_numpy()


def history(rows, banks, design, tr, ev):
    """Fit one CatBoost observation per trial, then map logits back to phase rows."""
    assert set(tr.trial_id).isdisjoint(ev.trial_id) and "label" not in ev
    assert tr.groupby("trial_id").label.nunique().max() == 1
    tr = tr.drop_duplicates("trial_id")

    # Keep the fitting block first. The second block has one row per query trial.
    index = pd.Index(rows.trial_id)
    fit_ids = index.get_indexer(tr.trial_id)
    evaluation_ids = index.get_indexer(ev.trial_id)
    query = np.r_[fit_ids, np.unique(evaluation_ids)]
    assert query.min() >= 0
    n = len(fit_ids)
    outcomes = np.zeros(len(rows))
    outcomes[fit_ids] = tr.label
    features = earlier_features(rows, banks, query, fit_ids, outcomes)
    x = np.column_stack([design.iloc[query].to_numpy(), features])

    # Weight recent fitting trials more heavily. This recency adjustment is
    # separate from the time decay used to summarize each trial's neighbors.
    years = tr.start_year.fillna(tr.start_year.median()).to_numpy()
    weights = np.exp((years - years.max()) / 3)
    weights /= weights.mean()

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
    model.fit(x[:n], outcomes[fit_ids], sample_weight=weights)
    raw = model.predict(x[n:], prediction_type="RawFormulaVal")
    return pd.Series(raw, index=query[n:]).loc[evaluation_ids].to_numpy()


def phase_balance(source, target, detail):
    """Scale each cohort to the same mixture of phase designs, limited to overlap."""
    counts = np.stack(
        [np.bincount(detail[x], minlength=detail.max() + 1) for x in (source, target)]
    )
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
    """Fit a cohort classifier without using any success labels."""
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
            earlier = history(rows, banks, design, train, query)
            posterior = fit_gate(train.drop(columns="label"), query, features)
            pd.DataFrame({"ID": query.ID, "earlier": earlier, "posterior": posterior}).to_csv(
                dest / f"{name}.csv", index=False
            )
            print(
                name,
                "maximum absolute errors",
                np.max(abs(saved[name] - [earlier, posterior]), axis=1),
                flush=True,
            )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
