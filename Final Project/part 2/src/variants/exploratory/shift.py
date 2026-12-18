"""Cross-fitted cohort adaptation on Part 2 only. Run from part 2/src with python -m variants.exploratory.shift."""

import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[key] = "2"

import argparse

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from common import HERE, load, split
from models.features import embeddings, recency
from models.knowledge import entity_keys
from models.m05_protocol_stack import design_features, protocol_blocks
from evaluation.score_v1 import controls, run, save
from evaluation.validation import components

OUTPUT = HERE / "generated" / "shift"
SEEDS = (71, 157)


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


def adapt(x, n, detail, prior, seed=71):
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
    balanced = phase_balance(np.arange(n), np.arange(n, len(x)), detail)
    auc = roc_auc_score(target, pred, sample_weight=balanced)
    multiplier = np.exp(0.5 * pred[:n]).clip(0.5, 2.0)
    # Keep each phase design's total outcome-training weight fixed.
    adjusted = prior * multiplier
    for group in np.unique(detail[:n]):
        ids = detail[:n] == group
        adjusted[ids] *= prior[ids].sum() / adjusted[ids].sum()
        np.testing.assert_allclose(adjusted[ids].sum(), prior[ids].sum(), rtol=1e-10)
    return adjusted, auc, multiplier, expit(pred[n:])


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


def fit_pair(train, rows):
    assert "label" not in rows
    assert set(train.trial_id).isdisjoint(rows.trial_id)
    assert train.groupby("trial_id").label.nunique().max() == 1
    train = train.drop_duplicates("trial_id")
    unique = rows.drop_duplicates("trial_id")
    n = len(train)
    cohort = pd.concat([train.drop(columns="label"), unique], ignore_index=True)
    assert cohort.trial_id.is_unique
    x = encode(cohort, n)
    detail = pd.factorize(cohort.phase_detail)[0]
    prior = recency(train)
    adjusted, auc, mult, _ = adapt(x, n, detail, prior)

    def effective(w):
        return w.sum() ** 2 / (w @ w)

    diag = {
        "train_trials": n,
        "eval_trials": len(unique),
        "domain_auc": auc,
        "ess_prior": effective(prior),
        "ess_adapt": effective(adjusted),
        "clipped": np.mean((mult == 0.5) | (mult == 2)),
    }
    # Both outcome regressions get the trial design, only the weights differ.
    x = np.column_stack([x, pd.get_dummies(cohort.phase_detail, dtype=float)])
    pred = pd.DataFrame({"ID": rows.ID})
    for key, w in [("base", prior), ("adapt", adjusted)]:
        probs = []
        for seed in SEEDS:
            model = CatBoostClassifier(
                iterations=280,
                depth=5,
                learning_rate=0.045,
                l2_leaf_reg=8,
                random_seed=seed,
                thread_count=2,
                verbose=False,
                allow_writing_files=False,
            )
            model.fit(x[:n], train.label.to_numpy(), sample_weight=w)
            probs.append(model.predict_proba(x[n:])[:, 1])
        raw = logit(np.mean(probs, axis=0).clip(1e-5, 1 - 1e-5))
        pred[key] = rows.trial_id.map(pd.Series(raw, index=unique.trial_id))
    return pred, diag


def build_candidates(pred, rows, old):
    assert pred.ID.equals(rows.ID)
    z = {key: pred[key].to_numpy() for key in ["base", "adapt"]}
    candidates = z.copy()
    for ref in ["18", "24"]:
        for key, value in z.items():
            candidates[f"{ref}_{key}"] = 0.9 * old[ref] + 0.1 * value
        candidates[f"{ref}_delta"] = old[ref] + 0.1 * (z["adapt"] - z["base"])
    for raw in candidates.values():
        assert np.isfinite(raw).all()
        assert pd.Series(raw).groupby(rows.trial_id.to_numpy()).nunique().max() == 1
    return candidates


def main(replay):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    diagnostics = []

    def callback(name, train, rows, frame, old):
        path = OUTPUT / f"{name}.csv"
        if not replay:
            pred, diag = fit_pair(train, rows)
            diagnostics.append(dict(split=name, **diag))
            pred.to_csv(path, index=False)
            print(name, diag, flush=True)
        return build_candidates(pd.read_csv(path), rows, old)

    results = run(callback)
    save(OUTPUT, results)
    table, _checks, _phase, draws = results
    pairs = []
    for key in table.index:
        if key.isdigit():
            continue
        comparison = ["18", "24"]
        if "adapt" in key:
            comparison.append(key.replace("adapt", "base"))
        for ref in comparison:
            diff = draws[key] - draws[ref]
            pairs.append(
                {
                    "model": key,
                    "ref": ref,
                    "delta": table.loc[key, "score"] - table.loc[ref, "score"],
                    "lower": diff.quantile(0.025),
                    "upper": diff.quantile(0.975),
                    "beats": (diff < 0).mean(),
                }
            )
    pd.DataFrame(pairs).to_csv(OUTPUT / "paired.csv", index=False)
    print(table.to_string())
    train, rows = split("test", load())
    frame = components("test", rows, "full")
    old = controls(frame, rows)
    test = callback("test", train, rows, frame, old)
    changes = []
    for key, raw in test.items():
        for ref in ["18", "24"]:
            delta = np.abs(expit(raw) - expit(old[ref]))
            changes.append(
                {
                    "model": key,
                    "ref": ref,
                    "mean": delta.mean(),
                    "max": delta.max(),
                    "flipped": ((raw > 0) != (old[ref] > 0)).sum(),
                }
            )
    pd.DataFrame(changes).to_csv(OUTPUT / "similarity.csv", index=False)
    if not replay:
        pd.DataFrame(diagnostics).to_csv(OUTPUT / "domains.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    with threadpool_limits(limits=2):
        main(parser.parse_args().replay)
