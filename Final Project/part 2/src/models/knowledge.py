"""HINT-style 'risk' features learned from our own labels: historical success rates of the entities
a trial involves (ICD chapters/categories, diseases, drugs, targets, mechanisms, pathways).

HINT pretrains a disease-risk encoder on historical trial success; here the equivalent prior is an
explicit, smoothed, recency-weighted target encoding. Training rows get out-of-fold values
(trial-grouped 5-fold) so a row never sees its own label; evaluation rows use all training rows.
"""

import ast
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

TAU, SMOOTH, FOLDS = 3.0, 5.0, 5


def _list(s):
    try:
        v = ast.literal_eval(s) if isinstance(s, str) else []
    except (ValueError, SyntaxError):
        v = [s]
    return v if isinstance(v, list) else [v]


def _icd(s):
    codes = set()
    for item in _list(s):
        for c in _list(item) if isinstance(item, str) and item.startswith("[") else [item]:
            if isinstance(c, str) and re.match(r"^[A-Z]\d", c):
                codes.add(c)
    return codes


def _split(s, sep=";"):
    return (
        {t.strip().lower() for t in s.split(sep) if t.strip()} if isinstance(s, str) else set()
    )


def entity_keys(df):
    """Per row, a dict family -> set of keys."""
    out = []
    for r in df.itertuples(index=False):
        icd = _icd(r.icdcodes)
        drugs = {
            d.strip().lower()
            for item in _list(r.drugs)
            for d in re.split(r"\band\b|,|;|\+|/", str(item))
            if len(d.strip()) > 2
        }
        out.append(
            {
                "icd_chapter": {c[0] for c in icd},
                "icd3": {c[:3] for c in icd},
                "disease": {str(x).strip().lower() for x in _list(r.diseases_cleaned)},
                "drug": drugs,
                "matched_drug": _split(r.matched_drugs),
                "target": _split(r.drug_targets),
                "action": _split(r.drug_actions),
                "pathway": _split(r.drug_pathways),
                "phase_detail": {str(r.phase_detail)},
            }
        )
    return out


FAMILIES = [
    "icd_chapter",
    "icd3",
    "disease",
    "drug",
    "matched_drug",
    "target",
    "action",
    "pathway",
    "phase_detail",
]


def _rates(keys, y, w):
    num, den = {}, {}
    for ks, yi, wi in zip(keys, y, w):
        for fam, s in ks.items():
            for k in s:
                num[(fam, k)] = num.get((fam, k), 0.0) + wi * yi
                den[(fam, k)] = den.get((fam, k), 0.0) + wi
    return num, den


def _encode(keys, num, den, prior):
    rows = []
    for ks in keys:
        r = {}
        for fam in FAMILIES:
            stats = [
                (
                    (num.get((fam, k), 0) + SMOOTH * prior) / (den.get((fam, k), 0) + SMOOTH),
                    den.get((fam, k), 0),
                )
                for k in ks.get(fam, ())
            ]
            rates = [s[0] for s in stats if s[1] > 0]
            r[f"{fam}_mean"] = np.mean(rates) - prior if rates else 0.0
            r[f"{fam}_min"] = min(rates) - prior if rates else 0.0
            r[f"{fam}_max"] = max(rates) - prior if rates else 0.0
            r[f"{fam}_support"] = np.log1p(sum(s[1] for s in stats))
        rows.append(r)
    return pd.DataFrame(rows)


def weights(df, ref_year):
    year = df.start_year.fillna(df.start_year.median()).to_numpy()
    return np.exp(-(ref_year - year) / TAU)


def knowledge_features(train, ev):
    """Return (train_features_oof, ev_features); values are rates relative to the fold prior."""
    ref = train.start_year.max()
    ktr, kev = entity_keys(train), entity_keys(ev)
    y, w = train.label.to_numpy(float), weights(train, ref)
    xtr = pd.DataFrame(
        index=range(len(train)), columns=_encode(ktr[:1], {}, {}, 0.5).columns, dtype=float
    )
    for fit, held in GroupKFold(FOLDS).split(train, groups=train.trial_id):
        prior = np.average(y[fit], weights=w[fit])
        num, den = _rates([ktr[i] for i in fit], y[fit], w[fit])
        xtr.iloc[held] = _encode([ktr[i] for i in held], num, den, prior).to_numpy()
    prior = np.average(y, weights=w)
    num, den = _rates(ktr, y, w)
    return xtr.astype(float), _encode(kev, num, den, prior)


def phase_knowledge_features(train, ev):
    """Same rates computed within each phase (a disease can behave differently in Phase I vs III)."""
    xtr = pd.DataFrame(index=range(len(train)), dtype=float)
    xev = pd.DataFrame(index=range(len(ev)), dtype=float)
    for ph in ("I", "II", "III"):
        mt, me = train.phase.eq(ph).to_numpy(), ev.phase.eq(ph).to_numpy()
        a, b = knowledge_features(
            train[mt].reset_index(drop=True), ev[me].reset_index(drop=True)
        )
        for col in a.columns:
            if col.endswith("_mean") or col.endswith("_support"):
                xtr.loc[mt, "ph_" + col] = a[col].to_numpy()
                xev.loc[me, "ph_" + col] = b[col].to_numpy()
    return xtr.fillna(0.0), xev.fillna(0.0)


def neighbor_features(train, ev, vectors_tr, vectors_ev, name, ks=(10, 50)):
    """Recency-weighted success rate of the k most similar training trials (cosine on embeddings).

    Training rows use out-of-fold neighbours (trial-grouped) so they never see their own trial.
    Also returns the mean similarity of the neighbours (how 'familiar' the trial is)."""

    def norm(v):
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)

    vt, ve = norm(vectors_tr), norm(vectors_ev)
    y, w = train.label.to_numpy(float), weights(train, train.start_year.max())

    def feats(q, ref_idx):
        sim = q @ vt[ref_idx].T
        out = {}
        order = np.argsort(-sim, axis=1)
        for k in ks:
            top = order[:, :k]
            s = np.take_along_axis(sim, top, 1)
            ww = w[ref_idx][top] * np.maximum(s, 0)
            out[f"nn_{name}_k{k}"] = (ww * y[ref_idx][top]).sum(1) / np.maximum(ww.sum(1), 1e-9)
            out[f"nn_{name}_sim{k}"] = s.mean(1)
        return pd.DataFrame(out)

    xtr = pd.DataFrame(index=range(len(train)), dtype=float)
    for fit, held in GroupKFold(FOLDS).split(train, groups=train.trial_id):
        f = feats(vt[held], fit)
        for col in f:
            xtr.loc[held, col] = f[col].to_numpy()
    return xtr, feats(ve, np.arange(len(train)))


if __name__ == "__main__":  # self-check: no leakage, sensible signal
    from common import load, split
    from sklearn.metrics import roc_auc_score

    d = load()
    tr, ev = split("official", d)
    a, b = knowledge_features(tr, ev)
    assert a.shape[1] == b.shape[1] == 4 * len(FAMILIES) and not a.isna().any().any()
    for c in ["icd3_mean", "disease_mean", "drug_mean", "target_mean", "phase_detail_mean"]:
        print(
            f"{c:20s} OOF AUC {roc_auc_score(tr.label, a[c]):.3f}   val AUC {roc_auc_score(ev.label, b[c]):.3f}"
        )
