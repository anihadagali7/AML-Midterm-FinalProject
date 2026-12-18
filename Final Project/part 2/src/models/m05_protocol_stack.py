"""Group-cross-fitted protocol text scores with structured trial design features."""

import os

for var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "4")

import re

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from common import PHASES, run
from models.knowledge import entity_keys, knowledge_features
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

DESIGN_TERMS = {
    "healthy": r"\bhealthy (?:subjects?|volunteers?|participants?|males?|adults?)\b",
    "placebo": r"\bplacebo\b",
    "randomized": r"\brandomi[sz]\w+\b",
    "blinding": r"\bblinded?\b|\bdouble[- ]blind\b",
    "open_label": r"\bopen[- ]label\b",
    "crossover": r"\bcross[- ]?over\b",
    "refractory": r"\brefractory\b|\brelaps\w+\b",
    "metastatic": r"\bmetastatic\b|\bunresectable\b",
    "prior_treatment": r"\bprior (?:treatment|therapy|chemotherapy)\b",
    "first_line": r"\bfirst[- ]line\b|\btreatment[- ]na[iï]ve\b",
    "comorbidity": r"\bcomorbid\w*\b|\bconcomitant\b",
    "consent": r"\binformed consent\b",
    "organ_function": r"\b(?:hepatic|renal|kidney|liver|hematologic) (?:function|failure|impairment)\b",
    "performance_status": r"\becog\b|\bkarnofsky\b|\bperformance status\b",
}


def protocol_blocks(rows):
    inclusion, exclusion = [], []
    for text in rows.criteria.fillna("").str.lower():
        parts = re.split(
            r"\bexclusion criteria\s*:|\bexclusion criteria\s*\n", text, maxsplit=1
        )
        inclusion.append(re.sub(r"^\s*inclusion criteria\s*:?", "", parts[0]))
        exclusion.append(parts[1] if len(parts) > 1 else "")
    return inclusion, exclusion


def design_features(rows, inclusion, exclusion, entities):
    out = {f"phase_{phase}": rows.phase.eq(phase).to_numpy(float) for phase in PHASES}
    out["combined_phase"] = rows.phase_detail.str.contains("/", na=False).to_numpy(float)
    out["early_phase"] = rows.phase_detail.eq("early phase 1").to_numpy(float)
    out["smiles_available"] = rows.drug_smiles.notna().to_numpy(float)
    out["year"] = rows.start_year.to_numpy(float)
    for family in entities[0]:
        out[f"n_{family}"] = [len(row[family]) for row in entities]
    for section, texts in (("incl", inclusion), ("excl", exclusion)):
        out[f"{section}_length"] = [np.log1p(len(t)) for t in texts]
        out[f"{section}_paragraphs"] = [np.log1p(len(re.split(r"\n\s*\n", t))) for t in texts]
        out[f"{section}_numeric"] = [np.log1p(len(re.findall(r"\d+", t))) for t in texts]
        for name, pattern in DESIGN_TERMS.items():
            regex = re.compile(pattern)
            out[f"{section}_{name}"] = [np.log1p(len(regex.findall(t))) for t in texts]
    return pd.DataFrame(out)


def protocol_features(train, ev):
    """Build one feature matrix for the fit rows followed by the evaluation rows."""
    n_train = len(train)
    rows = pd.concat([train.drop(columns="label"), ev], ignore_index=True)
    inclusion, exclusion = protocol_blocks(rows)
    entities = entity_keys(rows)
    design = design_features(rows, inclusion, exclusion, entities)
    phase = csr_matrix(design[[f"phase_{ph}" for ph in PHASES]].to_numpy())
    year = train.start_year.fillna(train.start_year.median()).to_numpy()
    y = train.label.to_numpy()
    weights = np.exp((year - year.max()) / 3)
    weights /= weights.mean()
    cv = list(GroupKFold(5).split(train, groups=train.trial_id))

    indication = [" ".join(sorted(row["disease"] | row["icd3"])) for row in entities]
    treatment = [
        " ".join(sorted(row["drug"] | row["matched_drug"] | row["target"])) for row in entities
    ]
    scores = {}
    for name, text, analyzer, ngrams in (
        ("inclusion", inclusion, "word", (1, 2)),
        ("exclusion", exclusion, "word", (1, 2)),
        ("indication", indication, "char_wb", (3, 5)),
        ("treatment", treatment, "char_wb", (3, 5)),
    ):
        vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngrams,
            sublinear_tf=True,
            min_df=3,
            max_features=45_000,
            dtype=np.float32,
        )
        vectorizer.fit(text[:n_train])
        text_x = vectorizer.transform(text)
        x = hstack([text_x, phase], format="csr")

        # Each training score comes from a fit that excluded every phase of that trial.
        pred = np.zeros(len(rows))
        for fit, held in cv:
            model = LogisticRegression(C=2, max_iter=250).fit(
                x[fit], y[fit], sample_weight=weights[fit]
            )
            pred[held] = model.decision_function(x[held])
        model = LogisticRegression(C=2, max_iter=250).fit(x[:n_train], y, sample_weight=weights)
        pred[n_train:] = model.decision_function(x[n_train:])
        scores[f"{name}_score"] = pred

        # Low-dimensional text features retain variation beyond the single risk score.
        svd = TruncatedSVD(n_components=16, n_iter=5, random_state=30).fit(text_x[:n_train])
        for i, col in enumerate(svd.transform(text_x).T):
            scores[f"{name}_svd{i}"] = col

    kt, ke = knowledge_features(train, ev)
    knowledge = pd.concat([kt, ke], ignore_index=True)
    return design, pd.DataFrame(scores), knowledge, weights


def fit_predict(train, ev, _all_rows):
    n_train = len(train)
    y = train.label.to_numpy()
    design, scores, knowledge, weights = protocol_features(train, ev)

    # Compare a linear stack with two tree models that differ only in the year feature.
    linear = pd.concat(
        [design.drop(columns="year"), scores.filter(like="_score"), knowledge], axis=1
    )
    xlr = StandardScaler().fit(linear.iloc[:n_train]).transform(linear)
    meta = LogisticRegression(C=0.02, max_iter=250).fit(xlr[:n_train], y, sample_weight=weights)
    out = {"protocol_linear": meta.predict_proba(xlr[n_train:])[:, 1]}

    for name, dt in (("protocol_tree", design.drop(columns="year")), ("protocol_year", design)):
        xt = pd.concat([dt, scores, knowledge], axis=1)
        model = CatBoostClassifier(
            iterations=550,
            depth=5,
            learning_rate=0.035,
            l2_leaf_reg=8,
            thread_count=4,
            random_seed=17,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(xt.iloc[:n_train], y, sample_weight=weights)
        out[name] = model.predict_proba(xt.iloc[n_train:])[:, 1]
    return out


if __name__ == "__main__":
    run("protocol_stack", fit_predict)
