"""Trial similarity model with protocol, indication and treatment interactions."""
import os

for var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "4")

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from common import run
from knowledge import entity_keys


def tfidf(text, n_train, **options):
    vectorizer = TfidfVectorizer(dtype=np.float32, sublinear_tf=True, min_df=2, **options)
    vectorizer.fit(text[:n_train])
    return vectorizer.transform(text)


def kernel_features(rows, n_train, n_landmarks=1400):
    entities = entity_keys(rows)
    disease = [" ".join(sorted(r["disease"] | r["icd3"])) for r in entities]
    treatment = [" ".join(sorted(r["drug"] | r["matched_drug"] | r["target"])) for r in entities]
    matrices = (
        tfidf(rows.criteria.fillna("").tolist(), n_train, ngram_range=(1, 2), max_features=65_000),
        tfidf(disease, n_train, analyzer="char_wb", ngram_range=(3, 5), max_features=30_000),
        tfidf(treatment, n_train, analyzer="char_wb", ngram_range=(3, 5), max_features=40_000),
        tfidf(rows.drug_smiles.fillna("").tolist(), n_train, analyzer="char", ngram_range=(3, 5), max_features=30_000),
    )
    landmarks = np.random.default_rng(645).choice(n_train, min(n_landmarks, n_train), replace=False)
    protocol, indication, drug, chemistry = [(matrix @ matrix[landmarks].T).toarray() for matrix in matrices]
    treatment = .78 * drug + .22 * chemistry
    similarity = .37 * protocol + .27 * indication + .36 * treatment
    kernel = (
        .42 * similarity + .30 * similarity**2
        + .10 * protocol * indication + .10 * protocol * treatment + .08 * indication * treatment
    )
    phase = rows.phase.to_numpy()
    kernel *= .78 + .22 * (phase[:, None] == phase[landmarks])
    basis = kernel[landmarks]
    basis.flat[:: len(basis) + 1] += 1e-4
    lower = cholesky(basis, lower=True)
    return normalize(solve_triangular(lower, kernel.T, lower=True).T)


def fit_predict(train, ev, _all_rows):
    rows = pd.concat([train.drop(columns="label"), ev], ignore_index=True)
    x = kernel_features(rows, len(train))
    phases = np.column_stack([rows.phase.eq(phase) for phase in ("I", "II", "III")])
    x = np.column_stack([x, phases])
    year = train.start_year.fillna(train.start_year.median()).to_numpy()
    out = {}
    for name, tau, c in (("kernel_recent", 2.4, 3.0), ("kernel_pooled", 5.0, 3.0), ("kernel_flexible", 3.0, 10.0)):
        weight = np.exp((year - year.max()) / tau)
        weight /= weight.mean()
        model = LogisticRegression(C=c, max_iter=250)
        model.fit(x[:len(train)], train.label, sample_weight=weight)
        out[name] = model.predict_proba(x[len(train):])[:, 1]
    return out


if __name__ == "__main__":
    run("interaction_kernel", fit_predict)
