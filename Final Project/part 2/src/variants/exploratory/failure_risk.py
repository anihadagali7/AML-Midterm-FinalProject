"""Part 2 protocol risk experiment. Only the trial's binary outcome supervises fitting."""

import os

for name in (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[name] = "2"

from functools import cache
import re
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import HERE
from models.features import recency
from evaluation.score_v1 import CONTROLS, PERIOD, run, save
from evaluation.splits import ALL, GAPS, TIME

ROOT = HERE / "generated/failure_risk"
BASE = [
    "phase_detail",
    "criteria",
    "diseases_cleaned",
    "drugs",
    "matched_drugs",
    "drug_targets",
]
PATTERNS = {
    "burden": {
        "threshold": r"(?:[<>≤≥]=?|\bat (?:least|most)\b|\b(?:greater|less|more) than\b)",
        "range": r"\b\d+(?:\.\d+)?\s*(?:to|[-–])\s*\d+(?:\.\d+)?\b",
        "duration": r"\b\d+\s*[- ]?\s*(?:hours?|days?|weeks?|months?|years?)\b",
        "tests": r"\b(?:biops\w+|mri|imaging|endoscop\w+|ct scan|ultrasound|x-ray|echocardiogram)\b",
        "travel": r"\b(?:resid\w+|distance|travel\w*|transportation|commut\w+|geograph\w+)\b",
        "compliance": r"\b(?:willing\w*|unable|able|agree\w*|comply|compliance|adher\w*|commit\w*)\b",
        "visits": r"\b(?:visits?|appointments?|follow[- ]?ups?|return to|clinic attendance)\b",
        "screening": r"\b(?:screening|wash[- ]?out|run[- ]?in|lead[- ]?in|fasting|randomi[zs]ation)\b",
        "restrictions": r"\b(?:must|cannot|may not|prohibit\w*|required|without|unless|except)\b",
        "caregiver": r"\b(?:guardian|caregiver|parental|legal representative|study partner)\b",
        "language": r"\b(?:literacy|read and write|language|fluent|english|spanish)\b",
    },
    "clinical": {
        "history": r"\b(?:prior|previous|previously|pretreated|already treated|failed|failure of)\b",
        "line": r"\b(?:lines? of|first[- ]line|second[- ]line|treatment[- ]na.ve|untreated)\b",
        "severity": r"\b(?:metasta\w+|relaps\w+|refractory|progressive|unresectable|advanced|stage (?:iii|iv|[34]))\b",
        "performance": r"\b(?:ecog|karnofsky|life expectancy|performance status|recist|measurable disease)\b",
        "biomarker": r"\b(?:histolog\w+|cytolog\w+|mutation\w*|biomarker\w*|receptor\w*|genotyp\w+|expression)\b",
        "therapies": r"\b(?:chemotherapy|radiotherapy|immunotherapy|transplant\w*|radiation|surgery)\b",
        "labs": r"\b(?:bilirubin|platelets?|neutrophils?|hemoglobin|creatinine|transaminases?|uln|ast|alt)\b",
        "cardiac": r"\b(?:cardi\w*|qtc?|arrhythmia\w*|infarction|hypertension|angina|heart|ecg)\b",
        "organ": r"\b(?:cirrhosis|kidney|renal|hepatic|liver|pulmonary|dialysis)\b",
        "infection": r"\b(?:infection\w*|hepatitis|hiv|tuberculosis|immunodeficien\w+)\b",
        "toxicity": r"\b(?:toxic\w+|hypersensitiv\w+|allerg\w+|contraindica\w+|intoleran\w+)\b",
        "pregnancy": r"\b(?:pregnan\w+|contracept\w*|childbearing|breast[- ]?feeding|lactat\w*)\b",
        "drug_safety": r"\b(?:concomitant|anticoagula\w*|inhibitors?|inducers?|interactions?|steroids?)\b",
    },
}
REGEX = {k: {f: re.compile(pattern) for f, pattern in v.items()} for k, v in PATTERNS.items()}


@cache
def extract(criteria):
    """Fixed text transform, cached only by raw eligibility text."""
    parts = re.split(r"\b(exclusion criteria)\s*:?", criteria.lower(), maxsplit=1)
    inc, marker, exc = parts if len(parts) == 3 else (parts[0], "", "")
    result = {"burden_marker": float(bool(marker))}
    for section, text in [("in", inc), ("ex", exc)]:
        parts = [x.strip() for x in re.split(r"\n\s*\n", text) if x.strip()]
        line = " ".join(text.split())
        n_words = len(line.split())
        result["basic_" + section + "_length"] = np.log1p(n_words)
        result["basic_" + section + "_items"] = np.log1p(len(parts))
        result["burden_" + section + "_words_per_item"] = np.log1p(n_words / max(1, len(parts)))
        for block, patterns in REGEX.items():
            hits = [len(rx.findall(line)) for rx in patterns.values()]
            prefix = block + "_" + section + "_"
            result.update({prefix + key: np.log1p(count) for key, count in zip(patterns, hits)})
            result[prefix + "breadth"] = sum(count > 0 for count in hits)
            result[prefix + "density"] = sum(hits) / (50 + n_words)
    return result


def designs(tr, ev):
    # Restrict inputs to fields available before outcomes. Each trial contributes once.
    rows = pd.concat([tr[BASE], ev[BASE]], ignore_index=True).fillna("")
    n = len(tr)
    phases = OneHotEncoder(handle_unknown="ignore").fit(rows.iloc[:n][["phase_detail"]])
    phase = phases.transform(rows[["phase_detail"]])
    common = [phase * 1.5]
    for names in (["criteria"], ["diseases_cleaned", "drugs", "matched_drugs", "drug_targets"]):
        text = rows[names].agg(" ".join, axis=1)
        vectorizer = TfidfVectorizer(
            sublinear_tf=True, min_df=3, ngram_range=(1, 2), max_features=30000
        )
        vectorizer.fit(text.iloc[:n])
        common.append(vectorizer.transform(text))
    raw = pd.DataFrame([extract(s) for s in rows.criteria])
    blocks = {}
    for group in ("basic", "burden", "clinical"):
        features = raw.filter(regex=f"^{group}_")
        z = StandardScaler().fit(features.iloc[:n]).transform(features).clip(-4, 4)
        # Shrink coefficients on specialty terms and shrink phase deviations more.
        interactions = (phase.toarray()[:, :, None] * z[:, None, :]).reshape(len(rows), -1)
        blocks[group] = csr_matrix(np.column_stack([0.08 * z, 0.04 * interactions]))
    return hstack(common + [blocks["basic"]], format="csr"), blocks


def fit(train, rows):
    if "label" in rows or train.trial_id.isin(rows.trial_id).any():
        raise ValueError("Holdout must exclude outcomes and all fitting trials")
    assert train.groupby("trial_id").label.nunique().max() == 1
    tr, ev = (df.drop_duplicates("trial_id") for df in (train, rows))
    base, blocks = designs(tr, ev)
    weights = recency(tr)
    output = {}
    for key, added in [
        ("text", []),
        ("burden", ["burden"]),
        ("clinical", ["clinical"]),
        ("both", ["burden", "clinical"]),
    ]:
        x = hstack([base, *(blocks[k] for k in added)], format="csr")
        model = LogisticRegression(C=2.0, solver="liblinear", max_iter=300, random_state=71)
        model.fit(x[: len(tr)], tr.label, sample_weight=weights)
        assert model.n_iter_.max() < model.max_iter
        logits = model.decision_function(x[len(tr) :])
        output[key] = pd.Series(logits, index=ev.trial_id).loc[rows.trial_id].to_numpy()
    return output


def candidates(scores, controls):
    result = {}
    for ref in ("18", "24"):
        base = controls[ref]
        # Isolate the change from explicit features while limiting the largest perturbations.
        for key in ("burden", "clinical", "both"):
            shift = np.clip(scores[key] - scores["text"], -0.6, 0.6)
            result[f"{ref}_{key}_delta"] = base + 0.25 * shift
        for key in ("text", "both"):
            result[f"{ref}_{key}_blend"] = 0.90 * base + 0.10 * scores[key]
    return result


def evaluate(replay=False):
    ROOT.mkdir(parents=True, exist_ok=True)
    checks = []

    def callback(name, train, rows, frame, controls):
        path = ROOT / (name + ".csv")
        assert "label" not in rows and set(train.trial_id).isdisjoint(rows.trial_id)
        if replay:
            saved = pd.read_csv(path, float_precision="round_trip")
            assert rows.ID.equals(saved.ID)
            values = {key: saved[key].to_numpy() for key in saved if key != "ID"}
        else:
            values = fit(train, rows)
            pd.DataFrame({"ID": rows.ID, **values}).to_csv(path, index=False)
        extra = candidates(values, controls)
        data = pd.DataFrame(dict(trial_id=rows.trial_id, **values, **extra))
        assert np.isfinite(data.drop(columns="trial_id")).all().all()
        assert data.groupby("trial_id").nunique().max().max() == 1
        checks.append([name, train.trial_id.nunique(), rows.trial_id.nunique(), len(rows)])
        print(name, "done", flush=True)
        return {**values, **extra}

    results = run(callback)
    assert {r[0] for r in checks} == set(ALL)
    score, _, phases, boot = results
    reference = (
        pd.read_csv(HERE / "results/validation/score_v1/scores.csv", dtype={"model": str})
        .set_index("model")
        .loc[list(CONTROLS)]
    )
    np.testing.assert_allclose(score.loc[reference.index, "score"], reference.score, atol=1e-9)
    save(ROOT, results)
    summary = {}
    for suite, names, weights in [
        ("official", ["official"], [1.0]),
        ("forward", TIME, PERIOD),
        ("gap", GAPS, PERIOD),
        ("cv", ["repeat0", "repeat1"], [0.5, 0.5]),
    ]:
        summary[suite] = sum(
            w * phases.loc[name] for name, w in zip(names, weights, strict=True)
        )
    pd.concat(summary, names=["suite", "phase"]).to_csv(
        ROOT / "phase_summary.csv", float_format="%.10f"
    )
    pd.DataFrame(
        checks, columns=["split", "training_trials", "evaluation_trials", "rows"]
    ).to_csv(ROOT / "counts.csv", index=False)
    pairs = []
    for key in score.index:
        for compared in ["18", "24", "text"] + (
            [key[:2] + "_text_blend"] if key.endswith("_both_blend") else []
        ):
            d = boot[key] - boot[compared]
            lo, hi = np.quantile(d, [0.025, 0.975])
            pairs.append(
                (
                    key,
                    compared,
                    score.loc[key, "score"] - score.loc[compared, "score"],
                    (d < 0).mean(),
                    lo,
                    hi,
                )
            )
    pd.DataFrame(pairs, columns=["model", "reference", "delta", "win", "lo", "hi"]).to_csv(
        ROOT / "paired.csv", index=False, float_format="%.10f"
    )
    print(score.to_string())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    evaluate(parser.parse_args().replay)
