"""Shared data, splits, metric and prediction storage for Part 2 experiments.

Every model is a function fit_predict(train, ev, all_rows) -> {component_name: probabilities for ev}.
  train    labeled rows the model may learn from
  ev       rows to score (labels dropped before the call)
  all_rows every supplied row's features with labels removed (train+val+test); unsupervised steps
           such as vocabulary/IDF or embedding caches may use it, outcome labels never.
Splits:
  official   fit outcome_train (8,037) -> score outcome_val (1,013)            [model selection]
  w2007/09/11 pool train+val, fit start_year <= Y -> score Y+1..Y+2          [forward-in-time checks]
  test       fit train+val (9,050) -> predict outcome_test (1,500)           [Kaggle]
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
DATA = HERE.parent / "data"
PRED = HERE / "generated" / "refit"
SCORED = HERE / "submissions"
SAVE_DIR = HERE / "generated" / "submissions"
USE_REFIT = os.getenv("FINAL_USE_REFIT") == "1"
PHASES = ("I", "II", "III")
WINDOWS = {"w2007": 2007, "w2009": 2009, "w2011": 2011}
EVAL_SPLITS = ["official", *WINDOWS]


def load():
    """Keep labels in their own splits. The shared feature table never carries outcomes."""
    d = {s: pd.read_csv(DATA / f"outcome_{s}.csv") for s in ("train", "val", "test")}
    d["all"] = pd.concat([d["train"], d["val"], d["test"]], ignore_index=True).drop(
        columns="label"
    )
    return d


def split(name, d):
    """Use all labeled data only for the test refit. Each forward window has its own cutoff."""
    if name == "official":
        return d["train"], d["val"]
    if name == "test":
        return pd.concat([d["train"], d["val"]], ignore_index=True), d["test"]
    y = WINDOWS[name]
    pool = pd.concat([d["train"], d["val"]], ignore_index=True)
    tr = pool[pool.start_year <= y].reset_index(drop=True)
    ev = pool[pool.start_year.between(y + 1, y + 2)].reset_index(drop=True)
    assert not set(tr.trial_id) & set(ev.trial_id)
    return tr, ev


def phase_logloss(df, p):
    """Kaggle metric: mean of the per-phase log losses."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = df.label.to_numpy()
    losses = [
        -np.mean(y[m] * np.log(p[m]) + (1 - y[m]) * np.log(1 - p[m]))
        for m in (df.phase.eq(ph).to_numpy() for ph in PHASES)
    ]
    return float(np.mean(losses))


def run(model_name, fit_predict, splits=(*EVAL_SPLITS, "test"), overwrite=False):
    """Fit on each split, save every component's predictions to generated/refit/<component>/<split>.csv."""
    d = load()
    PRED.mkdir(exist_ok=True, parents=True)
    for s in splits:
        tr, ev = split(s, d)
        marker = PRED / f".done_{model_name}_{s}"
        if marker.exists() and not overwrite:
            print(f"[{model_name}] {s}: cached")
            continue

        t0 = time.time()
        out = fit_predict(tr, ev.drop(columns="label", errors="ignore"), d["all"])
        for comp, p in out.items():
            p = np.asarray(p, float)
            assert p.shape == (len(ev),) and np.isfinite(p).all(), comp
            (PRED / comp).mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"ID": ev.ID, "probability": p}).to_csv(
                PRED / comp / f"{s}.csv", index=False
            )

        # Mark the split complete only after every component has been written.
        marker.touch()
        msg = (
            ""
            if s == "test"
            else "  " + "  ".join(f"{c}={phase_logloss(ev, p):.4f}" for c, p in out.items())
        )
        print(f"[{model_name}] {s}: {time.time() - t0:.0f}s{msg}", flush=True)


def preds(component, s, d=None):
    """Load saved predictions aligned to the split's evaluation rows."""
    d = d or load()
    _, ev = split(s, d)
    if USE_REFIT:
        p = pd.read_csv(PRED / component / f"{s}.csv")
        column = "probability"
    else:
        # Both source recipes produced byte-identical probabilities on all five splits.
        column = "knowtext_cb" if component == "kt2_base" else component
        p = pd.read_csv(HERE / "predictions" / f"{s}.csv.gz", usecols=["ID", column])
    if not p.ID.equals(ev.ID.reset_index(drop=True)):
        raise ValueError(f"Prediction IDs do not match {component} on {s}")
    return p[column].to_numpy()


def score_table(components, d=None):
    """Phase-mean log loss for each component on each evaluation split, plus the window mean."""
    d = d or load()
    rows = []
    for c in components:
        r = {"component": c}
        for s in EVAL_SPLITS:
            if not USE_REFIT or (PRED / c / f"{s}.csv").exists():
                r[s] = phase_logloss(split(s, d)[1], preds(c, s, d))
        r["window_mean"] = (
            np.mean([r[w] for w in WINDOWS if w in r])
            if any(w in r for w in WINDOWS)
            else np.nan
        )
        rows.append(r)
    return pd.DataFrame(rows)


def pool_trial_phases(z, rows):
    """Pool observations of the same trial, favoring the earlier phase's estimate."""
    weights = rows.phase.map({"I": 3.0, "II": 1.0, "III": 0.2}).to_numpy()
    groups = rows.trial_id.to_numpy()
    weighted_sum = pd.Series(weights * z).groupby(groups).transform("sum").to_numpy()
    weight_sum = pd.Series(weights).groupby(groups).transform("sum").to_numpy()
    return np.where(pd.Series(groups).duplicated(keep=False), weighted_sum / weight_sum, z)


def export(name, probability, test, sample, destination=SAVE_DIR):
    """Check ID coverage, restore sample order and write one complete CSV atomically."""
    if (
        probability.shape != (len(test),)
        or not (np.isfinite(probability) & (probability > 0) & (probability < 1)).all()
    ):
        raise ValueError(f"Invalid probabilities for {name}")
    indexed = pd.Series(probability, index=test.ID)
    if (
        len(sample) != 1500
        or not (sample.ID.is_unique and indexed.index.is_unique)
        or set(sample.ID) != set(indexed.index)
    ):
        raise ValueError("Test IDs do not match the sample submission")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{name}.csv"
    out = sample.assign(label=sample.ID.map(indexed))
    temp = path.with_suffix(".csv.tmp")
    out.to_csv(temp, index=False, float_format="%.10f")
    temp.replace(path)
