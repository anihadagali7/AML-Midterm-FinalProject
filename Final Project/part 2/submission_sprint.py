"""Score and export the Part 2 sprint variants from ID-aligned predictions."""
import argparse
from functools import cache

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from common import DATA, EVAL_SPLITS, HERE, PHASES, WINDOWS, load, phase_logloss, preds, split


# The ledger rounds the saved submission's fitted weight to 0.695.
BASELINE_MIDTERM_WEIGHT = .6945185949154651
BASELINE = {"mid_file13": BASELINE_MIDTERM_WEIGHT, "knowtext_cb": 1 - BASELINE_MIDTERM_WEIGHT}
NEIGHBOR = {"mid_file13": .65, "knowtext_cb": .15, "kt2_nn": .20}
SAVE_DIR = HERE / "submissions"


def logit_blend(components, get):
    return sum(weight * get(component) for component, weight in components.items())


def pool_trial_phases(z, rows):
    """Pool observations of the same trial, favoring the earlier phase's estimate."""
    weights = rows.phase.map({"I": 3.0, "II": 1.0, "III": .2}).to_numpy()
    groups = rows.trial_id.to_numpy()
    weighted_sum = pd.Series(weights * z).groupby(groups).transform("sum").to_numpy()
    weight_sum = pd.Series(weights).groupby(groups).transform("sum").to_numpy()
    return np.where(pd.Series(groups).duplicated(keep=False), weighted_sum / weight_sum, z)


def fit_phase_blend(held, evaluation, get, components, prior):
    """Choose convex weights by phase, with a penalty for moving away from the reference blend."""
    held_trials = set(evaluation[held].trial_id)
    lookup = {}
    for phase in PHASES:
        inputs, labels, weights = [], [], []
        for name in EVAL_SPLITS:
            if name == held:
                continue
            rows = evaluation[name]
            mask = (rows.phase.eq(phase) & ~rows.trial_id.isin(held_trials)).to_numpy()
            inputs.append(np.column_stack([get(c, name)[mask] for c in components]))
            labels.append(rows.label.to_numpy()[mask])
            weights.append(np.full(mask.sum(), (1.25 if name == "official" else 1) / mask.sum()))
        x, y, w = np.vstack(inputs), np.concatenate(labels), np.concatenate(weights)
        w /= w.sum()

        def loss(weight):
            z = x @ weight
            return w @ (np.logaddexp(0, z) - y * z) + .025 * np.sum((weight - prior) ** 2)

        def gradient(weight):
            return x.T @ (w * (expit(x @ weight) - y)) + .05 * (weight - prior)

        result = minimize(loss, prior, jac=gradient, method="SLSQP", bounds=[(0, 1)] * len(prior),
                          constraints={"type": "eq", "fun": lambda w: w.sum() - 1}, options={"ftol": 1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        lookup[phase] = result.x
    return lookup


def apply_phase_blend(s, rows, get, components, weights):
    x = np.column_stack([get(c, s) for c in components])
    w = np.stack([weights[p] for p in rows.phase])
    return np.sum(x * w, axis=1)


def score(name, predict, evaluation):
    values = {s: phase_logloss(evaluation[s], predict(s)) for s in EVAL_SPLITS}
    return {"variant": name, **values, "window_mean": np.mean([values[s] for s in WINDOWS]),
            "all_mean": np.mean(list(values.values()))}


def export(name, probability, test, sample, destination=SAVE_DIR):
    if probability.shape != (len(test),) or not (np.isfinite(probability) & (probability > 0) & (probability < 1)).all():
        raise ValueError(f"Invalid probabilities for {name}")
    indexed = pd.Series(probability, index=test.ID)
    if len(sample) != 1500 or not (sample.ID.is_unique and indexed.index.is_unique) or set(sample.ID) != set(indexed.index):
        raise ValueError("Test IDs do not match the sample submission")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{name}.csv"
    out = sample.assign(label=sample.ID.map(indexed))
    temp = path.with_suffix(".csv.tmp")
    out.to_csv(temp, index=False, float_format="%.10f")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    data = load()
    evaluation = {s: split(s, data)[1] for s in [*EVAL_SPLITS, "test"]}

    @cache
    def get(component, split_name):
        p = preds(component, split_name, data)
        return logit(np.clip(p, 1e-5, 1 - 1e-5))

    def base(s, recipe=NEIGHBOR):
        return logit_blend(recipe, lambda c: get(c, s))

    components = (*NEIGHBOR, "mid_legacy01", "hint_lite", "kernel_pooled", "protocol_tree", "protocol_year")
    prior = np.array([NEIGHBOR.get(c, 0.0) for c in components])

    def phase_blend(s):
        weights = fit_phase_blend(s, evaluation, get, components, prior)
        if s == "test":
            print(pd.DataFrame(weights, index=components).round(4).to_string())
        return apply_phase_blend(s, evaluation[s], get, components, weights)

    def protocol(s):
        return .75 * base(s) + .15 * get("protocol_tree", s) + .10 * get("protocol_year", s)

    def temporal(s):
        rows = evaluation[s]
        return base(s) + .14 * (rows.phase.eq("III") & rows.phase_detail.eq("phase 3")).to_numpy()

    def programs(s):
        z = .75 * base(s) + .15 * get("program_tree", s) + .10 * get("program_year", s)
        return pool_trial_phases(z, evaluation[s])

    recipes = {
        "p2_02_semantic_neighbors": base,
        "p2_03_phase_blend": phase_blend,
        "p2_04_protocol_stack": protocol,
        "p2_05_shared_trial": lambda s: pool_trial_phases(base(s), evaluation[s]),
        "p2_06_phase3_uplift": temporal,
        "p2_07_program_history": programs,
    }
    metrics = [score("midterm_control", lambda s: expit(get("mid_file13", s)), evaluation),
               score("p2_01_submitted", lambda s: expit(base(s, BASELINE)), evaluation)]
    sample = pd.read_csv(DATA / "sample_submission.csv")
    for name, predict in recipes.items():
        metrics.append(score(name, lambda s: expit(predict(s)), evaluation))
        if not args.evaluate_only:
            destination = SAVE_DIR / "reserve" if name == "p2_03_phase_blend" else SAVE_DIR
            export(name, expit(predict("test")), evaluation["test"], sample, destination)
    table = pd.DataFrame(metrics)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    if not args.evaluate_only:
        table.to_csv(SAVE_DIR / "SPRINT_SCORES.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
