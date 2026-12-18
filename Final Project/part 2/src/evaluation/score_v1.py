"""Frozen Part 2 selection rule. All inputs are held-out losses, never leaderboard scores."""

import numpy as np
import pandas as pd
from common import PHASES, load
from evaluation.fixed_weights import changes
from evaluation.saved_inputs import check
from evaluation.splits import ALL, CV, GAPS, ROOT, TIME, folds
from evaluation.validation import components, loss, recipes
from scipy.sparse import coo_matrix

SEED = 20261106
DRAWS = 2000
PERIOD = np.array([0.25, 0.25, 0.50])
CHECKS = [*TIME, *GAPS, "official", "cv"]
CONTROLS = {
    "15": "reference",
    "18": "hint_single",
    "19": "late_half",
    "20": "confidence_single",
    "23": "hint_year",
    "24": "hint_20",
}


def controls(frame, rows):
    """Map the six original submission numbers to their held-out logits."""
    base = recipes(frame, rows, 0)["15"]
    old = changes(frame, rows, base, True, 0)
    return {key: old[name] for key, name in CONTROLS.items()}


def composite(delta):
    """Last dimension contains the eight checks, in CHECKS order."""
    if delta.shape[-1] != len(CHECKS) or not np.isfinite(delta).all():
        raise ValueError("Expected eight finite paired differences")
    # The most recent time window gets half the weight. The worst-split
    # penalty counts only increases in loss relative to submission 18.
    forward = delta[..., :3] @ PERIOD
    gap = delta[..., 3:6] @ PERIOD
    worst = np.maximum(0, delta.max(axis=-1))
    return forward, gap, worst, 0.4 * forward + 0.4 * gap + 0.2 * worst


def pool(records):
    if set(records) != set(ALL):
        raise ValueError("All 13 splits are required")
    groups = [records[k] for k in CHECKS[:-1]]
    for start in (0, 3):
        repeat = pd.concat([records[k] for k in CV[start : start + 3]], ignore_index=True)
        if not repeat.ID.is_unique or len(repeat) != 9050:
            raise ValueError("Incomplete grouped CV repeat")
        groups.append(repeat)
    if set(groups[-1].ID) != set(groups[-2].ID):
        raise ValueError("Mismatched CV populations")
    return groups


def evaluate(records):
    """One table per split with ID, trial_id, phase and a loss column per model."""
    groups = pool(records)
    names = groups[0].columns[3:]
    if (
        "18" not in names
        or not names.is_unique
        or any(not g.columns[3:].equals(names) for g in groups)
    ):
        raise ValueError("Every split must include the same models and reference 18")

    # Accumulate row counts and loss differences by trial, split and phase.
    # A single Poisson draw multiplies all appearances of each trial.
    trials = pd.Index(pd.concat([g.trial_id for g in groups]).unique())
    cells = [g[g.phase == p] for g in groups for p in PHASES]
    if any(c.empty for c in cells):
        raise ValueError("Missing phase")
    ids = trials.get_indexer(pd.concat([c.trial_id for c in cells]))
    width = len(names) + 1
    values = np.vstack(
        [np.column_stack((np.ones(len(c)), c[names].sub(c["18"], axis=0))) for c in cells]
    )
    cols = np.repeat(np.arange(len(cells)), [len(c) for c in cells])
    indices = (np.repeat(ids, width), (cols[:, None] * width + np.arange(width)).ravel())
    matrix = coo_matrix(
        (values.ravel(), indices), shape=(len(trials), len(cells) * width)
    ).tocsr()

    def measure(weights):
        sums = (matrix.T @ weights.T).T.reshape(-1, len(groups), len(PHASES), width)
        phase = sums[..., 1:] / sums[..., :1]
        split = phase.mean(axis=2)
        delta = np.concatenate(
            [split[:, :-2], split[:, -2:].mean(axis=1, keepdims=True)], axis=1
        )
        return delta.transpose(0, 2, 1), phase

    # Unit weights give the observed result. Resample entire trials for the interval.
    point, phase = measure(np.ones((1, len(trials))))
    delta = point[0]
    forward, gap, worst, score = composite(delta)
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(DRAWS // 100):
        weights = rng.poisson(1, size=(100, len(trials))).astype(float)
        samples.append(composite(measure(weights)[0])[-1])
    samples = np.vstack(samples)
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)

    table = pd.DataFrame(
        {
            "model": names,
            "forward": forward,
            "gap": gap,
            "worst": worst,
            "weakest": np.where(worst > 0, np.array(CHECKS)[delta.argmax(axis=1)], "none"),
            "score": score,
            "low": lo,
            "high": hi,
            "below_zero": (samples < 0).mean(axis=0),
        }
    ).set_index("model")
    table.loc["18", "below_zero"] = np.nan
    detail = pd.DataFrame(delta, columns=CHECKS, index=names).rename_axis("model")
    phases = pd.DataFrame(
        phase[0].reshape(len(cells), len(names)),
        columns=names,
        index=pd.MultiIndex.from_product(
            [[*CHECKS[:-1], "repeat0", "repeat1"], PHASES], names=["split", "phase"]
        ),
    )
    return table.sort_values("score"), detail, phases, pd.DataFrame(samples, columns=names)


def run(extra=None):
    """extra(name, train, unlabeled_rows, frame, controls) returns additional logits."""
    check()
    records = {}
    for name, (train, ev) in folds(load()).items():
        rows = ev.drop(columns="label")
        frame = components(name, rows, "full")
        values = controls(frame, rows)
        if extra is not None:
            new = extra(name, train, rows, frame, {k: v.copy() for k, v in values.items()})
            if set(new).intersection(values):
                raise ValueError("Cannot replace a control")
            values.update(new)
        records[name] = pd.concat([rows[["ID", "trial_id", "phase"]], loss(ev, values)], axis=1)
    return evaluate(records)


def save(dest, results):
    dest.mkdir(parents=True, exist_ok=True)
    for filename, table in zip(("scores", "checks", "phases"), results[:3], strict=True):
        table.to_csv(dest / f"{filename}.csv", float_format="%.10f")


if __name__ == "__main__":
    result = run()
    save(ROOT / "controls", result)
    print(result[0].to_string())
