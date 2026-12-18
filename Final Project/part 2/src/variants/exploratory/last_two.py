"""Compare activity vs file 26 and estimate the effect of absent phase rows separately."""

import argparse
import hashlib
from functools import cache

import numpy as np
import pandas as pd
from scipy.special import expit

from common import DATA, load, split
from models.companion_refit import DEST as COMPANION, swap_phase
from variants.exploratory.program_activity import DEST
from models.knowledge import entity_keys
from evaluation.score_v1 import DRAWS, SEED, controls, run, save
from common import export, pool_trial_phases
from evaluation.validation import components, loss, recipes
from evaluation.splits import CV, GAPS, TIME, folds

HASH26 = "299d51463f4d855ea4ea864e75096dadc5094ea87efd497f9e48b55d3f593bad"


@cache
def programs():
    rows = load()["all"].drop_duplicates("trial_id")
    out = {}
    for trial, row in zip(rows.trial_id, entity_keys(rows)):
        drugs = {
            d
            for d in row["drug"] | row["matched_drug"]
            if "placebo" not in d and d != "control"
        }
        out[trial] = {(d, i) for d in drugs for i in row["disease"] | row["icd3"]}
    return out


def predict(name, train, rows, frame, old):
    assert "label" not in rows and set(train.trial_id).isdisjoint(rows.trial_id)
    p = programs()
    seen = set().union(*(p[t] for t in train.trial_id.unique()))
    novel = np.array([seen.isdisjoint(p[t]) for t in rows.trial_id])
    base = np.where(novel, old["24"], old["18"])
    model = pd.read_csv(DEST / f"{name}.csv")
    assert model.ID.equals(rows.ID)
    original = 0.95 * base + 0.05 * model.earlier.to_numpy()
    mixed = rows.phase_detail.str.contains("/").to_numpy()
    raw = recipes(frame, rows, 0, pool=False)["15"]
    solo = 0.95 * raw + 0.05 * model.earlier.to_numpy()
    np.testing.assert_allclose(
        pool_trial_phases(solo, rows)[mixed], original[mixed], atol=1e-12
    )
    return {
        "26": original,
        "masked": np.where(mixed, solo, original),
        "history15": 0.85 * base + 0.15 * model.earlier.to_numpy(),
        "activity15": 0.85 * base + 0.15 * model.activity.to_numpy(),
    }


def activity_test():
    def callback(*args):
        values = predict(*args)
        del values["masked"]
        return values

    result = run(callback)
    save(DEST, result)
    scores, checks, _, draws = result
    np.testing.assert_allclose(scores.loc["26", "score"], -0.0006340752644, atol=1e-10)
    pairs = []
    for model, control in [
        ("activity15", "26"),
        ("activity15", "history15"),
        ("history15", "26"),
    ]:
        d = draws[model] - draws[control]
        pairs.append(
            {
                "model": model,
                "control": control,
                "delta": scores.loc[model, "score"] - scores.loc[control, "score"],
                "low": d.quantile(0.025),
                "high": d.quantile(0.975),
                "wins": (d < 0).mean(),
            }
        )
    paired = pd.DataFrame(pairs)
    paired.to_csv(DEST / "paired.csv", index=False)
    print(scores.round(7).to_string(), paired.round(7).to_string(index=False), sep="\n")
    print(checks.sub(checks.loc["26"]).loc[["activity15", "history15"]].round(6).to_string())


def masked_test(data):
    # All labeled mixed-phase rows have companions. Emulate a missing phase at
    # scoring time. Test frequencies determine cell weights, never fit weights.
    test = data["test"]
    missing = test.phase_detail.str.contains("/") & ~test.trial_id.duplicated(False)
    counts = test[missing].groupby(["phase_detail", "phase"]).size()
    assert counts.sum() == 140 and test.phase.value_counts().eq(500).all()
    values = {}
    for name, (train, ev) in folds(data).items():
        rows = ev.drop(columns="label")
        frame = components(name, rows, "full")
        preds = predict(name, train, rows, frame, controls(frame, rows))
        losses = loss(ev, preds)
        mixed = rows.phase_detail.str.contains("/")
        assert mixed.equals(rows.trial_id.duplicated(False))
        assert ev.groupby("trial_id").label.nunique().max() == 1
        values[name] = rows.loc[mixed, ["trial_id", "phase_detail", "phase"]].assign(
            delta=losses["26"] - losses["masked"]
        )
    # Mean losses across the two CV repeats for each trial-phase.
    values["cv"] = (
        pd.concat([values[s] for s in CV])
        .groupby(["trial_id", "phase_detail", "phase"], as_index=False)
        .delta.mean()
    )
    summary, cells = [], []
    for name in ["official", *TIME, *GAPS, "cv"]:
        frame = values[name]
        rng = np.random.default_rng(SEED)
        draws = np.zeros(DRAWS)
        point = 0
        for detail, block in frame.groupby("phase_detail"):
            pivot = block.pivot(index="trial_id", columns="phase", values="delta")
            assert pivot.notna().all().all() and len(pivot.columns) == 2
            weights = counts.loc[detail].reindex(pivot.columns) / len(test)
            # One stratified resample of entire pairs per design. Both directions
            # of masking use the same sampled trials, even in small cells.
            contrib = (pivot @ weights).to_numpy()
            point += contrib.mean()
            draws += rng.choice(contrib, size=(DRAWS, len(contrib))).mean(axis=1)
            for phase in pivot:
                cells.append(
                    {
                        "split": name,
                        "design": detail,
                        "observed": phase,
                        "n": len(pivot),
                        "test_rows": counts[detail, phase],
                        "loss_delta": pivot[phase].mean(),
                        "contribution": pivot[phase].mean() * weights[phase],
                    }
                )
        summary.append(
            {
                "split": name,
                "trials": frame.trial_id.nunique(),
                "delta": point,
                "low": np.quantile(draws, 0.025),
                "high": np.quantile(draws, 0.975),
                "wins": (draws < 0).mean(),
            }
        )
    table = pd.DataFrame(summary)
    table.to_csv(DEST / "masked.csv", index=False)
    pd.DataFrame(cells).to_csv(DEST / "masked_cells.csv", index=False)
    print(table.round(7).to_string(index=False))


def test_export(data, companion):
    train, test = split("test", data)
    frame = components("test", test, "full")
    pred = predict("test", train, test, frame, controls(frame, test))
    sample = pd.read_csv(DATA / "sample_submission.csv")
    dest = DEST / "candidates"

    def write(key, z):
        export(key, expit(z), test, sample, dest)
        path = dest / f"{key}.csv"
        df = pd.read_csv(path)
        assert df.ID.equals(sample.ID) and df.label.between(0, 1, inclusive="neither").all()
        prob = df.set_index("ID").loc[test.ID].label.to_numpy()
        assert pd.Series(prob).groupby(test.trial_id).nunique().max() == 1
        np.testing.assert_allclose(prob, expit(z), rtol=0, atol=5.1e-11)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        delta = abs(expit(z) - expit(pred["26"]))
        print(
            key, digest, "changed, mean, max", (delta > 1e-10).sum(), delta.mean(), delta.max()
        )
        return digest

    digest = write("replay26", pred["26"])
    if digest != HASH26:
        raise ValueError("Reconstructed submission 26 differs from the scored file")
    write("program_activity", pred["activity15"])
    if not companion:
        return
    other = pd.read_csv(COMPANION / "other_phase.csv")
    swapped = swap_phase(test)
    assert other.ID.equals(test.ID) and other.phase.equals(swapped.phase)
    raw = recipes(frame, test, 0, pool=False)["15"]
    # Apply only the difference between the phase views. The 5% trial model
    # predicts once per trial, so the adjustment applies to the remaining 95%.
    missing = test.phase_detail.str.contains("/") & ~test.trial_id.duplicated(False)
    view = pd.concat([test, swapped[missing]], ignore_index=True)
    z = np.r_[raw, other.logit[missing]]
    combined = pool_trial_phases(z, view)[: len(test)]
    out = pred["26"].copy()
    out[missing] += 0.95 * (combined[missing] - raw[missing])
    assert np.array_equal(out[~missing], pred["26"][~missing])
    write("phase_companion", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--companion", action="store_true", help="Also export after companion_refit.py"
    )
    args = parser.parse_args()
    data = load()
    activity_test()
    masked_test(data)
    test_export(data, args.companion)
