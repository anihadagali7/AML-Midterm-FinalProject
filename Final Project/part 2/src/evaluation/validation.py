"""Validate the scored Part 2 recipes. No Kaggle scores or test labels are inputs."""

import argparse
import io
import subprocess

import numpy as np
import pandas as pd
from common import EVAL_SPLITS, HERE, PHASES, SCORED, load, pool_trial_phases, split
from evaluation.splits import ALL, CV, GAPS, ROOT, TIME, folds
from variants.criteria_match import signal
from variants.early_blends import BASELINE_MIDTERM_WEIGHT
from scipy.special import expit, logit
from submission_26 import base_ensemble, component_logits

ARCHIVE = "5f0c3304b7073dad3f36a9d1f46e630b840cdabb"
RUN = "part2/experiments/leaderboard_sprint/runs/4dc0f274d45bce9e"
SUBMITTED = ["01", "07", "11", "12", "15", "17"]


def archived(name, track, ev):
    prefix = "gaps/" if name in GAPS else ""
    path = f"{RUN}/{prefix}{track}/predictions/{name}/mix_legacy01_0.3.csv"
    raw = subprocess.check_output(["git", "show", f"{ARCHIVE}:{path}"], cwd=HERE)
    frame = pd.read_csv(io.BytesIO(raw))
    for key in ["ID", "trial_id", "phase", "label"]:
        assert frame[key].equals(ev[key])
    return frame.probability.to_numpy()


def read(path, ev):
    frame = pd.read_csv(path)
    assert frame.ID.is_unique and frame.ID.equals(ev.ID), path
    probs = frame.drop(columns="ID")
    if (
        not np.isfinite(probs.to_numpy()).all()
        or not probs.apply(lambda x: x.between(0, 1).all()).all()
    ):
        raise ValueError(f"Invalid probabilities in {path}")
    return probs


def components(name, ev, mode):
    """Align probabilities by ID. Official and test rows always use the original exports."""
    if mode == "saved" or name in ("official", "test"):
        return read(HERE / "predictions" / f"{name}.csv.gz", ev)
    if mode == "full":
        return read(HERE / "predictions" / "validation" / f"{name}.csv.gz", ev)
    parts = [
        read(ROOT / family / f"{name}.csv", ev) for family in ("mid", "program", "text", "hint")
    ]
    return pd.concat(parts, axis=1)


def recipes(frame, rows, delta, pool=True):
    """Reconstruct the Midterm control and the six earliest submissions on the logit scale."""
    x = component_logits(frame)
    mid, nn, text = (x[c] for c in ("mid_file13", "kt2_nn", "knowtext_cb"))
    hist = 0.6 * x["program_tree"] + 0.4 * x["program_year"]
    base = 0.65 * mid + 0.20 * nn + 0.15 * text

    def pooled(value):
        return pool_trial_phases(value, rows) if pool else value

    def program(w):
        return pooled((1 - w) * base + w * hist)

    mix = rows.phase_detail.str.contains("/").to_numpy()
    late = rows.phase_detail.eq("phase 2/phase 3").to_numpy()
    special = np.where(mix, program(0.5), 0.8 * program(0.2) + 0.2 * x["hint_lite"])
    history_step = pooled(base_ensemble(x))
    w = BASELINE_MIDTERM_WEIGHT
    return {
        "mid13": mid,
        "01": w * mid + (1 - w) * text,
        "07": program(0.25),
        "11": np.where(late, special - 0.50, 1.10 * special),
        "12": pooled(0.4375 * mid + 0.1875 * nn + 0.0625 * text + 0.3125 * hist),
        "15": history_step,
        "17": history_step + delta,
    }


def validate_test(data):
    train, ev = split("test", data)
    frame = components("test", ev, "saved")
    values = recipes(frame, ev, signal(train, ev))
    for key in SUBMITTED:
        (path,) = SCORED.glob(f"p2_{key}_*.csv")
        target = read(path, ev)
        np.testing.assert_allclose(expit(values[key]), target.label, atol=5.1e-11, rtol=0)
    return values


def loss(rows, values):
    """Compute stable binary log loss per row. Phase averaging happens in report()."""
    z = np.column_stack(list(values.values()))
    assert np.isfinite(z).all()
    return pd.DataFrame(np.logaddexp(0, z) - rows.label.to_numpy()[:, None] * z, columns=values)


def matched(test, rows, pooled, alone):
    """Use observed test design frequencies, including missing companion phases."""
    keys = [rows.phase, rows.phase_detail]
    counts = test.groupby(
        [test.phase, test.phase_detail, test.trial_id.duplicated(False)]
    ).size()
    cells = {True: pooled.groupby(keys).mean(), False: alone.groupby(keys).mean()}
    return sum(
        n * cells[paired].loc[ph, detail] / test.phase.eq(ph).sum()
        for (ph, detail, paired), n in counts.items()
    ) / len(PHASES)


def interval(groups, ref, reps=2000):
    """Shared trial-level Poisson weights across phases and repeats, as in Midterm."""
    trials = pd.Index(pd.concat([g[0].trial_id for g in groups]).unique())
    rng = np.random.default_rng(20261106)
    cells = []
    for rows, losses in groups:
        diff = losses.subtract(losses[ref], axis=0).to_numpy()
        for phase in PHASES:
            i = np.flatnonzero(rows.phase == phase)
            cells.append((trials.get_indexer(rows.trial_id.iloc[i]), diff[i]))
    samples = []
    for start in range(0, reps, 100):
        weights = rng.poisson(1.0, (min(100, reps - start), len(trials))).astype(float)
        batch = []
        for ids, delta in cells:
            w = weights[:, ids]
            batch.append((w @ delta) / w.sum(axis=1)[:, None].clip(1))
        samples.append(np.mean(batch, axis=0))
    q = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
    point = np.mean([d.mean(axis=0) for _, d in cells], axis=0)
    return pd.DataFrame(
        {"delta": point, "low": q[0], "high": q[1], "trials": len(trials)},
        index=groups[0][1].columns,
    )


def report(records, test, dest, ref, bootstrap=True):
    """Average loss across phases within each split, then across splits in each suite."""
    dest.mkdir(exist_ok=True, parents=True)
    by_split, mix, groups = {}, {}, {}
    for name, (rows, pooled, alone) in records.items():
        by_split[name] = pooled.groupby(rows.phase).mean().T
        if not name.startswith("group_"):
            mix[name] = matched(test, rows, pooled, alone)
            groups[name] = (rows, pooled)
    # Concatenate the three folds before averaging. Otherwise smaller folds
    # would receive the same weight as larger folds within a phase.
    if set(CV) <= records.keys():
        for r in range(2):
            subset = [records[s] for s in CV[3 * r : 3 * r + 3]]
            rows, pooled, alone = [
                pd.concat(items, ignore_index=True) for items in zip(*subset)
            ]
            assert rows.ID.is_unique and len(rows) == 9050
            key = f"repeat{r}"
            groups[key] = (rows, pooled)
            by_split[key] = pooled.groupby(rows.phase).mean().T
            mix[key] = matched(test, rows, pooled, alone)

    # Retain per-phase losses so a gain in one phase cannot hide a regression in another.
    table = pd.concat(by_split, names=["split", "model"])
    table["loss"] = table.mean(axis=1)
    table.to_csv(dest / "splits.csv", float_format="%.9f")
    suites = {
        "official": ["official"],
        "forward": TIME if TIME[0] in groups else EVAL_SPLITS[1:],
        "gap": GAPS,
        "cv": ["repeat0", "repeat1"],
    }
    scores, uncertainty, phases, vs18 = {}, {}, {}, {}
    for key, names in suites.items():
        if not set(names) <= groups.keys():
            continue
        series = pd.concat([by_split[s].mean(axis=1) for s in names], axis=1)
        scores[key] = series.mean(axis=1)
        if key in ("forward", "gap"):
            scores[key + "_worst"] = series.max(axis=1)
        scores[key + "_matched"] = sum(mix[s] for s in names) / len(names)
        phases[key] = sum(by_split[s] for s in names) / len(names)
        if bootstrap:
            ci = interval([groups[s] for s in names], ref)
            np.testing.assert_allclose(ci.delta, scores[key] - scores[key].loc[ref], atol=1e-12)
            uncertainty[key] = ci
            if "hint_single" in scores[key]:
                vs18[key] = interval([groups[s] for s in names], "hint_single")
                np.testing.assert_allclose(
                    vs18[key].delta, scores[key] - scores[key].loc["hint_single"], atol=1e-12
                )

    result = pd.DataFrame(scores).rename_axis("model")
    result.to_csv(dest / "summary.csv", float_format="%.9f")
    pd.concat(phases, names=["suite", "model"]).to_csv(dest / "phases.csv", float_format="%.9f")
    if uncertainty:
        pd.concat(uncertainty, names=["suite", "model"]).to_csv(
            dest / "paired.csv", float_format="%.9f"
        )
    if vs18:
        pd.concat(vs18, names=["suite", "model"]).to_csv(
            dest / "paired_vs_18.csv", float_format="%.9f"
        )
    print(result.round(6).to_string())
    return result


def benchmark(mode, bootstrap=True):
    data = load()
    validate_test(data)
    pairs = folds(data)
    records = {}
    for name in EVAL_SPLITS if mode == "saved" else ALL:
        tr, ev = split(name, data) if mode == "saved" else pairs[name]
        assert set(tr.trial_id).isdisjoint(ev.trial_id)
        if mode == "archive":
            values = {
                track: logit(archived(name, track, ev)) for track in ("published", "strict")
            }
            pooled = alone = loss(ev, values)
        else:
            frame = components(name, ev, mode)
            delta = signal(tr, ev.drop(columns="label"))
            pooled, alone = [
                loss(ev, recipes(frame, ev.drop(columns="label"), delta, flag))
                for flag in (True, False)
            ]
            if mode == "saved":
                old = pd.read_csv(HERE / "results/variants.csv")
                for key in SUBMITTED:
                    (expected,) = old.loc[old.variant.str.startswith("p2_" + key + "_"), name]
                    np.testing.assert_allclose(
                        pooled[key].groupby(ev.phase).mean().mean(), expected, atol=6e-9
                    )
        records[name] = ev, pooled, alone
    ref = "published" if mode == "archive" else "15"
    result = report(records, data["test"], ROOT / mode, ref, bootstrap)
    if mode == "archive":
        for track in ("strict", "published"):
            csv = subprocess.check_output(
                ["git", "show", f"{ARCHIVE}:{RUN}/summary_{track}.csv"], cwd=HERE
            )
            saved = pd.read_csv(io.BytesIO(csv), index_col="model").loc["mix_legacy01_0.3"]
            np.testing.assert_allclose(
                result.loc[
                    track, ["official", "forward", "forward_worst", "gap", "gap_worst", "cv"]
                ],
                saved[
                    ["official", "temporal", "worst", "gap_mean", "gap_worst", "cv"]
                ].to_numpy(float),
                rtol=0,
                atol=1e-12,
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["saved", "archive", "full", "refit"])
    parser.add_argument("--quick", action="store_true", help="Skip paired intervals.")
    args = parser.parse_args()
    benchmark(args.mode, not args.quick)
