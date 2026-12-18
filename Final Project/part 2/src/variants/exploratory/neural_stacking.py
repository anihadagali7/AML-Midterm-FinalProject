"""Two CPU gates trained exclusively on trial-grouped predictions within each outer fit."""

from variants.exploratory.neural_stacking_bases import ROOT, EXPERTS

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from common import load, split
from models.features import phase_onehot, recency
from evaluation.score_v1 import controls, run, save
from common import pool_trial_phases
from evaluation.validation import components, loss

torch.set_num_threads(2)
SOURCES = ["mid_file13", "kt2_nn", "knowtext_cb", "program_tree", "program_year", "hint_lite"]
SEEDS = [7, 321, 1412]


def original(frame, rows, anchor):
    """Check that pooling this prior exactly reproduces 18 or 24."""
    mixed = rows.phase_detail.str.contains("/").to_numpy()
    hint = np.where(mixed, 0.0, 0.10 if anchor == "18" else 0.20)
    prior = np.column_stack([(1 - hint[:, None]) * [0.3875, 0.225, 0.0125, 0.225, 0.15], hint])
    z = logit(frame[SOURCES].clip(1e-5, 1 - 1e-5).to_numpy())
    return z, prior


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def inputs(rows, z, prior, transfer):
    mean = (z * prior).sum(axis=1, keepdims=True)
    diff = z - mean
    sd = np.sqrt((diff**2 * prior).sum(axis=1, keepdims=True))
    mixed = rows.phase_detail.str.contains("/").to_numpy()
    length = (np.log1p(rows.criteria.fillna("").str.len().to_numpy()) - 7.0) / 2
    context = np.column_stack([phase_onehot(rows), mixed, length, mean, sd])
    if transfer:
        # Shared function across any number of experts. No component IDs or labels.
        x = np.concatenate(
            [
                np.broadcast_to(context[:, None, :], (*z.shape, context.shape[1])),
                np.stack([z, diff, np.abs(diff), z * mean], axis=2),
            ],
            axis=2,
        )
    else:
        x = np.column_stack([context, z, diff, np.abs(diff)])
    return tensor(x.clip(-4, 4)), tensor(z), tensor(prior)


def mix(net, x, z, prior):
    raw = net(x)
    if raw.ndim == 3:
        raw = raw.squeeze(-1)
    # Bounded log-multipliers. A structural zero in the prior stays a zero.
    w = torch.softmax(torch.log(prior) + torch.tanh(raw), 1)
    return (z * w).sum(1), w


def train_gates(tr, z, transfer):
    x, zt, prior = inputs(tr, z, np.ones_like(z) / len(EXPERTS), transfer)
    y = tensor(tr.label.to_numpy(float, copy=True))
    # Halfway between phase balance and empirical frequencies, recency weighted.
    balance = len(tr) / (3 * tr.groupby("phase").ID.transform("size").to_numpy())
    weights = recency(tr) * (0.5 + 0.5 * balance)
    weights = tensor(weights / weights.mean())
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[-1], 12),
            nn.Tanh(),
            nn.Dropout(0.15),
            nn.Linear(12, 1 if transfer else len(EXPERTS)),
        )
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.015, weight_decay=0.04)
        for _ in range(60):
            optimizer.zero_grad()
            pred, w = mix(net, x, zt, prior)
            error = nn.functional.binary_cross_entropy_with_logits(pred, y, weight=weights)
            penalty = 0.025 * ((w - prior) ** 2).sum(1).mean()
            (error + penalty).backward()
            optimizer.step()
        nets.append(net.eval())
    return nets


@torch.no_grad()
def infer(nets, rows, z, prior, transfer):
    args = inputs(rows, z, prior, transfer)
    weights = torch.stack([mix(net, *args)[1] for net in nets]).mean(0).numpy()
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
    return pool_trial_phases((z * weights).sum(axis=1), rows), weights


def predict(name, tr, rows, frame, reference):
    assert "label" not in rows and set(tr.trial_id).isdisjoint(rows.trial_id)
    base = pd.read_csv(ROOT / f"{name}.csv")
    assert base.ID.equals(pd.concat([tr.ID, rows.ID], ignore_index=True))
    inside, outer = base.iloc[: len(tr)], base.iloc[len(tr) :]
    assert set(inside.fold) == {0, 1, 2} and outer.fold.eq(-1).all()
    assert inside.groupby(tr.trial_id.to_numpy()).fold.nunique().eq(1).all()
    train_z = inside[EXPERTS].to_numpy()
    test_z = outer[EXPERTS].to_numpy()
    adaptive = train_gates(tr, train_z, False)
    shared = train_gates(tr, train_z, True)
    fixed = pool_trial_phases(test_z.mean(axis=1), rows)
    gated, w = infer(adaptive, rows, test_z, np.ones_like(test_z) / len(EXPERTS), False)
    values = {"fixed_only": fixed, "gated_only": gated}
    metadata = pd.DataFrame(w, columns=EXPERTS)
    for anchor in ("18", "24"):
        for key, expert in [("fixed", fixed), ("gated", gated)]:
            values[key + "_" + anchor] = 0.85 * reference[anchor] + 0.15 * expert
        z, prior = original(frame, rows, anchor)
        np.testing.assert_allclose(
            pool_trial_phases((z * prior).sum(axis=1), rows),
            reference[anchor],
            atol=1e-12,
            rtol=0,
        )
        transferred, wt = infer(shared, rows, z, prior, True)
        values["transfer_" + anchor] = transferred
        for col, weight in zip(SOURCES, wt.T):
            metadata[f"{anchor}_{col}"] = weight
    metadata.assign(ID=rows.ID).to_csv(ROOT / f"weights_{name}.csv", index=False)
    for key, z in values.items():
        assert (
            np.isfinite(z).all() and pd.Series(z).groupby(rows.trial_id).nunique().max() == 1
        ), key
    return values


def main():
    diagnostics = []

    def callback(name, tr, rows, frame, old):
        print(name, flush=True)
        values = predict(name, tr, rows, frame, old)
        diagnostics.append(
            (name, rows.ID.to_numpy(), {"18": old["18"], "24": old["24"], **values})
        )
        return values

    result = run(callback)
    save(ROOT, result)
    scores, _, _, draws = result
    comparisons = []
    for key in scores.index:
        if key in ("15", "18", "19", "20", "23", "24"):
            continue
        refs = ["18", "24"]
        if key.startswith("gated_"):
            refs.append(key.replace("gated_", "fixed_"))
        for ref in refs:
            diff = draws[key] - draws[ref]
            comparisons.append(
                {
                    "model": key,
                    "ref": ref,
                    "score_diff": scores.loc[key, "score"] - scores.loc[ref, "score"],
                    "below_zero": (diff < 0).mean(),
                    "low": diff.quantile(0.025),
                    "high": diff.quantile(0.975),
                }
            )
    pd.DataFrame(comparisons).to_csv(ROOT / "paired.csv", index=False)
    # Ground truth joins only after fitting and outer scoring have completed.
    data = load()
    labels = pd.concat([data["train"], data["val"]]).set_index("ID")
    tables = []
    for name, ids, values in diagnostics:
        ev = labels.loc[ids].reset_index()
        scores_by_phase = loss(ev, values).groupby(ev.phase).mean().T
        scores_by_phase["loss"] = scores_by_phase.mean(axis=1)
        tables.append(scores_by_phase.assign(split=name))
    pd.concat(tables).rename_axis("model").to_csv(ROOT / "splits.csv")
    tr, test = split("test", data)
    frame = components("test", test, "full")
    old = controls(frame, test)
    output = predict("test", tr, test, frame, old)
    probs = pd.DataFrame(
        {k: expit(z) for k, z in {**output, "18": old["18"], "24": old["24"]}.items()}
    )
    assert probs.apply(lambda c: c.between(0, 1, inclusive="neither")).all().all()
    probs.assign(ID=test.ID).to_csv(ROOT / "test_probabilities.csv", index=False)
    print(scores.to_string())
    print(pd.DataFrame(comparisons).to_string())


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
