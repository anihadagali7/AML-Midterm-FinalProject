"""Trial–entity graph experiment. Run from Part 2 after building the PubMedBERT cache."""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from scipy.special import logit
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from common import HERE, load
from models.features import embeddings, recency
from models.knowledge import entity_keys
from evaluation import score_v1

DEST = HERE / "generated/graph_neural"
SEEDS = (71, 157, 313)
EPOCHS = 32
WIDTH = 48
TYPES = ("drug", "indication", "target")
PHASES = (
    "early phase 1",
    "phase 1",
    "phase 1/phase 2",
    "phase 2",
    "phase 2/phase 3",
    "phase 3",
)


class Relation:
    """For each receiver, average the other training trials connected via a shared entity."""

    def __init__(self, keys, n):
        vocab = {k: j for j, k in enumerate(sorted(set().union(*keys[:n])))}
        edges = [(i, vocab[k]) for i, ks in enumerate(keys) for k in sorted(ks) if k in vocab]
        row, col = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
        degree = np.bincount(col[row < n], minlength=len(vocab))
        others = degree[col] - (row < n)
        keep = others > 0
        self.size = len(vocab)
        self.row = torch.from_numpy(row[keep])
        self.col = torch.from_numpy(col[keep])
        self.n_send = int((self.row < n).sum())
        support = np.bincount(row[keep], minlength=len(keys))
        self.scale = torch.tensor(1 / (others[keep] * support[row[keep]]), dtype=torch.float32)[
            :, None
        ]
        self.counts = np.column_stack(
            [
                np.log1p([len(ks) for ks in keys]),
                np.log1p(support),
                np.log1p(np.bincount(row, others, minlength=len(keys))),
            ]
        )

    def propagate(self, x):
        # Trial nodes send only from the training fold. Remove self messages.
        n = self.n_send
        pooled = x.new_zeros((self.size, x.shape[1]))
        pooled.index_add_(0, self.col[:n], x.index_select(0, self.row[:n]))
        messages = pooled.index_select(0, self.col)
        messages[:n] -= x.index_select(0, self.row[:n])
        return torch.zeros_like(x).index_add_(0, self.row, messages * self.scale)


class GraphNet(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Dropout(0.2), nn.Linear(width, WIDTH), nn.LayerNorm(WIDTH), nn.GELU()
        )
        self.phase = nn.Embedding(len(PHASES), WIDTH)
        self.send = nn.Linear(WIDTH, 3 * 12)
        self.readout = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(WIDTH + 36, 32),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(32, 1),
        )

    def forward(self, x, phase, relations, graph):
        h = self.encode(x) + 0.4 * self.phase(phase)
        messages = self.send(h).chunk(len(TYPES), 1)
        blocks = [
            r.propagate(m) if graph else torch.zeros_like(m)
            for r, m in zip(relations, messages, strict=True)
        ]
        return self.readout(torch.cat([h, *blocks], dim=1)).flatten()


def prepare():
    # Cache raw features by ID only. Scaling, PCA, vocabulary and graph are fold-specific.
    rows = load()["all"]
    blocks, counts = embeddings(rows.ID)
    terms = {}
    for trial, ks in zip(rows.trial_id, entity_keys(rows), strict=True):
        if trial not in terms:
            terms[trial] = {k: set() for k in TYPES}
        terms[trial]["drug"].update(
            k for k in ks["drug"] | ks["matched_drug"] if "placebo" not in k and k != "control"
        )
        terms[trial]["indication"].update(ks["disease"] | ks["icd3"])
        terms[trial]["target"].update(ks["target"])
    return pd.Index(rows.ID), blocks, counts, terms


def design(train, ev, cache):
    if "label" in ev or not set(train.trial_id).isdisjoint(ev.trial_id):
        raise ValueError("Expected unlabeled queries and disjoint trial IDs")
    if train.groupby("trial_id").label.nunique().max() != 1:
        raise ValueError("Conflicting outcomes per trial")
    # One node per trial. Paired rows share the same inputs and outcome.
    fit = train.drop_duplicates("trial_id")
    n = len(fit)
    nodes = pd.concat(
        [fit.drop(columns="label"), ev.drop_duplicates("trial_id")], ignore_index=True
    )
    indexes, blocks, counts, terms = cache
    ids = indexes.get_indexer(nodes.ID)
    assert min(ids) >= 0
    relations = [Relation([terms[t][kind] for t in nodes.trial_id], n) for kind in TYPES]
    parts = [counts[ids]] + [r.counts for r in relations]
    for block in blocks.values():
        pca = PCA(32, svd_solver="randomized", iterated_power=3, random_state=123)
        pca.fit(block[ids[:n]])
        parts.append(pca.transform(block[ids]))
    raw = np.column_stack(parts)
    x = StandardScaler().fit(raw[:n]).transform(raw).clip(-5, 5)
    phase = pd.Categorical(nodes.phase_detail, categories=PHASES).codes
    positions = pd.Index(nodes.trial_id).get_indexer(ev.trial_id)
    assert min(phase) >= 0 and min(positions) >= n and np.isfinite(x).all()
    return (
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(phase, dtype=torch.long),
        relations,
        torch.tensor(fit.label.to_numpy(), dtype=torch.float32),
        torch.tensor(recency(fit), dtype=torch.float32),
        positions,
    )


def train_one(data, graph, seed):
    torch.manual_seed(seed)
    x, phase, relations, y, weights, query = data
    net = GraphNet(x.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.008, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        logits = net(x, phase, relations, graph)[: len(y)]
        F.binary_cross_entropy_with_logits(logits, y, weight=weights).backward()
        optimizer.step()
        schedule.step()
    net.eval()
    with torch.no_grad():
        return net(x, phase, relations, graph).sigmoid().numpy()[query]


def predict(train, ev, cache):
    inputs = design(train, ev, cache)
    out = pd.DataFrame({"ID": ev.ID})
    for use_graph, name in [(True, "gnn"), (False, "mlp")]:
        out[name] = np.mean([train_one(inputs, use_graph, seed) for seed in SEEDS], axis=0)
        assert out[name].between(0, 1, inclusive="neither").all()
        assert out[name].groupby(ev.trial_id).nunique().max() == 1
    return out


def variants(pred, controls):
    out = {}
    for key in ["gnn", "mlp"]:
        z = logit(pred[key].to_numpy(float))
        out[key] = z
        for ref in ["18", "24"]:
            for pct in [5, 15]:
                out[f"{ref}_{key}_{pct}"] = controls[ref] + pct / 100 * (z - controls[ref])
    return out


def main(replay):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    DEST.mkdir(parents=True, exist_ok=True)
    cache = None if replay else prepare()

    def evaluate(name, train, rows, frame, controls):
        path = DEST / f"{name}.csv"
        start = time.monotonic()
        if not replay:
            predict(train, rows, cache).to_csv(path, index=False, float_format="%.10f")
        pred = pd.read_csv(path)
        if not pred.ID.equals(rows.ID):
            raise ValueError(f"Misaligned {name} predictions")
        print(f"{name}: {time.monotonic() - start:.1f}s", flush=True)
        return variants(pred, controls)

    with threadpool_limits(limits=2):
        results = score_v1.run(evaluate)
    score_v1.save(DEST, results)
    scores, _, _, draws = results
    comparison = pd.DataFrame(
        {
            "better_than_24": (draws.sub(draws["24"], axis=0) < 0).mean(),
            "delta_to_24": scores.score - scores.loc["24", "score"],
        }
    )
    for key in scores.index:
        if "gnn" in key:
            alt = key.replace("gnn", "mlp")
            comparison.loc[key, "better_than_mlp"] = (draws[key] < draws[alt]).mean()
    comparison.to_csv(DEST / "paired.csv", float_format="%.10f")
    print(scores.join(comparison).to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    main(parser.parse_args().replay)
