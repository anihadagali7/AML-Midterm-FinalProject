"""Feature assembly shared by the new models: cached text embeddings, knowledge rates, metadata."""

import numpy as np
import pandas as pd
from common import HERE, PHASES
from models.knowledge import knowledge_features
from sklearn.decomposition import PCA

TAU = 3.0  # recency half-life ~2 years, as in the Midterm stack


def embeddings(ids, tag="pubmedbert"):
    z = np.load(HERE / "cache" / f"emb_{tag}.npz", allow_pickle=True)
    pos = pd.Series(np.arange(len(z["ID"])), index=z["ID"])[list(ids)].to_numpy()
    blocks = {k: z[k][pos] for k in ("inclusion", "exclusion", "disease", "drug")}
    counts = np.column_stack([np.log1p(z["n_inclusion"][pos]), np.log1p(z["n_exclusion"][pos])])
    return blocks, counts


def pca_blocks(all_ids, n=32, tag="pubmedbert"):
    """Unsupervised PCA of each embedding block, fit on every supplied row (label-free)."""
    blocks, _ = embeddings(all_ids, tag)
    return {k: PCA(n, random_state=0).fit(v) for k, v in blocks.items()}


def phase_onehot(df):
    return np.column_stack([df.phase.eq(p).to_numpy(float) for p in PHASES])


def recency(train):
    year = train.start_year.fillna(train.start_year.median()).to_numpy()
    w = np.exp(-(year.max() - year) / TAU)
    return w * len(w) / w.sum()


def tabular(
    train, ev, all_rows, pcas=None, use_knowledge=True, use_text=True, tag="pubmedbert"
):
    """Dense table for tree models: knowledge rates + embedding PCs + counts + phase."""
    parts_tr, parts_ev = [], []
    if use_knowledge:
        ktr, kev = knowledge_features(train, ev)
        parts_tr.append(ktr)
        parts_ev.append(kev)
    if use_text:
        pcas = pcas or pca_blocks(all_rows.ID, tag=tag)
        for df, parts in [(train, parts_tr), (ev, parts_ev)]:
            blocks, counts = embeddings(df.ID, tag)
            cols = {
                f"{k}_pc{i}": v
                for k, p in pcas.items()
                for i, v in enumerate(p.transform(blocks[k]).T)
            }
            cols.update(n_inclusion=counts[:, 0], n_exclusion=counts[:, 1])
            parts.append(pd.DataFrame(cols))
    for df, parts in [(train, parts_tr), (ev, parts_ev)]:
        parts.append(pd.DataFrame(phase_onehot(df), columns=[f"phase_{p}" for p in PHASES]))
    return pd.concat(parts_tr, axis=1), pd.concat(parts_ev, axis=1)
