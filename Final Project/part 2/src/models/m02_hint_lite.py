"""HINT-lite: a multimodal PyTorch network trained on the supplied data only.

Mirrors HINT's design at our data scale (Fu et al., 2022, Fig. 5):
  * per-component encoders  -> one 64-d node per trial component: inclusion criteria, exclusion
    criteria, disease, drug (PubMedBERT embeddings), historical-risk knowledge (our success-rate
    features stand in for HINT's pretrained ADMET/disease-risk modules), and a phase node;
  * interaction module      -> multi-head self-attention over the nodes (a fully connected,
    attention-weighted interaction graph, the analogue of HINT's dynamic attentive GNN);
  * prediction node         -> pooled representation -> logit.
Trained with recency-weighted BCE, early stopping on a trial-grouped inner holdout, 5-seed ensemble.
"""

import sys

import numpy as np
import torch
import torch.nn as nn
from common import PHASES, run
from models.features import embeddings, recency
from models.knowledge import knowledge_features
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(4)
BLOCKS = ("inclusion", "exclusion", "disease", "drug")
D, SEEDS, MAX_EPOCHS, PATIENCE, LR, NAME = 64, 5, 60, 8, 1e-3, "hint_lite"
if len(sys.argv) > 1 and sys.argv[1] == "slow":  # longer, gentler schedule (v2)
    MAX_EPOCHS, PATIENCE, LR, NAME = 200, 20, 2e-4, "hint_lite_v2"


class HintLite(nn.Module):
    def __init__(self, dims, d=D, dropout=0.3):
        super().__init__()
        self.enc = nn.ModuleList(
            nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(k, d),
                nn.LayerNorm(d),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for k in dims
        )

        self.phase = nn.Embedding(len(PHASES), d)
        self.attn = nn.TransformerEncoderLayer(
            d,
            nhead=4,
            dim_feedforward=2 * d,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1)
        )
        self.phase_bias = nn.Embedding(len(PHASES), 1)

    def forward(self, xs, phase):
        # Attention mixes the four text representations, the knowledge vector
        # and the phase embedding before pooling them into a trial prediction.
        nodes = torch.stack([e(x) for e, x in zip(self.enc, xs)] + [self.phase(phase)], dim=1)
        h = self.attn(nodes)
        return (self.head(h.mean(1)) + self.phase_bias(phase)).squeeze(-1)


def inputs(df, kfeat, scalers):
    blocks, counts = embeddings(df.ID)
    xs = [scalers[k].transform(blocks[k]) for k in BLOCKS]
    xs.append(scalers["know"].transform(np.hstack([kfeat.to_numpy(), counts])))
    phase = df.phase.map({p: i for i, p in enumerate(PHASES)}).to_numpy()
    return [torch.tensor(x, dtype=torch.float32) for x in xs], torch.tensor(phase)


def train_one(xs, ph, y, w, groups, seed):
    """Keep each trial in one partition when choosing the stopping epoch."""
    torch.manual_seed(seed)
    fit, hold = next(
        GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(y, groups=groups)
    )
    model = HintLite([x.shape[1] for x in xs])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    yt, wt = torch.tensor(y, dtype=torch.float32), torch.tensor(w, dtype=torch.float32)

    best, best_state, bad = np.inf, None, 0
    gen = torch.Generator().manual_seed(seed)
    for _ in range(MAX_EPOCHS):
        model.train()
        for idx in torch.tensor(fit)[torch.randperm(len(fit), generator=gen)].split(128):
            loss = (
                nn.functional.binary_cross_entropy_with_logits(
                    model([x[idx] for x in xs], ph[idx]), yt[idx], reduction="none"
                )
                * wt[idx]
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        # Select the checkpoint on the inner holdout, leaving the outer split untouched.
        model.eval()
        with torch.no_grad():
            h = torch.tensor(hold)
            val = (
                nn.functional.binary_cross_entropy_with_logits(
                    model([x[h] for x in xs], ph[h]), yt[h], reduction="none"
                )
                * wt[h]
            ).sum().item() / wt[h].sum().item()
        if val < best - 1e-4:
            best, bad = val, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model.eval()


def fit_predict(train, ev, all_rows):
    # Text scaling uses unlabeled features from all rows. The knowledge block
    # uses fitting data because its features depend on historical outcomes.
    ktr, kev = knowledge_features(train, ev)
    blocks_all, _ = embeddings(all_rows.ID)
    scalers = {k: StandardScaler().fit(blocks_all[k]) for k in BLOCKS}  # label-free
    _, ctr = embeddings(train.ID)
    scalers["know"] = StandardScaler().fit(np.hstack([ktr.to_numpy(), ctr]))
    xtr, ptr = inputs(train, ktr, scalers)
    xev, pev = inputs(ev, kev, scalers)
    y, w = train.label.to_numpy(float), recency(train)

    # Average probabilities across seeds before combining this model with the trees.
    probs = []
    for s in range(SEEDS):
        model = train_one(xtr, ptr, y, w, train.trial_id.to_numpy(), seed=s)
        with torch.no_grad():
            probs.append(torch.sigmoid(model(xev, pev)).numpy())
    return {NAME: np.mean(probs, axis=0)}


if __name__ == "__main__":
    run(NAME, fit_predict)
