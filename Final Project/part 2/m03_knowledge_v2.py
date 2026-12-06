"""CatBoost on the full knowledge set (ablation ladder, each saved as a component):

  kt2_base      = knowtext_cb features (knowledge rates + embedding PCs + counts + phase)
  kt2_phase     + phase-specific historical rates
  kt2_nn        + semantic-neighbour success rates (indication = disease+drug, protocol = criteria)
  kt2_full      + both
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from common import run
from features import embeddings, recency, tabular, pca_blocks
from knowledge import neighbor_features, phase_knowledge_features
from m01_classical import catboost


def nn_block(train, ev):
    btr, _ = embeddings(train.ID)
    bev, _ = embeddings(ev.ID)
    parts = []
    for name, keys in [("indication", ("disease", "drug")), ("protocol", ("inclusion", "exclusion"))]:
        vt = np.hstack([btr[k] / np.linalg.norm(btr[k], axis=1, keepdims=True).clip(1e-9) for k in keys])
        ve = np.hstack([bev[k] / np.linalg.norm(bev[k], axis=1, keepdims=True).clip(1e-9) for k in keys])
        parts.append(neighbor_features(train, ev, vt, ve, name))
    return pd.concat([p[0] for p in parts], axis=1), pd.concat([p[1] for p in parts], axis=1)


def fit_predict(train, ev, all_rows):
    y, w = train.label.to_numpy(), recency(train)
    base_tr, base_ev = tabular(train, ev, all_rows, pcas=pca_blocks(all_rows.ID))
    ph_tr, ph_ev = phase_knowledge_features(train, ev)
    nn_tr, nn_ev = nn_block(train, ev)
    variants = {"kt2_base": ([], []), "kt2_phase": ([ph_tr], [ph_ev]),
                "kt2_nn": ([nn_tr], [nn_ev]), "kt2_full": ([ph_tr, nn_tr], [ph_ev, nn_ev])}
    out = {}
    for name, (extra_tr, extra_ev) in variants.items():
        xtr = pd.concat([base_tr, *extra_tr], axis=1)
        xev = pd.concat([base_ev, *extra_ev], axis=1)
        out[name] = np.mean([catboost(xtr, y, w, xev, seed=s) for s in range(3)], axis=0)
    return out


if __name__ == "__main__":
    run("knowledge_v2", fit_predict)
