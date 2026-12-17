"""Refit only the biomedical heads used by scored submissions (01, 07, 11, 12, 15, 17)."""

from functools import lru_cache

import numpy as np
import pandas as pd

from features import pca_blocks, recency, tabular
from m01_classical import catboost
from m03_knowledge_v2 import nn_block


@lru_cache(maxsize=1)
def projections(ids):
    return pca_blocks(ids)


def fit_predict(train, ev, all_rows):
    y, w = train.label.to_numpy(), recency(train)
    tr, te = tabular(train, ev, all_rows, pcas=projections(tuple(all_rows.ID)))
    nt, ne = nn_block(train, ev)
    out = {}
    for key, a, b in [
        ("knowtext_cb", tr, te),
        ("kt2_nn", pd.concat([tr, nt], axis=1), pd.concat([te, ne], axis=1)),
    ]:
        out[key] = np.mean([catboost(a, y, w, b, seed=s) for s in range(3)], axis=0)
    return out
