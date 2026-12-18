"""Midterm Part 2 split membership, applied by ID to Final data."""

import gzip
import json

import pandas as pd
from common import HERE

ROOT = HERE / "generated" / "benchmark"
PROTOCOL = HERE / "predictions/validation/protocol.json.gz"
CV = [f"group_repeat{r}_fold{f}" for r in range(2) for f in range(3)]
GAPS = [f"gap_{c}_to_{c + 3}_{c + 4}" for c in (2005, 2007, 2009)]
TIME = [f"time_{c}_to_{c + 1}_{c + 2}" for c in (2007, 2009, 2011)]
ALL = ["official", *TIME, *GAPS, *CV]


def folds(data):
    """Restore the original ID assignments and verify trial separation in every split."""
    pool = pd.concat([data["train"], data["val"]], ignore_index=True).set_index(
        "ID", drop=False
    )
    assert pool.index.is_unique and not set(pool.trial_id).intersection(data["test"].trial_id)
    with gzip.open(PROTOCOL, "rt", encoding="utf-8") as stream:
        spec = json.load(stream)["splits"]
    # Each gap split skips two years after the training cutoff. Keep the
    # Midterm convention for the 27 rows without a recorded start year.
    years = pool.start_year.fillna(2007)
    for name, cut in zip(GAPS, (2005, 2007, 2009)):
        spec.append(
            {
                "name": name,
                "fit_ids": pool.index[years <= cut].tolist(),
                "eval_ids": pool.index[years.between(cut + 3, cut + 4)].tolist(),
            }
        )

    out = {}
    for item in spec:
        tr, ev = (pool.loc[item[k]].reset_index(drop=True) for k in ("fit_ids", "eval_ids"))
        assert tr.ID.is_unique and ev.ID.is_unique and set(tr.trial_id).isdisjoint(ev.trial_id)
        name = item["name"]
        if name == "official":
            assert tr.ID.equals(data["train"].ID) and ev.ID.equals(data["val"].ID)
        elif name in CV:
            assert len(tr) + len(ev) == len(pool)
        else:
            cut, first, last = (int(i) for i in name.split("_") if i.isdigit())
            assert tr.ID.tolist() == pool.index[years <= cut].tolist()
            assert ev.ID.tolist() == pool.index[years.between(first, last)].tolist()
        out[name] = tr, ev
    assert set(out) == set(ALL)
    for r in range(2):
        ids = [i for s in CV[3 * r : 3 * r + 3] for i in out[s][1].ID]
        assert sorted(ids) == sorted(pool.ID)
    return out
