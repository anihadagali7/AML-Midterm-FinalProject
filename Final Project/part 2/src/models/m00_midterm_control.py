"""Control: our Midterm Part 2 recipe (Kaggle file 13), refit on the Final Project data for every split.

Reuses the preserved Midterm implementation unchanged (Midterm/part2/src):
  file13 = 0.70 * file10 + 0.30 * legacy01,  file10 = 0.5 * ani_stack + 0.5 * fast2_neighbors
Components are saved separately so later blends can reuse them.
"""

import os
import runpy
import sys
from pathlib import Path

for k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(k, "2")

import numpy as np
from common import run

MIDTERM = Path(__file__).resolve().parents[4] / "Midterm" / "part2"
sys.path.insert(0, str(runpy.run_path(str(MIDTERM / "run.py"))["prepare_workspace"](MIDTERM)))

# These imports depend on the Midterm source path set above.
# isort: off
from threadpoolctl import threadpool_limits  # noqa: E402
from ani_models import AniFeatures  # noqa: E402
from improvement_models import fit_bank, fit_recipes as fit_base_metas  # noqa: E402
from extension_neighbors import fit_extended, fit_recipes as fit_neighbor_metas  # noqa: E402
from all_submission_models import LegacySubmissions  # noqa: E402


# isort: on


def fit_predict(train, ev, all_rows):
    with threadpool_limits(limits=2):
        # The Midterm vocabulary and IDF use all supplied text without labels.
        features = AniFeatures().fit(all_rows)
        old = fit_bank(train, ev, features=features)
        baseline, _ = fit_base_metas(old, train, ev)
        extra = fit_extended(train, ev, old, space=features)
        neighbors, _ = fit_neighbor_metas(old, extra, train, ev, baseline)
        legacy = LegacySubmissions().fit(train).predict(ev)["01_balanced_ensemble"]
    file10 = neighbors["fast2_neighbors_half"]
    return {
        "mid_ani_stack": baseline["ani_stack"],
        "mid_file10": file10,
        "mid_legacy01": legacy,
        "mid_file13": np.clip(0.7 * file10 + 0.3 * legacy, 0.001, 0.999),
    }


if __name__ == "__main__":
    run("midterm", fit_predict)
