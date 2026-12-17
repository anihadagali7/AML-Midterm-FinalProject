"""Look for gains concentrated in a few trials, years or mixed-phase designs."""

import numpy as np
import pandas as pd

from common import EVAL_SPLITS, load, split
from validation import components, loss, recipes, signal
from validation_directions import changes
from validation_splits import ROOT


def main():
    data = load()
    records = []
    for name in EVAL_SPLITS:
        train, ev = split(name, data)
        rows = ev.drop(columns="label")
        frame = components(name, rows, "saved")
        initial = recipes(frame, rows, signal(train, rows))
        extra = changes(frame, rows, initial["15"], True, 0)
        values = {
            **initial,
            **{
                k: extra[v]
                for k, v in [
                    ("18", "hint_single"),
                    ("19", "late_half"),
                    ("20", "confidence_single"),
                    ("21", "hint_and_mixed"),
                    ("22", "hint_and_confidence"),
                    ("23", "hint_year"),
                    ("24", "hint_20"),
                    ("25", "year_soft"),
                ]
            },
        }
        scores = loss(ev, values)
        delta = scores.subtract(scores["15"], axis=0)
        for key, mask in {
            "all": np.ones(len(ev), dtype=bool),
            "single": ~ev.phase_detail.str.contains("/"),
            "mixed_12": ev.phase_detail.eq("phase 1/phase 2"),
            "mixed_23": ev.phase_detail.eq("phase 2/phase 3"),
            **{
                str(int(y)): ev.start_year.eq(y)
                for y in ev.start_year.dropna().unique()
                if name != "official"
            },
            **({"outside_forward_windows": ~ev.start_year.between(2008, 2013)} if name == "official" else {}),
        }.items():
            subset = ev[mask]
            # Only present phases contribute to subgroup diagnostics.
            sizes = subset.groupby("phase").ID.transform("size")
            weights = 1 / (sizes * subset.phase.nunique())
            d = delta.loc[mask].mul(weights, axis=0).groupby(subset.trial_id).sum()
            for model, vector in d.items():
                # Subtract the five most favorable contributions; retain original weights.
                records.append(
                    {
                        "split": name,
                        "subgroup": key,
                        "model": model,
                        "trials": len(d),
                        "delta": vector.sum(),
                        "minus_best_five": vector.sum() - vector.nsmallest(5).sum(),
                        "improved": (vector < -1e-10).sum(),
                        "hurt": (vector > 1e-10).sum(),
                    }
                )
    table = pd.DataFrame(records)
    table.to_csv(ROOT / "stress.csv", index=False, float_format="%.9f")
    for measure in ("delta", "minus_best_five"):
        print(measure)
        print(table.pivot(index=["split", "subgroup"], columns="model", values=measure).round(5).to_string())


if __name__ == "__main__":
    main()
