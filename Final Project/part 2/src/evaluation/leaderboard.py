"""Retrospective comparison. Only this reporting step reads reported public scores."""

import re

import pandas as pd
from common import HERE
from evaluation.fixed_weights import CANDIDATES
from evaluation.splits import ROOT


def comparison():
    ledger = (HERE / "submissions/LEDGER.md").read_text().splitlines()
    public = {}
    for line in ledger:
        match = re.match(r"\| \[(\d\d)\]\((p2_[^)]+)\)", line)
        if match:
            key, file = match.groups()
            assert (HERE / "submissions" / file).exists()
            public[key] = float(line.split("|")[-2].strip(" *"))
    assert len(public) == len(list((HERE / "submissions").glob("p2_*.csv")))

    # Join public scores only after all local predictions and scores are fixed.
    summaries = []
    for folder in ("full", "directions_full", "final"):
        frame = pd.read_csv(
            ROOT / folder / "summary.csv", index_col="model", dtype={"model": str}
        )
        if folder == "directions_full":
            frame = frame.loc[list(CANDIDATES.values())].rename(
                index={name: k[3:5] for k, name in CANDIDATES.items()}
            )
        summaries.append(frame)
    models = pd.concat(summaries)
    fields = [
        "official",
        "forward",
        "gap",
        "cv",
        "forward_worst",
        "gap_worst",
        "forward_matched",
        "gap_matched",
    ]
    result = models.loc[sorted(public), fields].copy()
    result["reported_public"] = pd.Series(public)
    result.to_csv(ROOT / "scored.csv", float_format="%.8f")
    print(result.round(6).to_string())

    # Check whether local scores ranked the models in the same order as Kaggle.
    diagnostics = []
    for label, frame in [
        ("original_six", result.loc[:"17"]),
        ("dec16", result.loc[:"24"]),
        ("all", result),
    ]:
        for metric in fields:
            actual = frame.reported_public
            local = frame[metric]
            keep = frame.index != "15"
            same_sign = (actual - actual.loc["15"]) * (local - local.loc["15"]) > 0
            diagnostics.append(
                {
                    "batch": label,
                    "metric": metric,
                    "n": len(frame),
                    "spearman": local.corr(actual, method="spearman"),
                    "same_side_as_public_vs_15": int(same_sign[keep].sum()),
                    "comparisons": int(keep.sum()),
                }
            )
    stats = pd.DataFrame(diagnostics)
    stats.to_csv(ROOT / "agreement.csv", index=False, float_format="%.6f")
    print(stats.round(3).to_string(index=False))


if __name__ == "__main__":
    comparison()
