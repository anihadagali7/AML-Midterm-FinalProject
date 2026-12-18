"""Run the regression and leakage checks for the Part 2 benchmark, without retraining."""

import argparse
import json
import subprocess

import numpy as np
import pandas as pd
from common import HERE, load
from evaluation.fixed_weights import CANDIDATES, export_candidates, run
from evaluation.saved_inputs import check
from evaluation.splits import GAPS, ROOT, folds
from evaluation.stress import main as stress
from evaluation.validation import ARCHIVE, benchmark, read


def check_gaps(data):
    restore = folds(data)
    path = "part2/experiments/ani_extensions/decision/gaps/protocol.json"
    old = json.loads(subprocess.check_output(["git", "show", f"{ARCHIVE}:{path}"], cwd=HERE))
    for item, key in zip(old["splits"], GAPS, strict=True):
        assert item["name"] == key
        assert item["fit_ids"] == restore[key][0].ID.tolist()
        assert item["eval_ids"] == restore[key][1].ID.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", action="store_true", help="Check the original Midterm using Git history."
    )
    parser.add_argument(
        "--saved-only", action="store_true", help="Check only the original four saved splits."
    )
    args = parser.parse_args()
    data = load()
    if args.archive:
        check_gaps(data)
        benchmark("archive", False)
    modes = ["saved"]
    if not args.saved_only:
        check()
        modes.append("full")
    for mode in modes:
        scores = benchmark(mode, mode == "full")
        directions = run(mode, mode == "full")
        for model, direction in [
            ("15", "reference"),
            ("17", "criteria"),
            ("mid13", "without_pooling_control"),
        ]:
            np.testing.assert_allclose(
                scores.loc[model], directions.loc[direction], atol=1e-12, rtol=0
            )
        if mode == "full":
            for name in ("full", "directions_full"):
                files = ["summary.csv", "phases.csv", "splits.csv", "paired.csv"]
                if name == "directions_full":
                    files.append("paired_vs_18.csv")
                for filename in files:
                    path = HERE / "results" / "validation" / name / filename
                    pd.testing.assert_frame_equal(
                        pd.read_csv(path),
                        pd.read_csv(ROOT / name / filename),
                        atol=1e-8,
                        rtol=0,
                    )
    stress()
    export_candidates()
    expected_audit = pd.read_csv(HERE / "results/validation/candidate_audit.csv")
    pd.testing.assert_frame_equal(expected_audit, pd.read_csv(ROOT / "candidate_audit.csv"))
    for path in (HERE / "submissions").glob("p2_*.csv"):
        if path.stem in CANDIDATES:
            assert path.read_bytes() == (ROOT / "candidates" / path.name).read_bytes()
    rows = data["test"]
    base = read(HERE / "submissions/p2_15_history_step.csv", rows).label
    for name in CANDIDATES:
        p = read(ROOT / "candidates" / (name + ".csv"), rows).label
        mixed = rows.phase_detail.str.contains("/")
        late = rows.phase_detail.eq("phase 2/phase 3")
        changed = (p - base).abs().gt(1e-9)
        expected = late if name.startswith("p2_19") else ~mixed
        if name.startswith("p2_23"):
            assert changed.any() and changed[mixed].any()
        else:
            assert changed.equals(expected)
    print("Part 2 validation checks passed.")


if __name__ == "__main__":
    main()
