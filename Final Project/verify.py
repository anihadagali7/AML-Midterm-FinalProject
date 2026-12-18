"""Replay the report comparisons and check recorded files without training or uploads."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
P1, P2 = ROOT / "part 1", ROOT / "part 2"


def run(path):
    print(f"Checking {path.relative_to(ROOT)}", flush=True)
    process = subprocess.run([sys.executable, str(path)], cwd=path.parent, text=True,
                             env=dict(os.environ, FINAL_USE_REFIT="0", MPLBACKEND="Agg"),
                             stdout=subprocess.PIPE)
    if process.returncode:
        raise RuntimeError(f"{path.name} failed\n{process.stdout}")


def compare(path, frame):
    pd.testing.assert_frame_equal(pd.read_csv(path), frame, atol=1e-8, rtol=0)


def main():
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    assert len(sample) == 1500 and sample.ID.is_unique
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = ROOT / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash mismatch in {name}")
        if name.startswith("part ") and path.suffix == ".csv":
            df = pd.read_csv(path)
            assert list(df) == list(sample) and df.ID.equals(sample.ID)
            assert df.label.between(0, 1, inclusive="neither").all()

    for script in ("hint_prior_shift.py", "fixed_shifts.py"):
        run(P1 / "supplement/src" / script)
    for path in (P1 / "supplement/scored").glob("*.csv"):
        folder = "fixed_shifts" if path.name.startswith("hint_") else "hint_prior_trials"
        assert path.read_bytes() == (P1 / "generated" / folder / path.name).read_bytes()
    compare(P1 / "supplement/results/historical_prior_scores.csv",
            pd.read_csv(P1 / "generated/hint_prior_trials/historical_prior_scores.csv"))

    for script in ("compare", "submission_sprint", "followup", "program_followup", "criteria_match", "validation_candidates"):
        run(P2 / "src" / (script + ".py"))
    for script in ("validation_check", "final_models", "validation_results", "test_score_v1", "gain_audit"):
        run(P2 / "src" / (script + ".py"))
    for name in ("scored", "agreement", "stress"):
        compare(P2 / "results/validation" / (name + ".csv"),
                pd.read_csv(P2 / "generated/benchmark" / (name + ".csv")))
    for folder, names in (("score_v1", ("scores", "checks", "phases")), ("final", ("summary", "splits", "phases"))):
        for name in names:
            compare(P2 / "results/validation" / folder / (name + ".csv"),
                    pd.read_csv(P2 / "generated/benchmark" / folder / (name + ".csv")))
    compare(P2 / "results/attribution.csv", pd.read_csv(P2 / "generated/final/attribution.csv"))
    replay = P2 / "generated/submissions"
    for path in (P2 / "submissions").glob("p2_*.csv"):
        # File 01 was written with more decimals. compare.py checks it numerically.
        if not path.name.startswith("p2_01_"):
            folder = P2 / "generated/benchmark/candidates" if int(path.name.split("_")[1]) >= 18 else replay
            assert path.read_bytes() == (folder / path.name).read_bytes()
    stages = ("SPRINT", "FOLLOWUP", "PROGRAM", "CRITERIA")
    frames = [pd.read_csv(replay / (stage + "_SCORES.csv")) for stage in stages]
    scores = pd.concat(frames, ignore_index=True).groupby("variant", as_index=False)
    for key in ("official", "w2007", "w2009", "w2011"):
        assert scores[key].nunique()[key].max() == 1
    compare(P2 / "results/variants.csv", scores.first())

    for script in ("q3_stopping_reason_errors.py", "q4_alternative_metrics.py"):
        run(P1 / script)
    for path in (P1 / "results").glob("*.csv"):
        compare(path, pd.read_csv(P1 / "generated/results" / path.name))
    print("Checks passed for inputs, scored files, Q3/Q4, model comparisons, 13 validation splits and score v1.")


if __name__ == "__main__":
    main()
