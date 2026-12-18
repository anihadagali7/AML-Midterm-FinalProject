"""Unpack the course data and saved predictions and reproduce the report."""

import argparse
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def prepare():
    with tarfile.open(ROOT / "inputs.tar.xz", "r:xz") as archive:
        for member in archive:
            name = Path(member.name)
            path = ROOT / name
            if (
                not member.isfile()
                or name.parts[0] not in {"data", "part 1", "part 2"}
                or ".." in name.parts
                or not path.resolve().is_relative_to(ROOT)
                or name.suffix not in {".csv", ".gz", ".json", ".npz", ".md"}
            ):
                raise ValueError(member.name)
            path.parent.mkdir(exist_ok=True, parents=True)
            data = archive.extractfile(member).read()
            if path.exists():
                if path.read_bytes() != data:
                    raise FileExistsError(f"Modified input {name}. Use a clean extraction.")
            else:
                with path.open("xb") as out:
                    out.write(data)


def compare_q2():
    import pandas as pd

    test = pd.read_csv(ROOT / "data/outcome_test.csv", usecols=["ID", "phase"]).set_index("ID")
    for model, name in [
        ("HINT", "hint_part1_submission.csv"),
        ("Midterm", "inputs/midterm_file13_test.csv"),
    ]:
        scores = pd.read_csv(ROOT / "part 1" / name, index_col="ID").label
        assert scores.index.is_unique and set(scores.index) == set(test.index)
        test[model] = scores
    test["agreement"] = test.HINT.ge(0.5) == test.Midterm.ge(0.5)
    labeled = pd.concat(
        [
            pd.read_csv(ROOT / f"data/outcome_{split}.csv", usecols=["phase", "label"])
            for split in ("train", "val")
        ]
    )
    means = test.groupby("phase").mean()
    means["train+val"] = labeled.groupby("phase").label.mean()
    print("Q2 phase means and decision agreement\n", means.round(3), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare-only", action="store_true", help="Unpack inputs without running checks"
    )
    args = parser.parse_args()
    prepare()
    if args.prepare_only:
        return
    compare_q2()
    for name in ("verify.py", "report/evidence.py", "report/figures.py"):
        subprocess.run(
            [sys.executable, name],
            cwd=ROOT,
            check=True,
            env=dict(os.environ, MPLBACKEND="Agg", FINAL_USE_REFIT="0"),
        )
    print("Replay complete. See report/fig for the paper figures.")


if __name__ == "__main__":
    main()
