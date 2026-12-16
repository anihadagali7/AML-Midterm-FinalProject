"""Replay both Midterm winners from archived component scores, without training."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"


def check_hash(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def submission(part, filename, digest, ids, column):
    path = ROOT / filename
    handin = ROOT / f"submission/midterm/part{part}/part{part}_best_submission.csv"
    check_hash(path, digest)
    check_hash(handin, digest)
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    np.testing.assert_array_equal(ids, [row["ID"] for row in rows])
    return [row[column] for row in rows]


def part1():
    record = json.loads((ROOT / "part1/submissions/results/"
                         "anchored80-cand2-inductive20-trainval235.json").read_text())
    packet = EVIDENCE / "part1_components.npz"
    # final_prediction_sha256 from the original blend_prepared_submission.json
    check_hash(packet, "640ca62408f5dfc9e92ba54fafce500b94387e3576ae5b5db6becb3f6f136c8a")
    labels = np.array(["Safety", "Funding", "Efficacy", "Recruitment", "Other"])
    with np.load(packet) as data:
        expected = submission(1, record["submission_file"], record["submission_sha256"],
                              data["ids"], "Predicted")
        scores = .8 * data["anchored_scores"] + .2 * data["cand2_scores"]
        chosen = scores >= .3
        chosen[np.arange(len(scores)), scores.argmax(axis=1)] = True
        np.testing.assert_allclose(scores, data["scores"], atol=1e-14, rtol=0)
        np.testing.assert_array_equal(chosen, data["predictions"])
        np.testing.assert_array_equal([" ".join(labels[row]) for row in chosen], expected)
    print(f"Part 1 matched all {len(expected)} label sets and both CSV hashes.")


def part2():
    record = json.loads((ROOT / "part2/submissions/records/13_kaggle_0.58465.json").read_text())
    provenance = json.loads((EVIDENCE / "part2_provenance.json").read_text())
    packet = EVIDENCE / "part2_components.npz"
    check_hash(packet, provenance["component_archive_sha256"])
    with np.load(packet) as data:
        expected = submission(2, record["artifact"], record["sha256"], data["ID"], "label")
        file10 = .5 * data["ani_stack"] + .5 * data["fast2_neighbors"]
        file13 = np.clip(.7 * file10 + .3 * data["legacy01"], .001, .999)
        errors = np.abs(file13 - np.asarray(expected, dtype=float))
        np.testing.assert_allclose(errors, 0, atol=1e-14, rtol=0)
    print(f"Part 2 matched all {len(expected)} probabilities and both CSV hashes "
          f"(maximum absolute error {errors.max():.3g}).")


if __name__ == "__main__":
    part1()
    part2()
