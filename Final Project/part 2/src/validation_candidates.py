"""Prepare a small, fixed set of unscored candidate files. No upload functionality."""

import hashlib

import numpy as np
import pandas as pd
from scipy.special import expit

from common import DATA, load, split
from submission_sprint import export
from validation import components, validate_test
from validation_directions import changes
from validation_splits import ROOT

CANDIDATES = {
    "p2_18_hint_single": "hint_single",
    "p2_19_mixed_23": "late_half",
    "p2_20_confidence_single": "confidence_single",
    "p2_21_hint_and_mixed": "hint_and_mixed",
    "p2_22_hint_and_confidence": "hint_and_confidence",
    "p2_23_hint_year": "hint_year",
    "p2_24_hint_twenty": "hint_20",
    "p2_25_year_soft": "year_soft",
}


def main():
    data = load()
    ref = validate_test(data)["15"]
    _, ev = split("test", data)
    frame = components("test", ev, "saved")
    values = changes(frame, ev, ref, True, 0)
    sample = pd.read_csv(DATA / "sample_submission.csv")
    dest = ROOT / "candidates"
    summary = []
    for name, key in CANDIDATES.items():
        export(name, expit(values[key]), ev, sample, dest)
        path = dest / f"{name}.csv"
        saved = pd.read_csv(path)
        assert list(saved) == ["ID", "label"] and saved.ID.equals(sample.ID)
        assert saved.label.between(0, 1, inclusive="neither").all()
        p = saved.set_index("ID").label.loc[ev.ID].to_numpy()
        assert pd.Series(p).groupby(ev.trial_id).nunique().max() == 1
        np.testing.assert_allclose(p, expit(values[key]), atol=5.1e-11, rtol=0)
        diff = np.abs(expit(ref) - p)
        summary.append(
            {
                "candidate": name,
                "changed": int((diff > 1e-9).sum()),
                "mean_abs": diff.mean(),
                "maximum": diff.max(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    result = pd.DataFrame(summary)
    result.to_csv(ROOT / "candidate_audit.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
