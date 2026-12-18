"""Score the other declared phase without altering the training set or vocabulary."""

import numpy as np
import pandas as pd
from common import HERE, load, split
from evaluation.validation import components, recipes
from threadpoolctl import threadpool_limits

DEST = HERE / "generated/refit_companion"


def swap_phase(rows):
    out = rows.copy()
    for detail, early, late in (
        ("phase 1/phase 2", "I", "II"),
        ("phase 2/phase 3", "II", "III"),
    ):
        mask = rows.phase_detail.eq(detail)
        out.loc[mask, "phase"] = rows.loc[mask, "phase"].map({early: late, late: early})
    assert out.phase.notna().all() and (out.phase != rows.phase).equals(
        rows.phase_detail.str.contains("/")
    )
    return out


def refit():
    from models.m03_knowledge_v2 import fit_validation as text
    from models.m06_program_history import fit_predict as program
    from models.refit_midterm import AniFeatures, file13

    data = load()
    train, test = split("test", data)
    other = swap_phase(test)
    assert set(train.trial_id).isdisjoint(other.trial_id)

    def mid():
        space = AniFeatures().fit(data["all"])
        rows = pd.concat([train.drop(columns="label"), other], ignore_index=True)
        return {
            "mid_file13": file13(train, other, space, pd.Index(rows.ID), space.transform(rows))
        }

    DEST.mkdir(parents=True, exist_ok=True)
    result = []
    for key, fn in [
        ("mid", mid),
        ("program", lambda: program(train, other, data["all"])),
        ("text", lambda: text(train, other, data["all"])),
    ]:
        path = DEST / f"swap_{key}.csv"
        if not path.exists():
            print("Fitting", key, flush=True)
            pd.DataFrame({"ID": test.ID, **fn()}).to_csv(path, index=False)
        frame = pd.read_csv(path)
        assert frame.ID.equals(test.ID)
        result.append(frame.drop(columns="ID"))
    frame = pd.concat(result, axis=1)
    original = components("test", test, "full")
    for key in frame:
        # Compare unchanged trials and the real counterpart of every complete pair.
        reference = original[key].set_axis(
            pd.MultiIndex.from_frame(test[["trial_id", "phase"]])
        )
        expected = reference.reindex(
            pd.MultiIndex.from_frame(other[["trial_id", "phase"]])
        ).to_numpy()
        assert np.isnan(expected).sum() == 140
        error = np.abs(frame[key].to_numpy() - expected)
        print(key, "mean/max deviation on known rows", np.nanmean(error), np.nanmax(error))
    frame["hint_lite"] = original.hint_lite  # unused in file 15
    logits = recipes(frame, other, 0, pool=False)["15"]
    pd.DataFrame({"ID": test.ID, "phase": other.phase, "logit": logits}).to_csv(
        DEST / "other_phase.csv", index=False
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        refit()
