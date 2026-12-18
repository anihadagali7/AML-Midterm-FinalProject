"""Refit the submitted components on the restored validation folds only."""

import sys
import time

import pandas as pd
from common import load
from evaluation.splits import CV, GAPS, ROOT, TIME, folds


def run(family, names):
    data = load()
    pairs = folds(data)
    dest = ROOT / family
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = dest / (name + ".csv")
        if path.exists():
            continue
        tr, ev = pairs[name]
        print("Starting", family, name, time.ctime(), flush=True)
        start = time.time()
        if family == "program":
            from models.m06_program_history import fit_predict
        elif family == "hint":
            from models.m02_hint_lite import fit_predict
        elif family == "text":
            from models.m03_knowledge_v2 import fit_validation as fit_predict
        else:
            raise ValueError(family)
        result = fit_predict(tr, ev.drop(columns="label"), data["all"])
        out = pd.DataFrame({"ID": ev.ID, **result})
        assert out.drop(columns="ID").apply(lambda p: p.between(0, 1).all()).all()
        tmp = path.with_suffix(".tmp")
        out.to_csv(tmp, index=False)
        tmp.replace(path)
        print(f"{family} {name} {time.time() - start:.1f}s", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or [*GAPS, *CV, *TIME])
