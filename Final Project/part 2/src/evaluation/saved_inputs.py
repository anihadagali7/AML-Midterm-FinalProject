"""Freeze a completed validation run for lightweight replay. Never change scored files."""

import gzip
import hashlib
import json

import pandas as pd
from common import DATA, HERE, load
from evaluation.splits import ALL, PROTOCOL, folds
from evaluation.validation import components, read


def digest(path):
    # Preserve the original Midterm protocol hash across compression formats.
    raw = path.read_bytes()
    return hashlib.sha256(gzip.decompress(raw) if path == PROTOCOL else raw).hexdigest()


def pack():
    pairs = folds(load())
    dest = HERE / "predictions/validation"
    tables = {s: components(s, ev, "refit") for s, (_, ev) in pairs.items() if s != "official"}
    dest.mkdir(exist_ok=True, parents=True)
    files = [DATA / f"outcome_{s}.csv" for s in ("train", "val", "test")]
    files += [
        HERE / "predictions" / f"{name}.csv.gz"
        for name in ("test", "official", "w2007", "w2009", "w2011")
    ]
    files.append(HERE / "predictions/final.npz")
    for s in ALL[1:]:
        ev = pairs[s][1]
        table = tables[s]
        assert set(table) == {
            "mid_file13",
            "program_tree",
            "program_year",
            "knowtext_cb",
            "kt2_nn",
            "hint_lite",
        }
        path = dest / f"{s}.csv.gz"
        table.assign(ID=ev.ID)[["ID", *table.columns]].to_csv(
            path, index=False, compression={"method": "gzip", "mtime": 0}
        )
        pd.testing.assert_frame_equal(
            read(path, ev), table, check_exact=False, atol=1e-14, rtol=0
        )
        files.append(path)
    manifest = {str(p.relative_to(HERE.parent)): digest(p) for p in files}
    manifest["protocol"] = digest(PROTOCOL)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def check():
    manifest = json.loads((HERE / "predictions/validation/manifest.json").read_text())
    for name, expected in manifest.items():
        path = PROTOCOL if name == "protocol" else HERE.parent / name
        if digest(path) != expected:
            raise ValueError(f"Validation input changed: {path}")


if __name__ == "__main__":
    pack()
    check()
