"""Build the Gradescope archive from this checkout with Python 3.12."""

import argparse
import tarfile
import subprocess
import tempfile
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
MID = PROJECT.parent / "Midterm/part2"


def midterm(code, inputs):
    """Vendor the Midterm control, omitting old search drivers and their dependencies."""
    folder = "part 2/midterm/"
    for name in (
        "ani_models",
        "improvement_models",
        "benchmark_models",
        "all_submission_models",
    ):
        code[folder + name + ".py"] = (MID / f"src/{name}.py").read_bytes()
    neighbors = (MID / "src/extension_neighbors.py").read_text()
    neighbors = neighbors[: neighbors.index("def run(track):")]
    code[folder + "extension_neighbors.py"] = "".join(
        line
        for line in neighbors.splitlines(True)
        if not line.startswith(
            ("from extension_common ", "from experiments ", "from local_benchmark ")
        )
    ).encode()
    features = (MID / "src/experiments.py").read_text()
    code[folder + "experiments.py"] = (
        features[features.index("from __future__") : features.index("OUT = ROOT")]
        + 'PHASES = ("I", "II", "III")\n\n'
        + features[features.index("def list_values(") : features.index("def metrics(")]
    ).encode()
    for module, start, end in (
        ("boosted", "transform_dense", "dense_features"),
        ("ensemble_search", "weighted", "combine"),
    ):
        source = (MID / f"src/{module}.py").read_text()
        code[folder + module + ".py"] = (
            "import numpy as np\nimport pandas as pd\n\n"
            + source[source.index(f"def {start}(") : source.index(f"def {end}(")]
        ).encode()
    for name in ("manifest", "followup_manifest"):
        key = f"submissions/{name}.json"
        inputs[folder + key] = (MID / key).read_bytes()
    inputs["part 1/inputs/midterm_file13_test.csv"] = (
        MID / "submissions/13_file10_legacy30.csv"
    ).read_bytes()
    key = "part 2/src/models/m00_midterm_control.py"
    control = code[key].decode().replace("import runpy\n", "")
    control = control.replace("Midterm/part2/src", "part 2/midterm")
    code[key] = (
        control[: control.index("MIDTERM = ")]
        + 'sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "midterm"))\n'
        + control[control.index("# These imports depend") :]
    ).encode()


def exploration(code, source):
    """Recover only the small experiment sources from the team's local archive."""
    scripts = (
        "failure_risk",
        "molecular",
        "graph_neural",
        "neural_stacking_bases",
        "neural_stacking",
        "program_activity",
        "last_two",
        "shift",
        "shift_gate",
        "shift_stability",
    )
    with ZipFile(source) as archive:
        for name in scripts:
            (key,) = [s for s in archive.namelist() if s.endswith(f"/part 2/src/{name}.py")]
            text = archive.read(key).decode()
            # These two checks predate the addition of 26-28 to the score table.
            if name in ("failure_risk", "molecular"):
                text = text.replace("from score_v1 import ", "from score_v1 import CONTROLS, ")
                text = text.replace(
                    '.set_index("model")', '.set_index("model").loc[list(CONTROLS)]'
                )
            # The companion refit now has its own output folder.
            if name == "last_two":
                text = text.replace(
                    "from companion_refit import DEST, swap_phase",
                    "from companion_refit import DEST as COMPANION, swap_phase\n"
                    "from program_activity import DEST",
                )
                text = text.replace('DEST / "other_phase.csv"', 'COMPANION / "other_phase.csv"')
            # These archived scripts used the original flat import layout.
            modules = {
                "features": "models.features",
                "knowledge": "models.knowledge",
                "m05_protocol_stack": "models.m05_protocol_stack",
                "companion_refit": "models.companion_refit",
                "submission_sprint": "common",
                "score_v1": "evaluation.score_v1",
                "validation": "evaluation.validation",
                "validation_splits": "evaluation.splits",
                "neural_stacking_bases": "variants.exploratory.neural_stacking_bases",
                "program_activity": "variants.exploratory.program_activity",
            }
            for old, new in modules.items():
                text = text.replace(f"from {old} import", f"from {new} import")
            text = text.replace("import score_v1", "from evaluation import score_v1")
            text = text.replace("import shift", "from variants.exploratory import shift")
            text = text.replace(
                "Run from part 2 with python src/shift.py.",
                "Run from part 2/src with python -m variants.exploratory.shift.",
            )
            code[f"part 2/src/variants/exploratory/{name}.py"] = text.encode()


def format_archived_code(code):
    """Format the copied sources without editing the historical versions."""
    with tempfile.TemporaryDirectory() as directory:
        files = {}
        for name, contents in code.items():
            if name.endswith(".py") and ("/midterm/" in name or "/exploratory/" in name):
                path = Path(directory) / Path(name).name
                path.write_bytes(contents)
                files[name] = path
        # Removing the old command-line drivers also leaves a few unused imports.
        subprocess.run(
            [
                "ruff",
                "check",
                "--isolated",
                "--no-cache",
                "--select",
                "F401",
                "--fix",
                directory,
            ],
            check=True,
        )
        subprocess.run(
            [
                "ruff",
                "format",
                "--isolated",
                "--no-cache",
                "--line-length",
                "96",
                "--target-version",
                "py312",
                directory,
            ],
            check=True,
        )
        for name, path in files.items():
            code[name] = path.read_bytes()


def pack(inputs):
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", preset=6) as archive:
        for name, data in sorted(inputs.items()):
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, BytesIO(data))
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--screens",
        type=Path,
        required=True,
        help="Path to the archived exploratory experiments ZIP",
    )
    args = parser.parse_args()
    code = {
        name: (HERE / name).read_bytes()
        for name in ("README.md", "run.py", "requirements-refit.txt")
    }
    for pattern in (
        "part 1/*.py",
        "part 1/q2_hint_inference.ipynb",
        "part 1/supplement/src/*.py",
        "part 2/src/**/*.py",
        "report/*.py",
        "verify.py",
        "requirements-replay.txt",
    ):
        for path in PROJECT.glob(pattern):
            code[path.relative_to(PROJECT).as_posix()] = path.read_bytes()

    inputs = {}
    for folder in (
        "data",
        "part 1/inputs",
        "part 1/results",
        "part 1/supplement/scored",
        "part 1/supplement/results",
        "part 2/predictions",
        "part 2/results",
        "part 2/submissions",
    ):
        for path in (PROJECT / folder).rglob("*"):
            if path.suffix not in {".csv", ".gz", ".npz", ".json"}:
                continue
            if {"archive", "saved"} & set(path.parts):
                continue
            inputs[path.relative_to(PROJECT).as_posix()] = path.read_bytes()
    for name in ("part 1/hint_part1_submission.csv", "part 2/submissions/LEDGER.md"):
        inputs[name] = (PROJECT / name).read_bytes()
    ledger = "part 2/submissions/LEDGER.md"
    inputs[ledger] = inputs[ledger].split(b"## Decision record")[0].rstrip() + b"\n"
    midterm(code, inputs)
    exploration(code, args.screens)
    format_archived_code(code)
    # Match the version that produced the paper PNG metadata.
    code["requirements-replay.txt"] = code["requirements-replay.txt"].replace(
        b"matplotlib==3.11.1", b"matplotlib==3.11.2"
    )
    checks = []
    for line in (PROJECT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if name.startswith("assignment/"):
            continue
        if sha256(inputs[name]).hexdigest() != digest:
            raise ValueError(f"Changed submission input: {name}")
        checks.append(line)
    code["SHA256SUMS"] = ("\n".join(checks) + "\n").encode()
    code["inputs.tar.xz"] = pack(inputs)
    dest = HERE / "dist/final.zip"
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w") as archive:
        for name, data in sorted(code.items()):
            if name.endswith(".py"):
                compile(data, name, "exec")
            entry = ZipInfo("final/" + name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    tmp.replace(dest)
    print(
        f"{dest} ({dest.stat().st_size:,} bytes, {len(code)} files, {len(inputs)} packed inputs)"
    )


if __name__ == "__main__":
    main()
