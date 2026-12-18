"""Build the Gradescope archive from this checkout with Python 3.12."""

import json
import shutil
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


def format_archived_code(code):
    """Format the copied sources without editing the historical versions."""
    with tempfile.TemporaryDirectory() as directory:
        files = {}
        for name, contents in code.items():
            if name.endswith(".py") and "/midterm/" in name:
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
    code = {}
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
    format_archived_code(code)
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
    # The top level has three reading paths. Keep the supporting project layout
    # intact so relative imports and evidence checks run just as in a checkout.
    code["requirements-refit.txt"] = (HERE / "requirements-refit.txt").read_bytes()
    code = {"src/" + name: data for name, data in code.items()}
    code["README.md"] = (HERE / "README.md").read_bytes()
    code["run.py"] = (PROJECT / "run.py").read_bytes()
    for name in ("01_part1.ipynb", "02_final_model.ipynb", "03_experiments.ipynb"):
        notebook = (PROJECT / name).read_bytes()
        for cell in json.loads(notebook)["cells"]:
            if cell["cell_type"] == "code" and (
                cell["execution_count"] is None
                or any(output["output_type"] == "error" for output in cell["outputs"])
            ):
                raise ValueError(f"Run every cell successfully in {name} before building")
        code[name] = notebook

    dest = PROJECT / "submission/final-code.zip"
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w") as archive:
        for name, data in sorted(code.items()):
            if name.endswith(".py"):
                compile(data, name, "exec")
            entry = ZipInfo("final/" + name)
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    report = dest.with_name("final-report.pdf")
    staged_pdf = report.with_suffix(".tmp")
    shutil.copyfile(PROJECT / "report/final-report.pdf", staged_pdf)
    tmp.replace(dest)
    staged_pdf.replace(report)
    print(f"{report} ({report.stat().st_size:,} bytes)")
    print(
        f"{dest} ({dest.stat().st_size:,} bytes, {len(code)} files, {len(inputs)} packed inputs)"
    )


if __name__ == "__main__":
    main()
