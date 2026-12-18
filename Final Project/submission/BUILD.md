# Building the Gradescope code ZIP

Upload `dist/final.zip` to the final-code assignment. The report PDF goes to the separate report assignment. The ZIP contains a single `final/` folder. The included `README.md` and `run.py` are intended for use inside that folder after extraction.

To rebuild on the project machine from `Final Project/submission` with uv and Python 3.12, run

```sh
archive="$(git rev-parse --path-format=absolute --git-common-dir)/local-archives/final-experiments-2026-12-17.zip"
uv run --no-project --python 3.12 --with ruff==0.17.7 python build.py --screens "$archive"
```

The builder reads the Final Project and Midterm source trees and ten Python files from the local experiment archive. On another machine, provide the path to that archive with `--screens`. The finished submission contains the source and runs independently of Git and the archive. The repository environment, model weights, caches, prior reports and experiment output directories stay out of the ZIP.

To check the upload in a clean directory, run

```sh
work=$(mktemp -d)
unzip -q dist/final.zip -d "$work"
uv venv --python 3.12 --seed "$work/env"
"$work/env/bin/python" -m pip install -r "$work/final/requirements-replay.txt"
"$work/env/bin/python" "$work/final/run.py"
```
