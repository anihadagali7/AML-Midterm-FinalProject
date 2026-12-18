# Refresh the two Gradescope uploads

Run these commands from `Final Project/`. Keep the submission directory limited to the two upload files. The builder copies the reviewed PDF from `report/final-report.pdf` and creates a code ZIP with one folder named `final`.

1. Review the report and run each numbered notebook from a fresh kernel using Python 3.12 and `requirements-replay.txt`. Save their outputs.
2. Build the files from the checkout. The build uses the sibling Midterm source and formats only the copied Midterm modules.

```sh
uv run --no-project --python 3.12 --with ruff==0.17.7 python packaging/build.py
```

3. Test a clean extraction. Open the three notebooks from the extracted `final/` folder to check their displayed results and run the cells there to test the archive independently.

```sh
work=$(mktemp -d)
unzip -q submission/final-code.zip -d "$work"
uv venv --python 3.12 "$work/env"
uv pip install --python "$work/env/bin/python" -r "$work/final/src/requirements-replay.txt"
"$work/env/bin/python" "$work/final/run.py"
cmp report/final-report.pdf submission/final-report.pdf
```

4. Upload `submission/final-code.zip` to **final-code** and `submission/final-report.pdf` to **final-report**. The builder never uploads either file.
