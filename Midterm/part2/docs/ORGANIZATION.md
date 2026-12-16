# Running the organized Part Two project

The [folder map](../README.md#folder-map) lists the preserved sources, inputs,
notebooks and scored submissions. The [path mapping](../layout.json) records
the earlier migration within Part 2. The launcher creates `experiments/` on
demand for generated output. Both that directory and `.runtime/` are ignored.
The [selected evidence](../../evidence/README.md) stays separate.

## Commands

Run these from the repository root using the [Part 2 environment](../requirements/README.md)
and a clone with history and score tags.

```sh
make -C Midterm/part2 check
python3 Midterm/part2/run.py list
python3 Midterm/part2/run.py verify_submission_tags.py
```

Make uses `python3` from the active environment. Override it with
`PYTHON=/absolute/path/to/python` when needed. Input and output arguments stay
relative to the directory from which you launch the command.

To reproduce all-submission benchmarks, extensions or sprints, start from
the [historical checkout](../../README.md#historical-experiments-and-notebook-builds).
Those [Make targets](../Makefile) use saved splits and predictions from the archive.
See the [cache guide](CACHE_REPRODUCTION.md) and the [sprint report](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part2/experiments/leaderboard_sprint/RESULTS.md)
before running training or export commands.

## Why the launcher exists

Historical scripts compute their data paths from their own location, and saved
manifests check source hashes. Editing all those scripts merely to move files
would change the provenance of the recorded experiments. The standard-library
[launcher](../run.py) instead builds an ignored `.runtime/part2/` directory with
byte-identical Python copies and links to canonical data, notebooks, protocols,
results, and submissions. It also preserves the sibling Part 1 path used only
by reason-error analysis. Data and fitted models are not copied.

Execute scripts through `run.py` or Make, and edit the canonical files in
`src/` or `tests/`. Changes to those files are copied on the next invocation.
Never edit `.runtime/`; it is disposable and regenerated as needed. Historical
notebook cells that write Python files now write only these execution copies.
Each notebook has a small initial setup cell so running it from `notebooks/`
finds the correct working directory. The original cells and saved outputs are
preserved. Report generation reinstalls that setup cell if it regenerates a
notebook and updates generated Markdown links for the organized paths.

Source edits that change a model still change its hash normally; the launcher
does not bypass provenance assertions or assign existing scores to new recipes.
Frozen protocol documents retain their historical command spellings; translate
them using the launcher convention above. Git tags still identify the exact
original submission records and artifacts.

## Reorganization verification

The [verification record](layout_verification.json) records the checks against
the pre-move commit: preserved source/data/protocol bytes, unchanged saved
artifacts, notebook execution, benchmark rescoring, tagged submissions, and
native replay of the winning model. Current layout tests cover isolation of notebook-written source copies, notebook startup, migrated report links and fresh output directories.
