# Midterm

Read the [submitted report](submission/report.pdf) for the conclusions and the
[combined LaTeX source](report/main.tex) for the tables and methods. The two
tasks predict different things. Only the second provides a prediction model for
the [Final Project](../Final%20Project/MODEL_DEVELOPMENT.md).

| Task | Selected model and reported Kaggle score | Evidence |
| --- | --- | --- |
| [Part 1 · Why did a trial stop?](part1/README.md) | [80% anchored + 20% Cand2](part1/submissions/candidates/anchored80_cand2_inductive20.csv) · **0.89935** sample-wise F1, higher is better | [Model comparisons](part1/REPORT_GUIDE.md) · [Hand-in notebooks](submission/midterm/part1/README.md) |
| [Part 2 · Will a trial succeed?](part2/README.md) | [File 13](part2/submissions/13_file10_legacy30.csv) · **0.58465** phase-mean log loss, lower is better | [Model decisions](part2/MODEL_DEVELOPMENT.md) · [Hand-in notebooks](submission/midterm/part2/README.md) |

The [hand-in](submission/) retains the original files from Git. Use the winning
CSV inside each numbered notebook folder. The older file directly under
`submission/midterm/` named `part1_best_submission.csv` predates the winning blend.
The separate drafts under each part's `report/` folder also predate the combined report.

## What carried into the Final Project

The Midterm [time-based comparisons](part2/MODEL_DEVELOPMENT.md#what-carried-forward)
suggested that recent outcomes could be especially useful for later cohorts.
That idea motivated two independent tests. Final Part 1 kept the required HINT
prediction unchanged and tested a separate Phase I adjustment. Final Part 2
refit file 13 as a control and tested features from related trials.
[The Final Project comparisons](../Final%20Project/MODEL_DEVELOPMENT.md)
distinguish the original scores, the refit and the new models.

## Check the winners

From the repository root with Python and NumPy installed, run

```sh
python3 Midterm/verify.py
```

This checks both copies of each winning CSV against its score record, verifies
the saved [component scores](evidence/README.md), and recomputes the labels and
probabilities in ID order. It runs offline without fitting models or querying Kaggle.
For the Part 2 tests and six historical score tags, use a checkout with Git history,
tags and the [Part 2 environment](part2/requirements/README.md).

```sh
make -C Midterm/part2 check
```

The [Final Project refit](../Final%20Project/part%202/README.md#refit-the-models)
uses the preserved Midterm implementation directly. It needs no archived outputs.

## Historical experiments and notebook builds

The saved notebooks, results and scored artifacts are here. The original
research directories and the inputs used by the notebook builders are in
[the pre-move snapshot](https://github.com/anihadagali7/AML-Midterm-FinalProject/tree/5f0c3304b7073dad3f36a9d1f46e630b840cdabb).
Older instructions and manifests use paths relative to that repository root.
For a single report, read it directly from Git.

```sh
git show 5f0c3304:part2/experiments/leaderboard_sprint/RESULTS.md
```

For full historical workflows, use a separate checkout of that snapshot.
It contains about 881 MB of experiment files. From the current repository root, run

```sh
git worktree add --detach ../AML-Midterm-archive 5f0c3304b7073dad3f36a9d1f46e630b840cdabb
cd ../AML-Midterm-archive
```

Follow the Part 1 or Part 2 packaging guide **in that checkout** to regenerate
the portable notebooks and resources. Fitted caches were excluded from Git.
The [cache guide](part2/docs/CACHE_REPRODUCTION.md) describes which ones need rebuilding.
