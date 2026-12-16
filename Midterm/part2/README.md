# Part Two: start here

**Best scored submission: [file 13](submissions/13_file10_legacy30.csv),
Kaggle log loss 0.58465 (user-reported first place).** Lower is better.
File 15 scored 0.58492; file 16 remains unsubmitted.

The [strict comparisons](../submission/midterm/part2/results/common_benchmark.csv) and [replay data](../evidence/README.md) are available locally. The finalized notebooks and
hand-in entry point are in [submission/midterm/part2/](../submission/midterm/part2/README.md).
The portable ZIP builder requires the [historical checkout](../README.md#historical-experiments-and-notebook-builds).

## What do you want to do?

| Task | Start here |
| --- | --- |
| Read or build the finalized hand-in | [Final Part 2 notebooks](../submission/midterm/part2/README.md) and [package builder](packaging/README.md) |
| Understand why we chose the final model | [Model development and tuning history](MODEL_DEVELOPMENT.md) |
| Find the exact winning CSV | [13_file10_legacy30.csv](submissions/13_file10_legacy30.csv) |
| Compare models and understand the latest decision | [Submission sprint results](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part2/experiments/leaderboard_sprint/RESULTS.md) |
| Understand CV, time splits, and preprocessing | [Testing methodology](docs/LOCAL_TESTING.md) |
| Read executed analyses | [Notebook guide](notebooks/README.md) |
| Find or edit the implementation | [Source-code guide](src/README.md) |
| Reproduce results or rebuild model caches | [Running the organized project](docs/ORGANIZATION.md), then [cache reproduction](docs/CACHE_REPRODUCTION.md) |
| Look up a score, commit, or tag | [Score ledger](submissions/leaderboard_results.json) and [submission history](submissions/HISTORY.md) |

## Folder map

| Folder | Contents |
| --- | --- |
| [data/](data/README.md) | Supplied train, validation, test, sample submission, and pathway CSVs |
| [src/](src/README.md) | Preserved model, benchmark, export, and reporting scripts |
| [notebooks/](notebooks/README.md) | Executed notebooks with saved outputs and implementation source |
| [docs/](docs/README.md) | Methodology, frozen experiment protocols, reproduction instructions, and historical overview |
| [Historical experiments](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part2/experiments/README.md) | Full reports, manifests and figures in the archived snapshot |
| [submissions/](submissions/) | Numbered prediction CSVs, exact-score records, and the live score ledger |
| [tests/](tests/) | Benchmark/model checks and folder-layout checks |
| [requirements/](requirements/README.md) | Pinned dependencies for the different workflows |
| [logs/](logs/README.md) | Historical console output; use experiment reports for conclusions |

The final recipe is **70% file 10 + 30% our original text/tree ensemble**,
with supervised components refitted on all 9,050 labeled rows. The
[development guide](MODEL_DEVELOPMENT.md#the-final-recipe-and-data-boundaries)
explains the components, pooled CV, and use of unlabeled test text for
vocabulary/IDF fitting in the Ani-derived components.

## Run checks or an experiment

From the repository root with the [dependencies](requirements/README.md) installed, run

```sh
python3 Midterm/verify.py
make -C Midterm/part2 check
python3 Midterm/part2/run.py list
```

The [launcher guide](docs/ORGANIZATION.md#commands) distinguishes current checks
from reproducing archived experiments. The [Final Project control](../../Final%20Project/part%202/src/m00_midterm_control.py)
calls the same launcher to import the original model code.

For the earlier initial-model tables and Part 1 reason-error analysis, see the
[historical experiment overview](docs/EXPERIMENT_OVERVIEW.md). The detailed phase
reports retain unsuccessful trials and superseded recommendations with context.
