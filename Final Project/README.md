# Final Project | Clinical trial outcome prediction

## Gradescope submission

The [submission folder](submission/) contains the two files to upload separately.

| Assignment | Upload |
| --- | --- |
| `final-code` | [final-code.zip](submission/final-code.zip) |
| `final-report` | [final-report.pdf](submission/final-report.pdf) |

The code ZIP opens to a single `final/` folder. The Kaggle predictions are separate from the Gradescope uploads. To review the executed notebooks in this checkout, open [Part 1](01_part1.ipynb), [the selected ensemble](02_final_model.ipynb) or [the experiments](03_experiments.ipynb). Each runs independently in a Python 3.12 Jupyter environment with the [replay packages](requirements-replay.txt). See [packaging instructions](packaging/BUILD.md) to refresh both uploads.

## Project guide

Start with [model development and results](MODEL_DEVELOPMENT.md) for the comparison table, why each model changed and the controlled experiments. Use the [validation guide](part%202/VALIDATION.md) for how we evaluated changes and the [submission ledger](part%202/submissions/LEDGER.md) for exact files and scores.

## Reported results

| Comparison | Reported public log loss ↓ | Evidence |
| --- | ---: | --- |
| Part 1 · pretrained HINT, unchanged | 0.61076 | [Completed notebook](part%201/q2_hint_inference.ipynb) · [Predictions](part%201/hint_part1_submission.csv) |
| Midterm · file 13 | 0.58465 | [Original submission](../Midterm/part2/submissions/13_file10_legacy30.csv) · [Midterm private results](part%202/SCORE_V1.md#midterm-evidence) |
| Final Part 2 · file 26 | **0.57719** | [Recipe](part%202/README.md#selected-model) · [Predictions](part%202/submissions/p2_26_adaptive_history.csv) |

These are the team's reported public results through December 17. Use the unchanged HINT score for Q2. The [Phase I calibration study](part%201/supplement/README.md) scored 0.60915 in a separate experiment. Midterm 11 narrowly won the private comparison with Midterm 13. The Final private results are unknown. The [revised report](report/final-report.pdf) covers file 26. See the [assignment checklist and build instructions](report/README.md).

## Report checklist

The [assignment, pages 1 and 4–7](assignment/AML_2026___Final_Project.pdf) calls for the [provided template](https://www.overleaf.com/latex/templates/cvpr-2018-template/qgmrfntfbqns), at most six pages including figures, plus references. Include the class, team members and each person's contribution on the cover page.

| Section | What to include | Sources |
| --- | --- | --- |
| Abstract and introduction | Predict success probabilities on later trials. Give row and trial counts and the comparison metric. | [Dataset and scoring](part%202/VALIDATION.md#why-these-checks) · [Shared inputs](data/) |
| Related work and methods | Explain HINT's encoders, the Midterm baseline, and how our Final ensemble uses protocol text, treatment history and shared trial outcomes. | [HINT paper](assignment/HINT%20Paper.pdf) · [Q1](part%201/q1_hint_architecture.md) · [Midterm recipe](../Midterm/part2/MODEL_DEVELOPMENT.md) · [Final weights](part%202/README.md#selected-model) |
| Results | Include validation and Kaggle results, stopping-reason analysis, an alternative metric and an ablation. | [Q2 comparison](part%201/q2_hint_vs_midterm.md) · [Q3 counts](part%201/results/q3_reason_errors.csv) · [Q4 metrics](part%201/results/q4_metrics.csv) · [Controlled changes](part%202/results/comparisons.csv) |
| Discussion | Explain what the Midterm missed, what changed, and why our model could outperform HINT. Address overlapping splits, model selection and private uncertainty. | [Interpretation](MODEL_DEVELOPMENT.md#final-selection) · [Evidence available at upload time](part%202/VALIDATION.md#what-was-available-at-submission-time) |
| References and code | Cite papers, websites, ideas and code used. Submit the PDF and a separate folder named `final` with experiment and figure sources. | [Part 1 code and figures](part%201/README.md) · [Part 2 training and replay](part%202/README.md) · [Staff notebook](assignment/HINT_Final_Project.ipynb) |

For a compact figure, use the [stopping-reason plot](part%201/results/q3_reason_errors.png) with its [source](part%201/q3_stopping_reason_errors.py) or the [reliability diagram](part%201/results/q4_reliability.png) with its [source](part%201/q4_alternative_metrics.py). Stopping reasons are for evaluation only. Part 2 excludes the [Part 1 supplementary inputs](data/part1_only/).

## Verify without retraining

From `Final Project/`, in a Python 3.12 environment, run

```sh
python -m pip install -r requirements-replay.txt
python verify.py
```

The [verification script](verify.py) checks [file hashes](SHA256SUMS), submission IDs and probabilities, Q3/Q4 tables, Part 2 comparisons, the 13 restored splits, the frozen selection rule and all 14 scored Part 2 files. It replays saved probabilities on CPU. Hidden Kaggle outcomes cannot be recomputed here. Full model training has [additional dependencies](part%202/README.md#refit-the-models), including the Midterm implementation.

## Evidence retained

- Keep methods, interpretation and decision history in [MODEL_DEVELOPMENT.md](MODEL_DEVELOPMENT.md). Keep benchmark definitions and instructions in [VALIDATION.md](part%202/VALIDATION.md).
- Use `part 2/src/` for reproducible code, `predictions/` for the minimal inputs needed for replay, and `results/` for checked tables. The compressed fold records let the team reproduce results without training or Git history.
- Keep exploratory predictions, scratch tables, logs and caches local under `generated/` or `cache/`. Only move a scored CSV into [submissions](part%202/submissions/) with its ledger entry and hash. Include its recipe in replay checks.
