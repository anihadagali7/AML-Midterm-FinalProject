# AML coursework

## [Final Project · Clinical trial outcomes](Final%20Project/README.md)

**[Gradescope submission folder](Final%20Project/submission/)** · [Code ZIP](Final%20Project/submission/final-code.zip) · [Report PDF](Final%20Project/submission/final-report.pdf)

Read the executed notebooks for [Part 1](Final%20Project/01_part1.ipynb), [the selected ensemble](Final%20Project/02_final_model.ipynb) and [the experiments](Final%20Project/03_experiments.ipynb).

[Report checklist and figures](Final%20Project/README.md#report-checklist) · [Model development](Final%20Project/MODEL_DEVELOPMENT.md) · [Validation and replay](Final%20Project/part%202/VALIDATION.md) · [Submission ledger](Final%20Project/part%202/submissions/LEDGER.md)

The [Part 1 evaluation](Final%20Project/part%201/README.md) uses the original pretrained HINT predictions.
[Part 2](Final%20Project/part%202/README.md) selects file 26. Read the [revised report](Final%20Project/report/final-report.pdf) or [edit and rebuild it](Final%20Project/report/README.md).

| Comparison | Reported public log loss |
| --- | ---: |
| [Pretrained HINT](Final%20Project/part%201/hint_part1_submission.csv) | 0.61076 |
| [Midterm Part 2, file 13](Midterm/part2/submissions/13_file10_legacy30.csv) | 0.58465 |
| [Final Part 2, file 26](Final%20Project/part%202/submissions/p2_26_adaptive_history.csv) | **0.57719** |

## [Midterm](Midterm/README.md)

[Replay both winners](Midterm/README.md#check-the-winners) · [Hand-in materials](Midterm/submission/README.md) · [Report PDF](Midterm/submission/report.pdf) · [Report source](Midterm/report/main.tex)

- [Midterm Part 1](Midterm/part1/README.md) predicted stopping reasons. The selected anchored/Cand2 blend scored 0.89935 sample-wise F1.
- [Midterm Part 2](Midterm/part2/README.md) predicted trial outcomes. The [model history](Midterm/part2/MODEL_DEVELOPMENT.md) explains how recency weighting and recent neighbors entered file 13.
