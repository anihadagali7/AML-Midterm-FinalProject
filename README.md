# AML coursework

## [Final Project · Clinical trial outcomes](Final%20Project/README.md)

[Report checklist and figures](Final%20Project/README.md#report-checklist) · [Model development](Final%20Project/MODEL_DEVELOPMENT.md) · [Validation and replay](Final%20Project/part%202/VALIDATION.md) · [Submission ledger](Final%20Project/part%202/submissions/LEDGER.md)

The [Part 1 evaluation](Final%20Project/part%201/README.md) uses the original pretrained HINT predictions.
[Part 2](Final%20Project/part%202/README.md) develops and tests the new ensemble.

| Comparison | Reported public log loss |
| --- | ---: |
| [Pretrained HINT](Final%20Project/part%201/hint_part1_submission.csv) | 0.61076 |
| [Midterm Part 2, file 13](Midterm/part2/submissions/13_file10_legacy30.csv) | 0.58465 |
| [Final Part 2, file 18](Final%20Project/part%202/submissions/p2_18_hint_single.csv) | **0.57727** |

## [Midterm](Midterm/README.md)

[Replay both winners](Midterm/README.md#check-the-winners) · [Hand-in materials](Midterm/submission/README.md) · [Report PDF](Midterm/submission/report.pdf) · [Report source](Midterm/report/main.tex)

- [Midterm Part 1](Midterm/part1/README.md) predicted stopping reasons. The selected anchored/Cand2 blend scored 0.89935 sample-wise F1.
- [Midterm Part 2](Midterm/part2/README.md) predicted trial outcomes. The [model history](Midterm/part2/MODEL_DEVELOPMENT.md) explains how recency weighting and recent neighbors entered file 13.
