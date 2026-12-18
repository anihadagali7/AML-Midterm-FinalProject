# Part 1, Question 3: Midterm model errors by stopping reason (validation set)

## Setup

- **Model:** our final Midterm recipe (file 13), **fit on the 8,037 training rows only**, scoring the 1,013 rows
  in `outcome_val.csv`. Its validation phase-mean log loss is 0.55328. The predictions
  ([midterm_file13_val_predictions.csv](inputs/midterm_file13_val_predictions.csv)) come from the Midterm experiment
  record. Their IDs and labels match `outcome_val.csv` row for row.
- **Labels:** the ground-truth `stopping_reason_val.csv` covers 198 validation rows from 171 distinct trials, all of which failed
  (label = 0). 19 of them have two or three reasons, and they are counted in every category they belong to.
- **Error:** a row counts as *incorrectly predicted as successful* when the predicted P(success) is ≥ 0.5.
  Because every annotated trial failed, the error rate is the share of each category with p ≥ 0.5.
- Code: [q3_stopping_reason_errors.py](q3_stopping_reason_errors.py). Outputs: `q3_reason_errors.csv`,
  `q3_reason_errors_by_phase.csv` and `q3_reason_errors.png`. Intervals are 95% Wilson intervals.

## Results

| Stopping reason | # samples | Predicted successful | Fraction wrong | 95% CI | Mean P(success) |
| --- | ---: | ---: | ---: | --- | ---: |
| Safety | 21 | 5 | **0.238** | 0.11–0.45 | 0.40 |
| Funding | 9 | 2 | **0.222** | 0.06–0.55 | 0.44 |
| Efficacy | 20 | 10 | **0.500** | 0.30–0.70 | 0.56 |
| Recruitment | 135 | 30 | **0.222** | 0.16–0.30 | 0.37 |
| Other | 34 | 16 | **0.471** | 0.32–0.63 | 0.47 |
| *All annotated failures* | 198 | 54 | 0.273 | 0.22–0.34 | 0.40 |
| *Failed, no stopping reason* | 254 | 95 | 0.374 | 0.32–0.44 | 0.45 |
| *All failed validation rows* | 452 | 149 | 0.330 | 0.29–0.37 | 0.43 |

![False-success rate by stopping reason](results/q3_reason_errors.png)

**By phase:** fraction wrong, shown as wrong / n.

| Phase | Safety | Funding | Efficacy | Recruitment | Other |
| --- | --- | --- | --- | --- | --- |
| I | 0.38 (3/8) | 0.25 (1/4) | 1.00 (1/1) | 0.13 (3/24) | 0.75 (3/4) |
| II | 0.11 (1/9) | 0.00 (0/4) | 0.36 (4/11) | 0.17 (15/90) | 0.25 (5/20) |
| III | 0.25 (1/4) | 1.00 (1/1) | 0.62 (5/8) | 0.57 (12/21) | 0.80 (8/10) |

## Discussion

**Efficacy had the highest observed false-success rate.** The Midterm model called 10 of 20 efficacy failures successful, compared with 30 of 135 recruitment failures. Restrictive eligibility criteria can give early clues about enrollment difficulties. A trial's eventual response to treatment may be harder to infer from its protocol. This motivated testing outcomes from related drug programs in [Part 2](../MODEL_DEVELOPMENT.md).

**Other and unannotated failures need separate interpretations.** The model missed 16 of 34 failures marked Other. Another 254 failed rows lacked annotations, and the model missed 95 of them. We cannot infer their reasons from these labels. The annotated subset covers only 44% of the 452 failed rows (398 distinct failed trials).

**Phase changes the meaning of a 0.5 decision threshold.** Among recruitment failures, false successes rose from 3 of 24 in Phase I and 15 of 90 in Phase II to 12 of 21 in Phase III. The model assigned success to 81% of all Phase III validation rows. [Question 4](q4_alternative_metrics.md) compares this threshold behavior with the model's ranking.

Small groups and overlapping reasons limit the comparisons. Several phase-specific cells contain only one trial. The Wilson intervals describe row-level uncertainty within each group. They ignore dependence between phases of the same trial and cannot establish differences between groups.
