# Part 2 results for December 15, 2026

[15 — History step](program_followup/p2_15_history_step.csv) had the lowest reported Kaggle log loss, **0.57750**. This improved on 07 by 0.00049, on 01 by 0.00403 and on Midterm file 13 by 0.00715.

| Submission | Local four-split mean | Reported Kaggle log loss |
| --- | ---: | ---: |
| [07 — Previous best](p2_07_program_history.csv) | 0.533070 | 0.57799 |
| [11 — Combined](followup/p2_11_combined.csv) | 0.528602 | 0.58133 |
| [12 — More history](program_followup/p2_12_more_history.csv) | 0.533260 | 0.57761 |
| [15 — History step](program_followup/p2_15_history_step.csv) | 0.533656 | **0.57750** |
| [17 — Criteria matching](program_followup/p2_17_criteria_match.csv) | 0.532878 | 0.57961 |

The first score comes from the [submission ledger](LEDGER.md). The team reported the remaining four scores in sequence. We matched each score to the file recommended immediately beforehand. We could not independently verify the upload history or the private leaderboard.

## What changed

From 07 to 12 to 15, the program-history weight increased from 25% to 31.25% to 37.5%. Semantic-neighbor weight also increased, while the Midterm and knowledge-text weights fell. The results support the combined change on the reported leaderboard. They cannot isolate the effect of any one feature. The team used leaderboard feedback to select follow-ups, and local validation favored different blends. For example, 17 added a smoothed adjustment from trials with matching eligibility lines. It improved three local splits but raised Kaggle loss by 0.00211 relative to 15.

## Reproduce 15

Run `python program_followup.py` from `Final Project/part 2` with the saved component predictions. Submission 15 averages logits with weights of 38.75% for `mid_file13`, 22.5% for `kt2_nn`, 1.25% for `knowtext_cb`, 22.5% for `program_tree` and 15% for `program_year`. It keeps 07's pooling for rows of the same trial and converts the resulting logits back to probabilities. The output contains 1,500 rows.

SHA-256 of the winning local CSV is `7f69f30752dc83865c3d8675ee78d2f5662a203c592c2b955bfec341a99dea53`.

Run `python followup.py` to reproduce 11 and `python criteria_match.py` after generating 15 to reproduce 17.
