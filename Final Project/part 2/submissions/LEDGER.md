# Part 2 Kaggle submissions

| # | File | Recipe | Local mean (4 splits) | Kaggle log loss |
| --- | --- | --- | ---: | ---: |
| — | Midterm file 13 (reference) | Midterm recipe | 0.5382 (refit control) | 0.58465 |
| 01 | `p2_01_mid70_knowtext30.csv` | 0.695 · Midterm control + 0.305 · CatBoost(knowledge + PubMedBERT PCs), logit average | 0.5358 (LOSO) | 0.58153 |
| 07 | [`p2_07_program_history.csv`](p2_07_program_history.csv) | 75% of 02 + 15% program CatBoost + 10% program CatBoost with year, followed by shared-trial pooling | 0.53307 (fixed) | 0.57799 (3rd place at submission) |
| 11 | [Combined](followup/p2_11_combined.csv) | Phase-specific weights, HINT-lite and calibration | 0.52860 | 0.58133 |
| 12 | [More history](program_followup/p2_12_more_history.csv) | 31.25% program history and 18.75% semantic neighbors | 0.53326 | 0.57761 |
| 15 | [History step](program_followup/p2_15_history_step.csv) | 37.5% program history and 22.5% semantic neighbors | 0.53366 | **0.57750** |
| 17 | [Criteria matching](program_followup/p2_17_criteria_match.csv) | Adjust 15 using outcomes of trials sharing uncommon eligibility criteria | 0.53288 | 0.57961 |

Submission 15 improved on 07 by 0.00049. The [follow-up results](FOLLOWUP_RESULTS.md) document the reported score order, validation results and reproduction steps. The other generated variants have no reported Kaggle score.

The team reported 07's score and leaderboard rank on December 15, 2026. Its Kaggle loss was 0.00354 lower than submission 01 and 0.00666 lower than the Midterm reference.

## Initial variants 01–07

Each file has the 1,500 sample submission IDs in order and a finite `label` probability. The scores are phase-mean log loss. The forward average gives equal weight to the three chronological windows. The four-split average also includes official validation.

| Upload order | File | Change being tested | Official | Forward avg. | Four-split avg. |
| --- | --- | --- | ---: | ---: | ---: |
| Reference | [01](p2_01_mid70_knowtext30.csv) | Previously submitted ensemble | 0.55517 | 0.52858 | 0.53523 |
| 1 | [07 Program history](p2_07_program_history.csv) | Blend 75% of 02 with 15% program CatBoost and 10% program CatBoost with year, then apply the pooling from 05 | **0.55091** | 0.52712 | **0.53307** |
| 2 | [05 Shared-trial pooling](p2_05_shared_trial.csv) | Start from 02 and share a prediction across both rows of the same trial, with more weight on its earlier phase | 0.55420 | 0.52709 | 0.53387 |
| 3 | [04 Protocol stack](p2_04_protocol_stack.csv) | Blend 75% of 02 with 15% protocol CatBoost and 10% protocol CatBoost with year | 0.55487 | 0.52769 | 0.53448 |
| 4 | [06 Phase III uplift](p2_06_phase3_uplift.csv) | Start from 02 and add 0.14 to the log-odds of Phase III-only trials | 0.55663 | **0.52647** | 0.53401 |
| 5 | [02 Semantic neighbors](p2_02_semantic_neighbors.csv) | Blend 65% Midterm, 15% knowledge and text CatBoost, and 20% CatBoost with semantic-neighbor features | 0.55540 | 0.52772 | 0.53464 |

Compare 02 with 01 for semantic neighbors, 04, 05 and 06 with 02 for their respective changes, and 07 with 05 for program history. The blends average logits. The Phase III adjustment gave the lowest loss on the latest window at 0.44498 and raised official loss. The shared-trial variant improved in all four splits and pools 58 paired trials in the test set. The program-history variant improved in three splits and raised loss on the latest window from 0.44899 to 0.45152. The gains are exploratory because the splits informed variant selection.

The matched ablation for 07 kept the seeds, tree settings, blend weights and pooling fixed. Adding program history reduced the four-split average from 0.53347 to 0.53307. The per-split changes were −0.00146 on official, −0.00088 on w2007, −0.00012 on w2009 and +0.00085 on w2011.

The [phase-specific blend](reserve/p2_03_phase_blend.csv) is a reserve. It reached a 0.53584 four-split average when each split was scored with blend weights fitted on the other splits, excluding trials present in the held-out split. The [score CSV](SPRINT_SCORES.csv) gives the individual window scores.

### Model changes and reproduction

- [Protocol stack](../m05_protocol_stack.py) separates inclusion and exclusion language, builds grouped out-of-fold text scores, and adds trial-design features and existing historical-rate features.
- [Program history](../m06_program_history.py) adds grouped out-of-fold counts and success-rate deviations by phase for drugs, drug–disease pairs, drug–ICD pairs and target–ICD pairs. It averages two CatBoost seeds per endpoint. `--ablation` fits the same models with the program-history fields omitted.
- [Interaction kernel](../m04_interaction_kernel.py) combines sparse protocol, indication, treatment and SMILES similarities. Its standalone results trailed the existing ensemble, so it appears only in the reserve blend.
- [Submission script](../submission_sprint.py) reuses the saved predictions, checks IDs and probability ranges, writes the upload CSVs, and scores them on all four splits.

From `Final Project/part 2`, use the same Python dependencies as the existing experiments.

```sh
python m04_interaction_kernel.py
python m05_protocol_stack.py
python m06_program_history.py
python m06_program_history.py --ablation
python submission_sprint.py
```
