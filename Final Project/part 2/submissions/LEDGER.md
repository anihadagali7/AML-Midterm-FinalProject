# Part 2 | Reported submissions

**[File 18](p2_18_hint_single.csv) scored 0.57727, second on the public leaderboard as reported by the team on December 16.** The original follow-ups compare against [file 15](p2_15_history_step.csv). The [locked rule for new experiments](../SCORE_V1.md) compares against file 18. Lower log loss is better. Only files with a reported score live here. The team reported the Kaggle values. Files 11, 12, 15 and 17 were matched to the reported submission sequence. The upload history and private scores have not been independently verified.

| File | Change | Official | Forward mean | Four-split mean | Public Kaggle |
| --- | --- | ---: | ---: | ---: | ---: |
| [Midterm 13](../../../Midterm/part2/submissions/13_file10_legacy30.csv) | Local columns use Final data refit | 0.55430 | 0.53283 | 0.53820 | 0.58465 |
| [01](p2_01_mid70_knowtext30.csv) | 69.45% Midterm plus knowledge and text CatBoost | 0.55517 | 0.52858 | 0.53523 | 0.58153 |
| [07](p2_07_program_history.csv) | Add drug-program history and pool by trial | 0.55091 | 0.52712 | 0.53307 | 0.57799 |
| [11](p2_11_combined.csv) | Mixed-phase weights, HINT-lite and calibration | 0.54625 | 0.52272 | 0.52860 | 0.58133 |
| [12](p2_12_more_history.csv) | 31.25% program history, 18.75% neighbors | 0.55066 | 0.52746 | 0.53326 | 0.57761 |
| [15](p2_15_history_step.csv) | 37.5% program history, 22.5% neighbors | 0.55061 | 0.52800 | 0.53366 | 0.57750 |
| [17](p2_17_criteria_match.csv) | Add uncommon eligibility-line matches to 15 | 0.54991 | 0.52720 | 0.53288 | 0.57961 |
| [18](p2_18_hint_single.csv) | 10% HINT-lite on single-phase trials | 0.55046 | 0.52706 | 0.53291 | **0.57727** |
| [19](p2_19_mixed_23.csv) | Mixed II/III log odds reduced by 0.25 | 0.54995 | 0.52704 | 0.53277 | 0.57819 |
| [20](p2_20_confidence_single.csv) | Single-phase logits multiplied by 1.05 | 0.55064 | 0.52691 | 0.53284 | 0.57858 |
| [24](p2_24_hint_twenty.csv) | 20% HINT-lite on single-phase trials | 0.55064 | 0.52650 | 0.53254 | 0.57746 |
| [23](p2_23_hint_year.csv) | 18 with more weight on the year-aware program model | 0.55017 | 0.52711 | 0.53287 | 0.57782 |

The December 16 upload sequence was 18, 19, 20, 24, 23. Files 21, 22 and 25 were prepared locally and have no reported score. These local scores use the submitted weights and original Final split definitions. The earlier 0.5358 estimate for 01 used weights refitted while holding out each split. The 0.53523 value here uses one fixed weight fitted across all four splits. The splits overlap and the leaderboard informed follow-ups.

[Model decisions](../../MODEL_DEVELOPMENT.md) · [Evaluation and reproduction](../README.md) · [Variants through 17](../results/variants.csv) · [Submission hashes](../../SHA256SUMS)
