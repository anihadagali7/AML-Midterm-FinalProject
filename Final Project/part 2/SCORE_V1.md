# Part 2 selection rule · locked December 16

[Scorer](src/evaluation/score_v1.py) · [Six controls and three final candidates](results/validation/score_v1/scores.csv) · [All eight checks](results/validation/score_v1/checks.csv) · [Phase differences](results/validation/score_v1/phases.csv)

Keep Final file 18 fixed as the reference for every run. Use the same [13 restored splits](VALIDATION.md) and compute candidate minus reference log loss, weighting phases equally. Negative means improvement. For each grouped CV repeat pool the three out-of-fold predictions by row before scoring, then average the two repeat scores.

| Quantity | Definition |
| --- | --- |
| F | Forward differences, weighted 25%, 25%, 50% for 2008–09, 2010–11, 2012–13 |
| G | Same weights for the same evaluation periods with a two-year training gap |
| W | Largest positive difference among six separate chronological checks, official validation and pooled grouped CV, or zero if none regresses |
| S | **0.40 F + 0.40 G + 0.20 W**, lower is better |

S ranks candidates against 18. It does not estimate an absolute Kaggle score. The time windows reuse outcomes across forecast designs. The weights reflect our priorities, without treating the windows as independent evidence.

Run 2,000 paired Poisson(1) bootstrap draws, NumPy default_rng seed 20261106. Each trial receives the same weight across all its phases, windows, models and repeats in a draw. Recompute the worst regression and full score on each draw. Report the 2.5th and 97.5th percentiles and fraction strictly below zero. The latter is undefined as a comparison for 18 itself. The draws condition on fitted models and cannot account for model selection, future cohort shift or the unknown leaderboard partition.

## Decisions

We prioritized negative scores with at least 75% bootstrap support for review and inspected phase regressions and sensitivity to individual trials. Public scores stayed outside the calculation. We already knew the six control results when defining the rule, so comparisons through file 24 are retrospective.

| File | S against 18 | Draws below zero | Public loss |
| --- | ---: | ---: | ---: |
| 18 · reference | 0 | — | 0.57727 |
| 24 | −0.000313 | 79.85% | 0.57746 |
| **26 · selected** | −0.000634 | 98.00% | **0.57719** |
| 27 | −0.000902 | 99.95% | 0.57781 |
| 28 | −0.000634 | 98.00% | 0.57745 |

File 26 beat 24 in 84.6% of paired draws. File 27 beat 26 in 79.35%, yet lost by 0.00062 publicly. File 28 matched 26 by construction on the complete historical pairs. The [missing-phase simulation](VALIDATION.md#what-was-available-at-submission-time) favored 28, but public loss rose by 0.00026. We chose [26](submissions/LEDGER.md) for its 0.00008 public improvement over 18. These draws cannot establish that the public gain will transfer to private scoring.

## Midterm evidence

The team reported these Part 2 scores from Kaggle. The labels and the membership of either competition's private subset are unavailable.

| Midterm file | Public | Private |
| --- | ---: | ---: |
| [11](../../Midterm/part2/submissions/11_file10_legacy20.csv) | 0.58474 | **0.60449** |
| [13](../../Midterm/part2/submissions/13_file10_legacy30.csv) | **0.58465** | 0.60459 |

The public ranking reversed by a small margin. These two results are insufficient to validate any ranking rule. Neither score is used for fitting or scoring.

## Replay

From `part 2/src` run `python -m compare_finalists` to reproduce the nine-model tables in `generated/benchmark/score_v1/` and print the paired comparisons. Run `python -m evaluation.score_v1` for the original six controls in `generated/benchmark/controls/`. Use `python -m evaluation.test_score_v1` to check weights, reference, paired draws and split differences.
