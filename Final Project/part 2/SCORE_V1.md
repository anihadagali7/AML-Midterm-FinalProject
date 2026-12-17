# Part 2 selection rule · locked December 16

[Scorer](src/score_v1.py) · [Six reference files](results/validation/score_v1/scores.csv) · [All eight checks](results/validation/score_v1/checks.csv) · [Phase differences](results/validation/score_v1/phases.csv)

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

Prioritize negative scores with at least 75% bootstrap support for review, especially over 90%. Inspect phase regressions, sensitivity to individual trials, and similarity to 18 and 24 before recommending an upload. Preserve the forecasts before receiving scores. Public results stay outside the calculation. A large miss should trigger a review of file alignment, calibration and cohort shift before spending another slot. Keep this rule unchanged throughout the batch.

The six existing controls were known when choosing the rule. Their ordering is retrospective. File 24 scored −0.000313 against 18, with 79.85% bootstrap support and an interval spanning zero. File 18 remains the public leader among our uploads.

## Midterm evidence

The team reported these Part 2 scores from Kaggle. The labels and the membership of either competition's private subset are unavailable.

| Midterm file | Public | Private |
| --- | ---: | ---: |
| [11](../../Midterm/part2/submissions/11_file10_legacy20.csv) | 0.58474 | **0.60449** |
| [13](../../Midterm/part2/submissions/13_file10_legacy30.csv) | **0.58465** | 0.60459 |

The public ranking reversed by a small margin. These two results are insufficient to validate any ranking rule. Neither score is used for fitting or scoring.

## Replay

From this directory run `python src/score_v1.py` to write disposable results in `generated/benchmark/score_v1/` and `python src/test_score_v1.py` to verify the weights, reference, paired draws and independently recorded split differences. New experiments pass a callback returning held-out logits to `score_v1.run`. Each callback gets the training split, evaluation features without labels, saved component predictions and copies of the control logits. The archived tables remain unchanged.
