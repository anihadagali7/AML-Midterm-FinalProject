# Model development and report evidence

**We selected [file 26](part%202/submissions/p2_26_adaptive_history.csv) at 0.57719 public log loss.** Most of the improvement arrived when biomedical text and related-trial evidence entered the ensemble. The last change improved our best public result by 0.00008. The private result is unknown.

## Results to use in the report

Use the [restored splits](part%202/VALIDATION.md) for the headline comparison. Lower log loss is better. Each phase contributes equally. The public scores are team-reported.

| Model | Official | Forward | Longer gap | Grouped CV | Public |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen HINT, Part 1 | — | — | — | — | 0.61076 |
| Midterm 13 | 0.55430 | 0.53229 | 0.56133 | 0.57756 | 0.58465 |
| 01 · biomedical text and rates | 0.55517 | 0.52896 | 0.55764 | 0.57726 | 0.58153 |
| 07 · neighbors, pooling and program models | 0.55091 | 0.52700 | 0.55921 | 0.57586 | 0.57799 |
| 11 · specialization and calibration | 0.54625 | 0.52347 | 0.55465 | 0.57885 | 0.58133 |
| 15 · more program and neighbor weight | 0.55061 | 0.52752 | 0.56201 | 0.57677 | 0.57750 |
| 18 · 10% HINT-lite on single-phase trials | 0.55046 | 0.52711 | 0.56052 | 0.57692 | 0.57727 |
| 24 · 20% HINT-lite on single-phase trials | 0.55064 | 0.52708 | 0.55939 | 0.57752 | 0.57746 |
| **26 · adaptive history** | **0.55081** | **0.52684** | **0.55927** | **0.57602** | **0.57719** |
| 27 · cohort shift | 0.55034 | 0.52669 | 0.55899 | 0.57700 | 0.57781 |
| 28 · missing phase completion | 0.55081 | 0.52684 | 0.55927 | 0.57602 | 0.57745 |

[Midterm refit](part%202/results/validation/full/summary.csv) · [All 14 Final uploads](part%202/results/validation/scored.csv) · [Public ledger](part%202/submissions/LEDGER.md)

File 26 beat the Midterm refit on all four local summaries. The public gap was **0.00746** against the original Midterm upload and **0.03357** against pretrained HINT. The competitions share test IDs but may score different public subsets. HINT's supplied assets covered test inference. We have no comparable held-out local loss for those frozen checkpoints.

## What changed after the Midterm

The [Midterm ensemble](../Midterm/part2/MODEL_DEVELOPMENT.md) already used outcomes from similar trials. Ani's recency-weighted stack scored 0.58688. Adding a faster stack with more neighbor estimates reached 0.58609. Mixing in 20% of the earlier text and tree ensemble reached 0.58474, and increasing its share to 30% reached 0.58465. The private ranking of those last two models reversed by 0.00010.

Part 1 suggested two limitations. The Midterm model predicted success for 10 of 20 efficacy failure rows and 30 of 135 recruitment failure rows. It ranked Phase III well but flagged only 43% of failures at 0.5. These findings motivated richer representations and calibration checks. They cannot identify what caused each failure. [Stopping reasons](part%201/q3_stopping_reason_errors.md) · [Alternative metrics](part%201/q4_alternative_metrics.md)

The unchanged HINT predictions are the required Q2 result. In a [separate study](part%201/supplement/README.md), moving the Phase I mean from 0.494 toward a historical estimate of 0.617 raised it to 0.556. Public loss fell by 0.00161 to 0.60915 without changing within-phase ranking. File 26 uses neither the frozen outputs nor that adjustment.

## Which changes helped?

These ablations use the **original four checks**. The original forward windows omitted 27 unknown years. The restored splits above retain them in fitting. Compare rows within each table.

### Biomedical text

At the same 69.45% Midterm weight, we held CatBoost settings and three seeds fixed. The original one-seed rates result remains in the [standalone table](part%202/results/components.csv). The [matched comparison](part%202/results/text_ablation.csv) separates criteria counts from biomedical content.

| File 01 experiment | Official | Forward mean |
| --- | ---: | ---: |
| Midterm refit alone | 0.55430 | 0.53283 |
| Blend with historical rates and phase | 0.55212 | 0.53512 |
| Add inclusion and exclusion counts | 0.55556 | 0.53544 |
| Add biomedical embedding components | 0.55517 | 0.52858 |

Adding the embedding components reduced forward loss by **0.00686** versus rates and counts, and by **0.00424** versus the Midterm refit. The effect held in each forward period. Official validation favored the rates-only blend. The text representation combines eligibility criteria, diseases and drugs, so this comparison cannot separate individual fields.

### Neighbors, pooling and program history

The largest public step within the Final came between files 01 and 07. The reduction of 0.00354 accounts for 82% of the 0.00434 improvement from 01 to 26. To separate the changes locally we [averaged each contribution](part%202/src/variants/gain_audit.py) over all 24 orders of adding the four changes. This shares interactions among components. Only local predictions are available for this decomposition.

| Change from 01 to 07 | Official Δ | Forward Δ |
| --- | ---: | ---: |
| Reduce the base Midterm share to 65% | +0.000562 | −0.000094 |
| Substitute semantic neighbors for 20% of the base | −0.000263 | −0.000583 |
| Pool predictions for the same trial | −0.001194 | −0.000682 |
| Allocate 25% to the program models | −0.003369 | −0.000098 |

[Full attribution](part%202/results/attribution.csv) · [Original variants](part%202/results/variants.csv) · [File 15 ablations](part%202/results/comparisons.csv)

Pooling and neighbors accounted for 87% of the local forward improvement. The program models also include protocol features. Removing only their drug-program histories from file 15 increased official loss by 0.00204 and forward loss by about 0.00001. Removing pooling hurt all four checks. HINT-lite trailed the Midterm model alone but improved the blend on single-phase trials.

## Final selection

[File 26](part%202/README.md#selected-model) varies the neural contribution according to drug–indication coverage and gives 5% to a trial-level model using outcomes from earlier-starting fitting trials. Relative to 18, official validation worsened by 0.00036 while forward, longer-gap and grouped CV loss improved by 0.00027, 0.00125 and 0.00090. The public gain cannot be assigned to one of the two changes.

The team kept [18 as the fixed reference](part%202/SCORE_V1.md). The rule favored 27 over 26, but varying the neural weight by cohort membership lost 0.00062 publicly. File 28 reconstructed the missing phase for 140 mixed-phase trials. Its historical predictions tied 26 because all labeled mixed-phase trials had both phases. Simulations favored reconstruction, but public loss rose by 0.00026.

Graph message passing, learned stacking, molecular fingerprints, screening burden and earlier program activity did not justify another upload. We retained the scored models and the comparisons needed to explain selection. The same historical labels informed many decisions. Paired resampling does not correct for adaptive selection or future cohort changes.
