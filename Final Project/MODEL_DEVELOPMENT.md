# Model development and report evidence

**Do more recent trials give better evidence about future outcomes?** The Midterm raised this question. We used it independently in both final tasks. With pretrained HINT we tested a change to the average predicted success rate. In our own models we also let recent outcomes from related trials influence individual predictions.

## Results to use in the report

| Model | Official validation | Forward mean | Reported public log loss ↓ |
| --- | ---: | ---: | ---: |
| Pretrained HINT, Q2 | — | — | 0.61076 |
| Midterm file 13 | 0.55430 | 0.53283 | 0.58465 |
| Final 01, Midterm plus knowledge and text | 0.55517 | 0.52858 | 0.58153 |
| Final 07, shared trials and program history | 0.55091 | 0.52712 | 0.57799 |
| Final 15, greater weight on history and similar trials | 0.55061 | 0.52800 | 0.57750 |
| **Final 18, 10% HINT-lite on single-phase trials** | **0.55046** | 0.52706 | **0.57727** |
| Final 24, 20% HINT-lite on single-phase trials | 0.55064 | 0.52650 | 0.57746 |

File 18 scored **0.00738 lower than Midterm 13** and **0.03349 lower than pretrained HINT** on the reported public leaderboards. Those gaps compare competitions whose public subsets may differ. Both 18 and 24 improved on the refitted Midterm control on all four original checks. The 0.00019 public difference between them is small. The [restored Midterm validation](part%202/VALIDATION.md) adds trial-grouped CV and longer forecast gaps.

The forward column here uses the original four-check protocol. File 18 scored 0.52706 in this table and 0.52711 after restoring the Midterm training IDs. Use one protocol throughout a comparison. The [restored results](part%202/results/validation/scored.csv) were completed after those uploads.

Local columns use the [same Final data splits](part%202/README.md#evaluation) and equal weight per phase. The Midterm Kaggle result comes from the original submission, while the local columns use its refit on the Final inputs. The supplied HINT assets covered the test set. We leave the local HINT cells empty because the historical approximation used different inputs. The [local table through 17](part%202/results/variants.csv) and [Kaggle ledger](part%202/submissions/LEDGER.md) include unsuccessful follow-ups.

## 1. Why we carried recency forward

The labeled trials with known start dates run through 2013. The 1,500 test rows begin in 2014 or later. In the [Midterm comparisons](../Midterm/part2/MODEL_DEVELOPMENT.md), a faster recency model with additional neighbors helped on time-based checks even when the supplied validation result weakened. Midterm file 13 combined that approach with the original ensemble. It became our control.

We checked the underlying assumption directly. At each of three cutoffs we estimated a success probability per phase from earlier trials and scored the next two years. The average log loss fell from **0.65567 with equal weights to 0.63795 with recency weights**. For an observation three years older, the weight is about 37% as large. These [simple forecasts](part%201/supplement/results/historical_prior_scores.csv) test how well historical rates transfer. They do not measure the effect of removing recency from the full ensemble.

## 2. What we learned from Part 1

**Frozen HINT.** We ran the three supplied checkpoints as directed. HINT's mean Phase I probability was 0.494, compared with 0.567 in the historical labels. Phase I also had the weakest agreement with the Midterm model. That suggested a calibration experiment. The test outcomes are hidden, so the historical gap alone cannot establish the true test rate. [Q1 architecture](part%201/q1_hint_architecture.md) · [Q2 comparison](part%201/q2_hint_vs_midterm.md)

**Supplementary calibration.** We moved the Phase I mean halfway toward the recency-weighted estimate of 0.617. Adding one constant to the log odds raised the mean to 0.556 and preserved the ordering of all Phase I trials. The reported loss improved by **0.00161**, from 0.61076 to 0.60915. This shows that a change in probability level helped on the scored rows without changing within-phase ranking. It does not establish that recency was the only way to choose a useful shift. Other [adjustments](part%201/supplement/README.md) performed worse. Use the direct checkpoint result for Q2.

**Midterm error analysis.** The Midterm model predicted success for 10 of 20 annotated efficacy failures and 30 of 135 recruitment failures. These are small, overlapping groups. At a 0.5 threshold it detected just 43% of Phase III failures despite a Phase III ROC-AUC of 0.795. This motivated two separate tests in Part 2. Could treatment history supply information missing from protocol text? Would adjusting probabilities transfer across cohorts? We used stopping reasons only for the analysis. [Q3 counts](part%201/results/q3_reason_errors.csv) · [Q4 metrics](part%201/results/q4_metrics.csv)

## 3. How Part 2 developed

| Decision | Why we tried it | What changed our next choice |
| --- | --- | --- |
| Refit Midterm file 13 | The Final files contain cleaned ICD codes. Use the same inputs and splits for each comparison. | The control remained strong at 0.53283 forward loss. Keep it as a component. |
| Add biomedical text and historical outcomes, 01 | Separate inclusion and exclusion criteria and represent drugs and diseases using PubMedBERT. Estimate how related trials performed. | Knowledge and text CatBoost alone scored 0.54034 forward. Blending with the Midterm improved all three forward windows and Kaggle, despite a small official validation loss. |
| Test HINT-lite and other representations | Test whether attention over trial components, explicit phase rates or similarity kernels could replace the control. | HINT-lite scored 0.54024 forward. Training it longer scored 0.54220. Phase-specific rates and standalone kernels also trailed the control. Keep the strongest complementary features. |
| Test neighbors, protocol design and pooling, 02–06 | Similar indications and eligibility criteria may share risks. A trial can also appear in two phases with one outcome. | Adding semantic neighbors helped modestly. Pooling a trial's logits improved 02 on every split. A Phase III uplift helped forward loss but hurt official validation. Carry pooling forward. |
| Add program history, 07 | Compare recent results for the same drugs, drug–disease pairs and targets against phase-specific expectations. | Grouped out-of-fold histories limited self-matching. The blend improved official loss and reached 0.57799 on Kaggle. The newest local window weakened. |
| Test stronger calibration and specialization, 08–11 | Give mixed-phase trials different model weights and test adjustments to confidence. | File 11 achieved the best four-split mean, 0.52860, yet scored 0.58133 on Kaggle. We returned to 07. |
| Increase history and neighbor weights, 12–16 | Test whether more emphasis on related outcomes would transfer to the newer cohort. | Reported Kaggle loss moved from 0.57799 to 0.57761 to 0.57750 for 07, 12 and 15. Several weights moved together. Local forward loss moved in the opposite direction. |
| Match uncommon eligibility lines, 17 | Similar protocols could identify related trials that the general encoders missed. | Local loss improved on three splits, but Kaggle loss rose to 0.57961. Retain 15. |
| Isolate single-phase HINT-lite, 18–20 | File 11 changed several things at once. Test its neural contribution separately from probability adjustments. | A 10% HINT-lite contribution improved all four original checks and reached 0.57727. The isolated mixed-phase and confidence adjustments both hurt the public score. |
| Compare more year weight and more HINT-lite, 23–24 | Check whether single-phase predictions benefited from a larger neural contribution or more emphasis on start year. | File 24 improved the chronological averages over 18. File 18 retained the better official and public scores. File 23 scored 0.57782. |

[Component scores](part%202/results/components.csv) · [Variant scores](part%202/results/variants.csv) · [File 18 and its file 15 base](part%202/README.md#selected-model)

## 4. Which changes held up?

These are retrospective comparisons using saved split predictions. Each row changes one aspect of file 15. No new Kaggle submissions were made for these comparisons.

| Version | Official | 2008–09 | 2010–11 | 2012–13 | Forward mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| File 15 | 0.55061 | 0.57498 | 0.55466 | 0.45437 | 0.52800 |
| Remove program-history fields | 0.55265 | 0.57616 | 0.55487 | 0.45299 | 0.52801 |
| Remove shared-trial pooling | 0.55161 | 0.57592 | 0.55551 | 0.45475 | 0.52872 |
| Add the Part 1 Phase I adjustment | 0.54931 | 0.57499 | 0.55697 | 0.45275 | 0.52824 |

- **Pooling** helped on all four checks. This is the most consistent isolated change.
- **Program history** helped on three checks, including official validation. Its average forward effect was negligible because the last window worsened. Other recency weights remained in the control.
- **Phase I adjustment** improved official loss but slightly increased forward loss. File 15 uses recency in training and features. It does not apply the HINT correction.

[Comparison code](part%202/src/compare.py) · [Comparison table](part%202/results/comparisons.csv)

## 5. Report guidance

**How selection evolved.** We used the four original checks during the first experiments. After the five December 16 uploads, the completed [13-split replay](part%202/VALIDATION.md) showed that file 24 won five chronological windows while 18 won both grouped CV repeats. We then [froze a rule](part%202/SCORE_V1.md) for subsequent experiments. It favors recent forecasts and penalizes the largest regression against 18. The rule was developed with the earlier scores in view. It cannot independently validate those choices.

**Which Midterm model?** File 13 is the public baseline and the model used for the error analysis. In the [two reported private results](part%202/SCORE_V1.md#midterm-evidence), file 11 edged out file 13 by 0.00010. Keep public and private scores in separate columns.

In Methods, describe the shared prediction task, the frozen checkpoint comparison and the two independent uses of recent outcomes. In Results, pair the first table with the [stopping-reason plot](part%201/results/q3_reason_errors.png) or [reliability diagram](part%201/results/q4_reliability.png). Use the controlled comparisons to explain why the final recipe kept pooling.

In Discussion, distinguish prediction quality from the reason for the gain. The ensemble learns from the supplied outcomes and combines clinical text with related trial histories. Those differences plausibly help it adapt to this cohort. We did not run an otherwise identical ensemble with all time weighting removed. The models also differ in training data and architecture. The local splits were reused and overlap, and leaderboard feedback informed follow-ups. The reported scores support the selected model on this competition, with limited evidence about future cohorts.
