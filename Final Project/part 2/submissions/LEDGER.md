# Part 2 submission ledger

**Selected for the report — [26, adaptive history](p2_26_adaptive_history.csv), public log loss 0.57719.** The runner-up among our uploads was [18](p2_18_hint_single.csv) at 0.57727. The team reported the public scores. The private results and public row membership are unknown. Lower is better.

| File | Change | Public loss |
| --- | --- | ---: |
| [01](p2_01_mid70_knowtext30.csv) | Midterm refit plus biomedical text and historical rates | 0.58153 |
| [07](p2_07_program_history.csv) | Semantic neighbors, trial pooling and program models | 0.57799 |
| [11](p2_11_combined.csv) | Mixed-phase weights, HINT-lite and calibration | 0.58133 |
| [12](p2_12_more_history.csv) | 31.25% program models and 18.75% neighbors | 0.57761 |
| [15](p2_15_history_step.csv) | 37.5% program models and 22.5% neighbors | 0.57750 |
| [17](p2_17_criteria_match.csv) | Uncommon eligibility-line matches | 0.57961 |
| [18](p2_18_hint_single.csv) | File 15 with 10% HINT-lite on single-phase trials | 0.57727 |
| [19](p2_19_mixed_23.csv) | Lower mixed II/III log odds by 0.25 | 0.57819 |
| [20](p2_20_confidence_single.csv) | Multiply single-phase logits by 1.05 | 0.57858 |
| [24](p2_24_hint_twenty.csv) | File 15 with 20% HINT-lite on single-phase trials | 0.57746 |
| [23](p2_23_hint_year.csv) | File 18 with more weight on the year-aware model | 0.57782 |
| [26](p2_26_adaptive_history.csv) | Adapt neural weight to program coverage and blend 5% earlier-trial model | **0.57719** |
| [27](p2_27_distribution_shift.csv) | Adapt neural weight to cohort membership | 0.57781 |
| [28](p2_28_phase_companion.csv) | Complete 140 missing phase views in file 26 | 0.57745 |

## Decision record

- The Midterm 13 reference scored 0.58465 in its original competition. The Final 01 weight of 69.45% on its refit was fitted across the original four checks. Files 11, 12, 15 and 17 were matched to the reported sequence.
- December 16 uploads were 18, 19, 20, 24 and 23 in that order. Files 21, 22 and 25 were local trials. We froze the [selection rule](../SCORE_V1.md) against 18 after these uploads.
- December 17 uploads were 26, 27 and 28. Only 26 beat 18 publicly. File 27 scored 0.00062 worse than 26 even though the rule preferred it. File 28 tied 26 on complete historical pairs and won in simulated missing-phase checks, then scored 0.00026 worse publicly. We retained 26.

[All 14 submissions on identical splits](../results/validation/scored.csv) · [Original four checks through 17](../results/variants.csv) · [Hashes](../../SHA256SUMS) · [Final recipe](../README.md#selected-model)
