# Part 1, Question 2: Pretrained HINT on the test set vs. our Midterm model

## What we ran

- Notebook: [q2_hint_inference.ipynb](q2_hint_inference.ipynb). This is the provided Colab notebook with the
  data-format conversion (`to_hint_inputs`) completed. It merges `outcome_test.csv` with `hint_smiles.csv` on
  `ID`. It splits rows by the Kaggle `phase` column (500 per phase) *before* renaming, so that `phase_detail`
  can become HINT's `phase` field without a name clash. It keeps `nctid` (renamed from `ID`), `phase`,
  `diseases` (renamed from `diseases_cleaned`), `icdcodes`, `drugs`, `smiless` and `criteria`.
- Each phase's rows go through the matching official checkpoint (Phase I/II/III) in eval mode. **No weights were
  retrained.** The cached BioBERT embeddings covered all 60,294 criteria sentences.
- Output: [hint_part1_submission.csv](hint_part1_submission.csv), 1,500 probabilities in test-ID order.
- We executed the notebook on CPU with the pinned package versions (torch 2.9.1, rdkit 2025.9.1). The only
  changes from the Colab notebook were the working directory and the `%pip` lines. The Phase III checkpoint
  comes from an older repository revision and raises a harmless `SourceChangeWarning`.

## Public Kaggle log loss on the shared test cohort

| Model | Kaggle log loss (lower is better) |
| --- | ---: |
| Pretrained HINT (Part 1 Kaggle) | 0.61076 |
| Midterm Part 2, public leader (file 13) | 0.58465 |
| Midterm Part 2, initial phase-specialized ensemble (file 03) | 0.59562 |

Both submissions cover the same 1,500 trial-phase IDs from 1,442 distinct trials. We can compare predictions by ID. The public partitions may differ between competitions. The [Midterm private scores](../part%202/SCORE_V1.md#midterm-evidence) belong to a separate comparison.

## Comparing the predictions (no labels needed)

| Phase | HINT mean [min, max] | Midterm mean [min, max] | Train+val success rate | Pearson / Spearman with Midterm | Same side of 0.5 |
| --- | --- | --- | ---: | --- | ---: |
| I | 0.494 [0.146, 0.695] | 0.585 [0.140, 0.960] | 0.567 | 0.43 / 0.44 | 64% |
| II | 0.545 [0.344, 0.885] | 0.547 [0.102, 0.960] | 0.476 | 0.63 / 0.61 | 74% |
| III | 0.714 [0.212, 0.986] | 0.732 [0.320, 0.976] | 0.654 | 0.70 / 0.66 | 86% |

Across all phases, Pearson r = 0.65 and Spearman ρ = 0.66.

## Observations

**The Midterm model had lower log loss.** The direct HINT result was 0.02611 higher. HINT uses pretrained molecular, disease and protocol encoders. The Midterm model learned from 9,050 supplied labels and gave recent trials greater weight. The comparison combines differences in architecture, training cohorts and model selection. The Midterm recipe also benefited from leaderboard feedback.

**Phase I offered a useful calibration check.** The models agreed less in Phase I than in Phase III. HINT's Phase I mean was 0.494, below the historical frequency of 0.567. In a [separate experiment](supplement/README.md), moving the mean toward a recent historical estimate reduced log loss by 0.00161 while keeping the ranking fixed. That gain accounts for only a small part of the gap to the Midterm. The hidden test labels prevent us from separating the remaining gap into ranking and calibration effects.

**Evaluation limits.** The supplied HINT structures and BioBERT cache cover the test cohort. The [historical proxy](supplement/results/test_proxy_fidelity.csv) approximated missing inputs and could overlap the original HINT training cohort. We use the official checkpoint run for the comparison above. The Final Part 2 model used its own historical features and encoders, independently of the checkpoint predictions.
