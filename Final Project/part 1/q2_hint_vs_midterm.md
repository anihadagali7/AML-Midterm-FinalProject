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

## Kaggle log loss (same 1,500 test trials)

| Model | Kaggle log loss (lower is better) |
| --- | ---: |
| Pretrained HINT (Part 1 Kaggle) | 0.61076 |
| Midterm Part 2, final submission (file 13) | 0.58465 |
| Midterm Part 2, initial phase-specialized ensemble (file 03) | 0.59562 |

Both competitions score the same 1,500 test IDs. Every ID in the HINT file matches an ID in our Midterm
submission, so the two scores are directly comparable.

## Comparing the predictions (no labels needed)

| Phase | HINT mean [min, max] | Midterm mean [min, max] | Train+val success rate | Pearson / Spearman with Midterm | Same side of 0.5 |
| --- | --- | --- | ---: | --- | ---: |
| I | 0.494 [0.146, 0.695] | 0.585 [0.140, 0.960] | 0.567 | 0.43 / 0.44 | 64% |
| II | 0.545 [0.344, 0.885] | 0.547 [0.102, 0.960] | 0.476 | 0.63 / 0.61 | 74% |
| III | 0.714 [0.212, 0.986] | 0.732 [0.320, 0.976] | 0.654 | 0.70 / 0.66 | 86% |

Across all phases, Pearson r = 0.65 and Spearman ρ = 0.66.

## Observations

1. **HINT scores 0.02611 worse than our final Midterm model (0.61076 vs. 0.58465). It is also worse than our
   weakest submitted Midterm ensemble (0.59562).** Its richer representation does not translate into a better
   probabilistic forecast for this cohort. Calibration explains the gap better than ranking does: log loss
   penalizes probabilities that are confidently wrong and probabilities that are biased. HINT's Phase I output is compressed into
   [0.15, 0.70] with a mean of 0.49. Phase I trials historically succeed 57% of the time, and later trials
   succeed more often. So HINT systematically under-predicts success in Phase I, the phase where it agrees least
   with our model. Our Midterm model was selected directly on log loss and uses recency weighting, so its average
   probabilities follow the rising success rate in the later test cohort (2014–2021). HINT was trained with
   binary cross-entropy, but it was selected and reported on F1, ROC-AUC and PR-AUC on its own TOP test split.
2. **The models agree more as the phase advances.** Agreement grows from Phase I to Phase III in both
   correlation and the 0.5-threshold decision. This matches the HINT paper, where Phase III is the easiest phase
   (ROC-AUC 0.723 vs. 0.576 for Phase I). Phase I has the least data (1,044 HINT training trials), and its
   outcome depends mostly on safety, which the eligibility text and disease codes capture poorly.
3. **Richer inputs are not enough on their own.** HINT adds molecular graphs, ADMET pretraining and a GNN that
   models interactions. Our model uses only sparse text and metadata. HINT's worse log loss implies for this
   metric and cohort that:
   - calibration matters more than how expressive the model is;
   - adapting to the shift over time matters more;
   - fitting to the provided training distribution matters more.

   Our model is trained on the 9,050 labeled rows from the same source as the test set; HINT is applied
   zero-shot. A correlation of about 0.65 also means the two models' errors are only partly shared. This
   motivates trying HINT as an ensemble member in Part 2.
4. **Caveats.**
   - HINT was trained on the TOP benchmark, which uses the same time split (train before 2014, test after). Our
     test trials start from 2014 onward, so leakage from HINT's training set is unlikely, though we have not
     verified it directly.
   - We cannot compute HINT's validation log loss locally, because SMILES and BioBERT embeddings were provided
     only for the test trials.
   - The Midterm score belongs to a submission whose recipe was chosen partly using Kaggle feedback, so it is
     slightly optimistic. HINT's score is a single zero-shot run.
