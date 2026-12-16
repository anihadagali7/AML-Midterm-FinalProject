# Final Project: clinical trial outcome prediction

CS5785 / ECE 5414 / ORIE 5750 Final Project, due **Tuesday Dec 15, 2026, 11:59 PM ET**. The brief is
[AML_2026___Final_Project.pdf](AML_2026___Final_Project.pdf) and the HINT paper is [HINT Paper.pdf](HINT%20Paper.pdf).

**Task:** predict P(success) for each clinical trial and phase, scored by mean per-phase log loss
(lower is better).

| Result | Kaggle log loss |
| --- | ---: |
| Pretrained HINT (Part 1 Kaggle) | 0.61076 |
| **Part 1 submission 02** (Phase I calibration of pretrained HINT) | **0.60915 (3rd place)** |
| Our Midterm Part 2 model (file 13) | 0.58465 |
| Part 2 submission 01 (Midterm + new knowledge/text CatBoost) | 0.58153 |
| Part 2 submission 07 (program history + shared-trial pooling) | 0.57799 (3rd place at submission) |
| **Part 2 submission 15** (more weight on program history and semantic neighbors) | **0.57750** |

## Status

| Item | State |
| --- | --- |
| Part 1 Q1–Q4 | Done. Write-ups, code, tables and figures are in [part 1/](part%201/) |
| Part 1 Kaggle (HINT) | Best reported score 0.60915 (3rd place) for submission 02. See the [Part 1 results](part%201/HINT_TRIALS.md#kaggle-results). |
| Part 2 experiments | Midterm control, knowledge and text models, HINT-lite, protocol stack, program-history ablation, blending, and calibration |
| Part 2 Kaggle | Best reported score **0.57750** for [submission 15](part%202/submissions/FOLLOWUP_RESULTS.md). See the [submission ledger](part%202/submissions/LEDGER.md). |
| Not done yet | 10-seed CatBoost experiment, Part 2 write-up and figures, 6-page report, and `final/` code folder for Gradescope |

## Folder layout

```
Final Project/
├── README.md                     this file
├── AML_2026___Final_Project.pdf  assignment brief
├── HINT Paper.pdf                Fu et al., Patterns 2022
├── HINT_Final_Project.ipynb      provided HINT Colab notebook (original, untouched)
├── cs-5785-final-2026-part-1/    Part 1 Kaggle data (outcomes, hint_smiles, stopping reasons)
├── cs-5785-final-2026-part-2/    Part 2 Kaggle data (outcomes only)
├── part 1/                       Part 1 answers (Q1–Q4)
└── part 2/                       Part 2 experiments
```

**About the data:** the outcome CSVs are identical across both Kaggle folders. Compared with the Midterm copies,
they differ only in a cleaned `icdcodes` column (about 3% of rows). IDs, labels and every other column match.

---

## Part 1: investigating HINT

| Q | Files | Summary |
| --- | --- | --- |
| 1 | [q1_hint_architecture.md](part%201/q1_hint_architecture.md) | HINT's inputs: SMILES through an MPNN, ICD codes through GRAM, eligibility criteria through clinical BERT, plus pretrained ADMET and disease-risk modules. Its architecture: interaction nodes and a dynamic attentive GNN over 13 nodes, one model per phase. Includes an 11-row comparison with our classical-ML Midterm stack. |
| 2 | [q2_hint_inference.ipynb](part%201/q2_hint_inference.ipynb), [q2_hint_vs_midterm.md](part%201/q2_hint_vs_midterm.md), [hint_part1_submission.csv](part%201/hint_part1_submission.csv) | Completed the notebook's data-format conversion and ran the pretrained checkpoints with no retraining. Kaggle 0.61076 vs. Midterm 0.58465. HINT under-predicts Phase I (mean 0.49 vs. a 0.57 base rate). Its correlation with our model rises from 0.43 in Phase I to 0.70 in Phase III. |
| 3 | [q3_stopping_reason_errors.md](part%201/q3_stopping_reason_errors.md), [.py](part%201/q3_stopping_reason_errors.py), [figure](part%201/q3_reason_errors.png) | False-success rate at 0.5 on the 198 annotated failed validation trials: Efficacy 0.50, Other 0.47, Safety 0.24, Funding 0.22, Recruitment 0.22. Phase III is wrong most often in every category. |
| 4 | [q4_alternative_metrics.md](part%201/q4_alternative_metrics.md), [.py](part%201/q4_alternative_metrics.py), [figure](part%201/q4_reliability.png) | ROC-AUC/PR-AUC with bootstrap CIs, ECE, calibration slope, Brier decomposition and skill score, and failure recall at 0.5. The model ranks well (AUC 0.76–0.80), but the remaining loss is mostly uncertainty rather than miscalibration. Phase I is miscalibrated (ECE 0.10). Phase III catches only 43% of failures at 0.5. |

**Where the Midterm validation predictions came from:** Q3 and Q4 use the Midterm model fit on the 8,037 training
rows only. Those predictions were restored from git history (the cleanup commit had deleted them) and saved as
[midterm_file13_val_predictions.csv](part%201/midterm_file13_val_predictions.csv) and
[midterm_baseline_val_predictions.csv](part%201/midterm_baseline_val_predictions.csv). They reproduce the recorded
Midterm validation metrics exactly. They predate the `icdcodes` cleanup.

---

## Part 2: improving the model

### Design

Part 1 set the direction:
- Q4 showed the Midterm model lacks *signal*, not calibration.
- Q3 showed that failures invisible in the protocol, such as efficacy failures, are the main error source.
- Q2 showed HINT's richer inputs did not help zero-shot.

So Part 2 adds signal in HINT's spirit (pretrained biomedical encoders, historical risk knowledge, modeling how
trial components interact), learned only from the supplied training data, and blends it with the Midterm model.

Stopping reasons were **not** used in any form. That was a team decision, made to stay within a strict reading of
"available training data".

### Evaluation protocol ([common.py](part%202/common.py))

Every model is a function `fit_predict(train, ev, all_rows)` that runs on the same five splits:

| Split | Fit on | Score on | Purpose |
| --- | --- | --- | --- |
| `official` | outcome_train (8,037) | outcome_val (1,013) | the assignment's model-selection split |
| `w2007` | train+val with start_year ≤ 2007 (5,292) | 2008–2009 (1,441) | forward-in-time check |
| `w2009` | ≤ 2009 (6,733) | 2010–2011 (1,805) | forward-in-time check |
| `w2011` | ≤ 2011 (8,538) | 2012–2013 (485) | most recent cohort |
| `test` | train+val (9,050) | outcome_test (1,500) | Kaggle |

- **Why the time windows matter:** every test trial starts in 2014 or later, and success rates climb steeply in the
  last labeled years (0.71 in 2012, 0.82 in 2013). The forward windows are therefore the main guide.
- **What each model may see:** labels are used only from `train`. Unsupervised steps (TF-IDF vocabulary, embedding
  scaling, PCA) may use the unlabeled features of all supplied rows. This is the Midterm's published-recipe policy.
- **Missing years:** 27 labeled rows have no `start_year` and are excluded from the time windows only.
- **Storage:** predictions for each component go to `predictions/<component>/<split>.csv`, so blends can be
  recomputed without refitting.

### Components

| Script | Component(s) | What it is |
| --- | --- | --- |
| [m00_midterm_control.py](part%202/m00_midterm_control.py) | `mid_file13` (+ `mid_file10`, `mid_legacy01`, `mid_ani_stack`) | **Control.** The Midterm recipe, unchanged, imported from `Midterm/part2/src` and refit on every split. Its test refit matches the scored Midterm CSV with r = 0.9994 and a mean absolute difference of 0.005. |
| [embed.py](part%202/embed.py) | `cache/emb_pubmedbert.npz` | Pretrained biomedical sentence embeddings (`NeuML/pubmedbert-base-embeddings`, run on the Apple GPU). Criteria are split into bullets as in HINT (165k unique criteria), each bullet is embedded, then mean-pooled separately over inclusion and exclusion. Disease and drug lists are embedded too. No labels are involved. |
| [knowledge.py](part%202/knowledge.py) | features | **HINT-style risk knowledge from our own labels.** Smoothed, recency-weighted historical success rates (relative to the prior) for each ICD chapter, ICD category, disease, drug, matched drug, target, mechanism, pathway and phase design, summarized as mean, min, max and support per family. Training rows get trial-grouped out-of-fold values. Also builds phase-specific rates and semantic-neighbor success rates. |
| [features.py](part%202/features.py) | — | Assembles features: embedding lookup, label-free PCA (32 per block), phase one-hot, recency weights (τ = 3 years). |
| [m01_classical.py](part%202/m01_classical.py) | `emb_lr`, `know_lr`, `know_cb`, `knowtext_cb` | Logistic regression on embeddings; logistic regression and CatBoost on knowledge features; **CatBoost on knowledge + embedding PCs** (3 seeds). |
| [m02_hint_lite.py](part%202/m02_hint_lite.py) | `hint_lite`, `hint_lite_v2` | **PyTorch HINT-lite.** One encoder per component (inclusion, exclusion, disease, drug, knowledge, phase) gives 64-d nodes. Multi-head self-attention over the nodes models their interactions (the analogue of HINT's attentive GNN over a fully connected graph). Trained with recency-weighted BCE and early stopping, as a 5-seed ensemble. `python m02_hint_lite.py slow` gives v2 (learning rate 2e-4, up to 200 epochs). |
| [m03_knowledge_v2.py](part%202/m03_knowledge_v2.py) | `kt2_base`, `kt2_phase`, `kt2_nn`, `kt2_full` | Ablation ladder on the CatBoost: + phase-specific rates, + semantic-neighbor rates (indication = disease + drug; protocol = criteria), + both. |
| [blend.py](part%202/blend.py) | — | Logit-space blending with non-negative weights summing to 1, optionally with a per-phase (slope, intercept) recalibration. Honest **leave-one-split-out (LOSO)** scoring: weights fit on 3 evaluation splits, scored on the 4th. |
| [tune_catboost.py](part%202/tune_catboost.py) | `tuning/catboost_scan.csv` | Scan of depth × trees × L2 regularization (single seed) on all 4 evaluation splits. |

### Results

**Single components** (phase-mean log loss; lower is better):

| Component | official | w2007 | w2009 | w2011 | window mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Midterm control (file 13)** | **0.5543** | **0.5855** | **0.5580** | **0.4550** | **0.5328** |
| Midterm file 10 (stack + neighbors) | 0.5591 | 0.5886 | 0.5612 | 0.4547 | 0.5348 |
| Midterm legacy ensemble | 0.5558 | 0.5887 | 0.5613 | 0.4646 | 0.5382 |
| Embedding LR (`emb_lr`) | 0.5859 | 0.6023 | 0.5836 | 0.4734 | 0.5531 |
| Knowledge LR (`know_lr`) | 0.6087 | 0.6085 | 0.5894 | 0.4898 | 0.5626 |
| Knowledge CatBoost (`know_cb`) | 0.5958 | 0.6298 | 0.6064 | 0.5079 | 0.5814 |
| **Knowledge + text CatBoost (`knowtext_cb`)** | 0.5788 | 0.5870 | 0.5754 | 0.4586 | 0.5403 |
| + phase-specific rates (`kt2_phase`) | 0.5804 | 0.5877 | 0.5828 | 0.4637 | 0.5447 |
| + neighbor rates (`kt2_nn`) | 0.5837 | 0.5865 | 0.5733 | 0.4602 | 0.5400 |
| + both (`kt2_full`) | 0.5773 | 0.5888 | 0.5779 | 0.4623 | 0.5430 |
| HINT-lite (`hint_lite`) | 0.5932 | 0.5880 | 0.5714 | 0.4613 | 0.5402 |
| HINT-lite, slow schedule (`hint_lite_v2`) | 0.5914 | 0.5899 | 0.5710 | 0.4657 | 0.5422 |

**Blends** (LOSO, so each split is scored with weights tuned on the other three):

| Blend | official | w2007 | w2009 | w2011 | mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Midterm alone | 0.5543 | 0.5855 | 0.5580 | 0.4550 | 0.5382 |
| Midterm + `knowtext_cb` (weights 0.69 / 0.31) | 0.5561 | 0.5806 | 0.5568 | 0.4495 | 0.5358 |
| Midterm + `knowtext_cb` + `emb_lr` | 0.5560 | 0.5804 | 0.5571 | 0.4493 | 0.5357 |
| … with per-phase recalibration | 0.5608 | 0.5772 | 0.5573 | 0.4455 | 0.5352 |
| Midterm + `kt2_nn` | 0.5565 | 0.5793 | 0.5558 | 0.4493 | 0.5352 |
| Midterm + `knowtext_cb` + `hint_lite` | 0.5591 | 0.5805 | 0.5566 | 0.4493 | 0.5364 |
| Midterm + all new components | 0.5591 | 0.5792 | 0.5563 | 0.4500 | 0.5361 |

### Findings so far

1. **The new signal complements the Midterm model but doesn't replace it.** No new single model beats the
   control. Blending in 31% knowledge + text CatBoost improves every forward window, and LOSO improves from 0.5382
   to 0.5358. On Kaggle the improvement was 0.0031 (0.58465 → 0.58153), the same size as the local estimate, so our
   forward-in-time protocol transfers to the 2014+ test set.
2. **The blend gains on forward windows and loses slightly on the random official split** (0.5543 → 0.556). It
   helps where the time shift matters, which is what the test set needs.
3. **Pretrained text helps trees.** Adding PubMedBERT PCs to the knowledge CatBoost improves the window mean from
   0.5814 to 0.5403. Alone, the embedding logistic regression (0.5531) is weaker than TF-IDF stacks, so the
   pretrained encoder is useful mostly as a complement.
4. **Knowledge features carry real but redundant signal.** Alone, ICD-category, disease and drug rates each reach
   validation AUC of about 0.68–0.71, and the neighbor rates about 0.72, with out-of-fold and validation values in
   agreement (no leakage). Yet phase-specific rates consistently *hurt*, because splitting by phase makes the rates
   sparser and noisier. Neighbor rates add nothing beyond the base features. Both are negative ablation results.
5. **HINT-lite matches CatBoost on the windows (0.5402) but gets near-zero blend weight,** so attention over
   components learns the same information the trees already find. A slower schedule didn't help (0.5422), so the
   network is limited by data, not training time. That fits HINT's own weak zero-shot result.
6. **Per-phase recalibration helps forward windows and hurts official.** It learns an upward shift in predicted
   success, consistent with the rising time trend. It wasn't submitted, because the Midterm's trend-based file 15
   did worse on Kaggle.
7. **CatBoost hyperparameters barely matter; seed averaging does.** Across 17 scanned settings, depth 6–8 with
   about 800 trees is best (window mean about 0.544–0.547). Depth 4 underfits (about 0.55). Depth 8 with 1,500
   trees and light regularization overfits (0.559). Single-seed noise is about ±0.005: one setting on `w2011`
   ranges from 0.4572 to 0.4660 across seeds, and its 3-seed average reaches 0.4586. Results are in
   `logs/tune_catboost.log`; the CSV wasn't written because the scan was stopped before its last setting.

### Caveats for the report

- **Selection on the evaluation splits:** the regularization for `emb_lr` (C = 3e-4) and `know_lr` (C = 0.03) was
  chosen on `official` and `w2009`. The CatBoost scan and the blend weights used all four evaluation splits. LOSO
  removes the bias from the blend weights, but not from those earlier choices. Kaggle is the only fully untouched
  check.
- **Unlabeled test text:** in the Midterm control, test text shapes the vocabulary/IDF, as it did in the Midterm.
  Test labels are never used.
- **Submission 01's weights** (0.695 / 0.305) were fit on all four evaluation splits. The test fit uses all 9,050
  labeled rows.

### Kaggle ledger

See [part 2/submissions/LEDGER.md](part%202/submissions/LEDGER.md).

---

## Reproducing

Environment: Python 3.13 in `.venv-final/` at the repository root (gitignored). It has numpy 2.5.2, pandas 3.0.5,
scikit-learn 1.9.0, scipy 1.18.1, catboost 1.2.10, rdkit, torch (Apple GPU support) and transformers. Part 1
Q3/Q4 also run with the repository's `.venv`.

```sh
cd "Final Project/part 2"
PY=../../.venv-final/bin/python
$PY m00_midterm_control.py     # about 45 min on an M1 (5 splits × the Midterm recipe)
$PY embed.py                   # about 25 min on the Apple GPU; downloads about 440 MB of model weights once
$PY knowledge.py               # self-check: leakage and single-feature AUCs
$PY m01_classical.py           # about 5 min
$PY m02_hint_lite.py           # about 4 min   (add "slow" for v2, about 16 min)
$PY m03_knowledge_v2.py        # about 13 min
$PY tune_catboost.py           # about 40 min
```

- **Caching:** finished splits are skipped (marker files in `predictions/`). Pass `overwrite=True` to `run()` to
  refit.
- **What's in git:** `predictions/` (2.7 MB) is committed, so blends and tables can be recomputed without
  refitting. `cache/` (116 MB of embeddings) is gitignored; regenerate it with `embed.py`.
- **The Midterm control depends on the Midterm code:** it needs `Midterm/part2/src` and an (empty)
  `Midterm/part2/experiments/` folder.
- **Midterm code fix:** the "clean up" commit had rewritten the imports in about 50 files under
  `Midterm/part2/src` to `from Midterm.part2.src…`, which broke the Midterm code. They were restored, and every
  file is again byte-identical to its pre-cleanup version.

Part 1 Q2 was run locally with the notebook's pinned versions (torch 2.9.1, rdkit 2025.9.1, Python 3.13). The
notebook itself is unchanged apart from the completed `to_hint_inputs` function, so it also runs in Colab as
provided.
