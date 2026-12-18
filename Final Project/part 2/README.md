# Part 2 | Predicting trial outcomes

[Locked scoring rule and Midterm private results](SCORE_V1.md) · [Reference scores](results/validation/score_v1/scores.csv)

[Selected CSV · file 26](submissions/p2_26_adaptive_history.csv) · [Model decisions](../MODEL_DEVELOPMENT.md) · [Submission ledger](submissions/LEDGER.md) · [Variants through 17](results/variants.csv)

Use the [validation guide](VALIDATION.md) to run the 13 restored checks and interpret the results. The evaluation section below preserves the original four checks used to develop the first submissions.

## Selected model

Start with [submission_26.py](src/submission_26.py). From `part 2`, run
`python src/submission_26.py` to regenerate and check the selected predictions.

| In `src/` | Purpose |
| --- | --- |
| [submission_26.py](src/submission_26.py) | Selected ensemble, from component probabilities to submission CSV |
| [compare_finalists.py](src/compare_finalists.py) | Controlled comparison of 26, 27 and 28 |
| [common.py](src/common.py) | Data loading, original splits, metrics, phase pooling and CSV export |
| [models/](src/models/) | Feature construction, component training and refits |
| [variants/](src/variants/) | Earlier blends, tuning and ablation experiments |
| [evaluation/](src/evaluation/) | Split definitions, validation, selection rule and score checks |


**[File 26](submissions/p2_26_adaptive_history.csv) scored 0.57719 public log loss.** The best earlier upload was [18](submissions/p2_18_hint_single.csv) at 0.57727. The private results are unknown.

1. Start with the pooled logits of file 15 below. For each trial, look for at least one treatment and indication pair in the fitting trials. Use supplied drug names and matches, excluding placebo and control, crossed with disease names and three-character ICD categories.
2. On 537 single-phase test rows with a match, blend in 10% HINT-lite as in 18. On the 707 remaining single-phase rows use 20% as in [24](submissions/p2_24_hint_twenty.csv). Keep all 256 mixed-phase rows at file 15 for this step.
3. Combine 95% of this result with 5% of a [trial-level CatBoost logit](src/models/trial_history.py) and apply the sigmoid. It uses one label per trial, protocol design and outcomes of similar fitting trials with earlier start years. Similarity combines treatment, indication and eligibility text. A start year cannot establish when an outcome became available.

[Replay code](src/compare_finalists.py) · [All public and restored scores](results/validation/scored.csv) · [Validation](VALIDATION.md)

### Base ensemble for file 15

File 15 scored 0.57750. [program_weights.py](src/variants/program_weights.py) combines these probabilities on the log-odds scale.

| Component | Weight | Role |
| --- | ---: | --- |
| [mid_file13](src/models/m00_midterm_control.py) | 38.75% | Refit of the Midterm text, neighbor and tree ensemble |
| [kt2_nn](src/models/m03_knowledge_v2.py) | 22.50% | CatBoost with historical rates from similar indications and protocols |
| [knowtext_cb](src/models/m01_classical.py) | 1.25% | CatBoost with historical rates and biomedical text |
| [program_tree](src/models/m06_program_history.py) | 22.50% | Protocol and drug-program history features without a direct year column |
| [program_year](src/models/m06_program_history.py) | 15.00% | Same model with start year included |

Clip probabilities to [0.00001, 0.99999], take the weighted sum of their logits, then [pool logits for the same trial](src/common.py) using relative weights of 3, 1 and 0.2 for phases I, II and III. This gives both rows of each of 58 paired test trials a common probability after the sigmoid. All three blends exclude the frozen Part 1 checkpoint outputs and supplementary Phase I shift.

The newer models use [exponential recency weighting](src/models/features.py) with a three-year time constant. [Historical features and neighbor rates](src/models/knowledge.py) use trial-grouped out-of-fold values for training. [Program history](src/models/m06_program_history.py) adds counts and smoothed deviations from phase-specific success rates for drugs, drug–disease, drug–ICD and target–ICD pairs. Both program models use recency weighting.

## Evaluation

[common.py](src/common.py) averages the three phase log losses equally. The forward mean averages the three time windows equally. The four-split mean adds official validation with equal weight. The splits overlap and were reused for model choices.

| Split | Fit | Predict |
| --- | --- | --- |
| official | 8,037 training rows | 1,013 validation rows |
| w2007 | 5,292 through 2007 | 1,441 in 2008–09 |
| w2009 | 6,733 through 2009 | 1,805 in 2010–11 |
| w2011 | 8,538 through 2011 | 485 in 2012–13 |
| test | 9,050 training and validation rows | 1,500 in 2014–21 |

The chronological splits exclude 27 labeled rows with unknown start year. Models use only fitting labels. Some unsupervised steps, including vocabulary, scaling and PCA, use supplied unlabeled features from all splits. Stopping reasons were excluded. The test refit uses all available labels after model selection. Report this separately from the official validation fit.

## Reproduce with saved predictions

From `part 2/src`, run `python -m compare_finalists` to reproduce 26–28 byte for byte and rescore them on all 13 splits. Run `python -m variants.compare_baselines` to check files 01 and 15 and reproduce the [component table](results/components.csv) and [controlled comparisons](results/comparisons.csv). From `Final Project`, `python verify.py` also replays the other submissions, all [variant scores](results/variants.csv) and Part 1 checks. These paths need no GPU, model download or test labels.

[Predictions](predictions/) contains compressed CSVs keyed by ID. [final.npz](predictions/final.npz) stores the earlier-trial logits, cohort membership probabilities, split order hashes and 140 additional phase logits. No fitted weights are needed for replay. Each column holds one saved component. The original `kt2_base` exactly duplicated `knowtext_cb` on every split, so the reader resolves both names to that column. The scores retain original precision. Reruns write disposable exports under `generated/`, leaving [scored CSVs](submissions/) intact.

| Source | Experiment |
| --- | --- |
| [blend.py](src/variants/blend.py) | Early weight fitting and leave-one-split-out diagnostics |
| [early_blends.py](src/variants/early_blends.py) | Control and 01–07, including phase-specific weights, pooling and protocol features |
| [phase_calibration.py](src/variants/phase_calibration.py) | 08–11, calibration and mixed-phase specialization |
| [program_weights.py](src/variants/program_weights.py) | 12–16, program weight, year and confidence changes |
| [criteria_match.py](src/variants/criteria_match.py) | 17, uncommon eligibility-line matching |

## Refit the models

For the original component fits we used Python 3.13 with NumPy 2.5.2, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.0, CatBoost 1.2.10, RDKit, PyTorch, Transformers and the [Midterm dependencies](../../Midterm/part2/requirements/). The [embedding script](src/models/embed.py) downloads NeuML/pubmedbert-base-embeddings, uses MPS if available and writes to the ignored cache. The [Midterm source](../../Midterm/part2/src/) must be present. From `part 2/src` run the following for file 15 and its controls.

```sh
python -m models.m00_midterm_control
python -m models.embed
python -m models.m01_classical
python -m models.m03_knowledge_v2
python -m models.m06_program_history
python -m models.m06_program_history --ablation
```

To refit the other components, run [HINT-lite](src/models/m02_hint_lite.py) once with defaults and again with `slow`, the [interaction kernel](src/models/m04_interaction_kernel.py), and the [protocol stack](src/models/m05_protocol_stack.py). Use `FINAL_USE_REFIT=1 python -m variants.compare_baselines` to compare fresh predictions. The default always reads the saved tables. Fresh fits and completion flags live in `generated/refit/`. Training skips finished splits. Numerical environments can affect refits.

To refit the later components run `python -m models.trial_history` after building the embedding cache. It checks the new estimates against the frozen components. File 27 uses a cross-fitted logistic classifier to vary HINT-lite from 10% to 30% on single-phase trials. File 28 uses `python -m models.companion_refit` to score the other declared phase on mixed designs. The latter needs the Midterm dependencies. Its intermediate files live in `generated/refit_companion/`.

[Text ablation](src/variants/text_ablation.py) refits matched controls for file 01. [Attribution](src/variants/gain_audit.py) replays the 01 to 07 changes on four historical splits. The optional [CatBoost scan](src/variants/tune_catboost.py) tested depth, tree count and L2 strength. The [recorded scan](results/catboost_scan.csv) contains the 17 completed settings rounded as originally logged. Training stopped before the last of 18 settings. Some logistic regularization values were selected using official and w2009. Treat these local comparisons as development evidence.
