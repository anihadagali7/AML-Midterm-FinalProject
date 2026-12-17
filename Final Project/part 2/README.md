# Part 2 | Predicting trial outcomes

[Locked scoring rule and Midterm private results](SCORE_V1.md) · [Reference scores](results/validation/score_v1/scores.csv)

[Best reported CSV](submissions/p2_18_hint_single.csv) · [Model decisions](../MODEL_DEVELOPMENT.md) · [Submission ledger](submissions/LEDGER.md) · [Variants through 17](results/variants.csv)

Use the [validation guide](VALIDATION.md) to run the 13 restored checks and interpret the results. The evaluation section below preserves the original four checks used to develop the first submissions.

## Selected model

**File 18 scored 0.57727**, which the team reported was second on the public leaderboard on December 16. It keeps [file 15](submissions/p2_15_history_step.csv) on the 256 mixed-phase rows. For the other 1,244 rows, average the logits of file 15 and the [team-trained HINT-lite model](src/m02_hint_lite.py) with weights 90% and 10%, then apply the sigmoid. [File 24](submissions/p2_24_hint_twenty.csv) uses 80% and 20% and scored 0.57746. The private results remain unknown.

Run `python src/validation_candidates.py` to reproduce both from the saved test components. [Validation and controlled follow-ups](VALIDATION.md) explains the selection evidence.

### Base ensemble for file 15

File 15 scored 0.57750. [program_followup.py](src/program_followup.py) combines these probabilities on the log-odds scale.

| Component | Weight | Role |
| --- | ---: | --- |
| [mid_file13](src/m00_midterm_control.py) | 38.75% | Refit of the Midterm text, neighbor and tree ensemble |
| [kt2_nn](src/m03_knowledge_v2.py) | 22.50% | CatBoost with historical rates from similar indications and protocols |
| [knowtext_cb](src/m01_classical.py) | 1.25% | CatBoost with historical rates and biomedical text |
| [program_tree](src/m06_program_history.py) | 22.50% | Protocol and drug-program history features without a direct year column |
| [program_year](src/m06_program_history.py) | 15.00% | Same model with start year included |

Clip probabilities to [0.00001, 0.99999], take the weighted sum of their logits, then [pool logits for the same trial](src/submission_sprint.py) using relative weights of 3, 1 and 0.2 for phases I, II and III. This gives both rows of each of 58 paired test trials a common probability after the sigmoid. All three blends exclude the frozen Part 1 checkpoint outputs and supplementary Phase I shift.

The newer models use [exponential recency weighting](src/features.py) with a three-year time constant. [Historical features and neighbor rates](src/knowledge.py) use trial-grouped out-of-fold values for training. [Program history](src/m06_program_history.py) adds counts and smoothed deviations from phase-specific success rates for drugs, drug–disease, drug–ICD and target–ICD pairs. Both program models use recency weighting.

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

From this folder, run `python src/compare.py` to check files 01 and 15 and reproduce the [component table](results/components.csv) and [controlled comparisons](results/comparisons.csv). From the parent directory, `python verify.py` also replays the other submissions, all [variant scores](results/variants.csv) and Part 1 checks. These paths need no GPU, model download or test labels.

[Predictions](predictions/) contains one table per split, keyed by ID. Each column holds one saved component. The original `kt2_base` exactly duplicated `knowtext_cb` on every split, so the reader resolves both names to that column. The scores retain original precision. Reruns write disposable exports under `generated/`, leaving [scored CSVs](submissions/) intact.

| Source | Experiment |
| --- | --- |
| [blend.py](src/blend.py) | Early weight fitting and leave-one-split-out diagnostics |
| [submission_sprint.py](src/submission_sprint.py) | Control and 01–07, including phase-specific weights, pooling and protocol features |
| [followup.py](src/followup.py) | 08–11, calibration and mixed-phase specialization |
| [program_followup.py](src/program_followup.py) | 12–16, program weight, year and confidence changes |
| [criteria_match.py](src/criteria_match.py) | 17, uncommon eligibility-line matching |

## Refit the models

Original training used Python 3.13 with NumPy 2.5.2, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.0, CatBoost 1.2.10, RDKit, PyTorch, Transformers and the [Midterm dependencies](../../Midterm/part2/requirements/). The [embedding script](src/embed.py) downloads NeuML/pubmedbert-base-embeddings, uses MPS if available and writes to the ignored cache. The [Midterm source](../../Midterm/part2/src/) must be present. From this folder run the following for file 15 and its controls.

```sh
python src/m00_midterm_control.py
python src/embed.py
python src/m01_classical.py
python src/m03_knowledge_v2.py
python src/m06_program_history.py
python src/m06_program_history.py --ablation
```

To refit the other components, run [HINT-lite](src/m02_hint_lite.py) once with defaults and again with `slow`, the [interaction kernel](src/m04_interaction_kernel.py), and the [protocol stack](src/m05_protocol_stack.py). Use `FINAL_USE_REFIT=1 python src/compare.py` to compare fresh predictions. The default always reads the saved tables. Fresh fits and completion flags live in `generated/refit/`. Training skips finished splits. Numerical environments can affect refits.

The optional [CatBoost scan](src/tune_catboost.py) tested depth, tree count and L2 strength. The [recorded scan](results/catboost_scan.csv) contains the 17 completed settings rounded as originally logged. Training stopped before the last of 18 settings. Some logistic regularization values were selected using official and w2009. Treat these local comparisons as development evidence.
