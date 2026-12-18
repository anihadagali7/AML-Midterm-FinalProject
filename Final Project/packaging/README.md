# Clinical trial outcome prediction

The selected Part 2 model is **file 26**, the adaptive ensemble with earlier trial history.
Its public log loss was **0.57719**. The frozen Part 1 HINT submission scored **0.61076**.
Public scores come from Kaggle. The supplied test set has no labels.

## Read the notebooks

Each notebook includes its executed results and runs independently from the extracted `final/` folder.

| Notebook | Contents |
| --- | --- |
| [01 · Part 1](01_part1.ipynb) | Frozen HINT predictions, stopping reasons and alternative metrics |
| [02 · Final model](02_final_model.ipynb) | Step-by-step reconstruction of file 26 and validation of all 1,500 predictions |
| [03 · Experiments](03_experiments.ipynb) | All 14 submitted models, 13 validation splits, tuning, Table 4 and the hindsight comparison |

The notebooks import the implementations under `src/`. The original [HINT Colab notebook](src/part%201/q2_hint_inference.ipynb) is included for fresh checkpoint inference. The default path works offline after package installation.

## Reproduce the results

From `final/`, use a Python 3.12 environment. Run the following to verify the submitted CSVs and tables and regenerate all three figures under `src/report/fig/`.

```sh
python -m pip install -r src/requirements-replay.txt
python run.py
```

To run the notebooks interactively, open them in Jupyter with the same Python environment. Each notebook prepares its inputs automatically. For a quick check of file 26 alone, run

```sh
python run.py --prepare-only
python "src/part 2/src/submission_26.py"
```

The command reads the saved component probabilities and compares the new CSV with the scored file. Its output is `src/part 2/generated/benchmark/candidates/p2_26_adaptive_history.csv`.

## Source guide

All paths below are relative to `src/`. The data, saved predictions and result tables are in `inputs.tar.xz` and unpack on first use.

| Report material | Where to look after unpacking |
| --- | --- |
| Part 1, Q1 | The report explains the HINT architecture. |
| Q2 | `part 1/q2_hint_inference.ipynb` runs the frozen checkpoints. The top-level runner compares test predictions by ID. The separate recency adjustment is in `part 1/supplement/src/`. |
| Q3 and Q4 | `part 1/q3_stopping_reason_errors.py` and `part 1/q4_alternative_metrics.py` use saved Midterm validation predictions. Stopping reasons are used only in the error analysis. |
| Part 2 | Under `part 2/src/`, `models/` fits the components, `variants/` tests alternative blends and `evaluation/` scores them on shared splits. `part 2/midterm/` includes the Midterm functions needed for the baseline. |
| Final selection | `part 2/src/compare_finalists.py` replays files 26–28. See `part 2/submissions/LEDGER.md` for public scores and `part 2/results/validation/scored.csv` for local scores. |
| Table 4 | `report/evidence.py` prints rows `18`, `adaptive`, `earlier_only` and `26` in table order. The separate `15` row is a pooling control. The script also computes the hindsight comparison using held-out labels after prediction. |
| Figures | `report/figures.py` uses the stopping reason counts, model attribution and the 17 completed CatBoost settings. |

## Optional training

For fresh HINT inference, open the Q2 notebook in Colab and put `data/outcome_test.csv`
and `data/part1_only/hint_smiles.csv` in `/content`. The notebook installs its own
dependencies and downloads the course checkpoints and sentence cache.

For Part 2, prepare the inputs as above. The following commands start in `final/src`.
The embedding step downloads `NeuML/pubmedbert-base-embeddings`. The refits take
considerably longer than the replay. Hardware and library differences can affect predictions.

```sh
python -m pip install -r requirements-refit.txt
cd "part 2/src"
python -m models.embed
python -m models.m00_midterm_control
python -m models.m01_classical
python -m models.m02_hint_lite
python -m models.m02_hint_lite slow
python -m models.m03_knowledge_v2
python -m models.m04_interaction_kernel
python -m models.m05_protocol_stack
python -m models.m06_program_history
python -m models.m06_program_history --ablation
FINAL_USE_REFIT=1 python -m variants.compare_baselines
python -m models.refit_midterm
python -m models.refit_folds program
python -m models.refit_folds text
python -m models.refit_folds hint
python -m evaluation.validation refit
python -m evaluation.fixed_weights refit
python -m models.trial_history
python -m models.companion_refit
```

`src/variants/text_ablation.py` and `src/variants/tune_catboost.py` run the matched text controls and
the full tuning grid. `src/models/trial_history.py` compares the new earlier-trial and cohort
predictions with the saved versions. The companion refit is specific to file 28.
Training writes to `generated/` and `cache/`. The default report replay always uses
the saved components. The optional Git history audit (`--archive`) requires the original repository.

### Exploratory models

The extra experiments in `part 2/src/variants/exploratory/` are independent of the
report replay. After the embedding step, run them from `part 2/src`, for example
`python -m variants.exploratory.graph_neural`. The molecular model also requires
`rdkit`. Run each multi-step group from left to right.

- Neural stacking uses `neural_stacking_bases` then `neural_stacking`.
- Program activity uses `program_activity` then `last_two`.
- Cohort shift uses `shift`, `shift_gate` and `shift_stability`.
- `graph_neural`, `failure_risk` and `molecular` run independently.
