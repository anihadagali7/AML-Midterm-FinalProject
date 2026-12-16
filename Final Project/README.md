# Final Project | Clinical trial outcome prediction

**Start with [Model development and report evidence](MODEL_DEVELOPMENT.md).** It connects the Midterm findings to both final tasks, explains the choices behind each model and links to the supporting tables.

| What to report | Reported Kaggle log loss ↓ | Evidence |
| --- | ---: | --- |
| Part 1 · pretrained HINT, unchanged | 0.61076 | [Notebook](part%201/q2_hint_inference.ipynb) · [Predictions](part%201/hint_part1_submission.csv) |
| Midterm · file 13 | 0.58465 | [Original submission](../Midterm/part2/submissions/13_file10_legacy30.csv) |
| Part 2 · file 15 | **0.57750** | [Recipe](part%202/README.md) · [Predictions](part%202/submissions/p2_15_history_step.csv) |

The separate [Phase I calibration experiment](part%201/supplement/README.md) scored 0.60915. Keep that result separate from the required pretrained comparison. Both final tasks use the same 1,500 test rows. Each phase contributes one third of the log loss.

## Find the material

- [Assignment](assignment/AML_2026___Final_Project.pdf) · [HINT paper](assignment/HINT%20Paper.pdf) · [Staff notebook](assignment/HINT_Final_Project.ipynb)
- [Part 1 questions, answers and figures](part%201/README.md) covers HINT and the Midterm error analysis.
- [Part 2 methods and reproduction](part%202/README.md) links the training code, split definitions, [controlled comparisons](part%202/results/comparisons.csv) and [scored submissions](part%202/submissions/LEDGER.md).
- [Shared data](data/) holds the byte-identical outcome and sample files from both competitions once. [Part 1 only](data/part1_only/) holds the supplied HINT structures and stopping reasons. Part 2 excludes these additional files.

## Verify without retraining

From this directory, run `python verify.py` using Python with NumPy, pandas, SciPy, scikit-learn and Matplotlib. The [verification script](verify.py) checks [file hashes](SHA256SUMS), IDs, probability ranges, calibration exports, Q3/Q4 tables, Part 2 comparisons and submission replay. It writes into ignored `generated/` folders. It uses saved checkpoint outputs and component predictions. Kaggle scores are team reports and cannot be recomputed from the unlabeled test inputs.

## Scope of the cleanup

The previous layout is in Git at `c6e30a6f`. Scored predictions, experiment source, supplied inputs and report evidence remain. Unscored exports, completion flags and raw logs have been replaced by replay commands and compact tables. Five split files preserve the original component scores. The independent fixed-shift trials came from `e0dd1967`. Use full filenames when comparing those trials with other runs numbered 01 or 02.
