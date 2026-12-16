# Supplementary HINT experiments

The [required Q2 run](../q2_hint_vs_midterm.md) used frozen HINT directly and scored **0.61076**. The following experiments modified the probabilities after inference. The team reported the Kaggle scores. Course approval for post-processing was unverified, so the report uses these as supplementary experiments.

| Exact file | Change | Log loss ↓ |
| --- | --- | ---: |
| [02_phase1_half_recent.csv](scored/02_phase1_half_recent.csv) | Move the mean of all 500 Phase I predictions halfway toward a recent historical rate | **0.60915** |
| [05_sharpen_phases2_3.csv](scored/05_sharpen_phases2_3.csv) | Multiply Phase II and III logits by 1.25 while preserving each phase mean | 0.61502 |
| [hint_01_phase1.csv](scored/hint_01_phase1.csv) | Add 0.40 to the log odds of the 340 standalone Phase I trials | 0.61254 |
| [hint_02_phase1_and_mixed.csv](scored/hint_02_phase1_and_mixed.csv) | Keep the standalone shift, average paired trials and lower mixed Phase II/III log odds by 0.50 | 0.61368 |

The two files numbered 02 belong to different experiments. The last two rows came from the independent fixed-shift study at commit `e0dd1967`. Part 2 file 12 was also accidentally uploaded to Part 1. Its 0.57761 belongs to the [Part 2 ensemble](../../part%202/submissions/LEDGER.md) and is excluded here.

## What transferred

The Midterm suggested giving more weight to recent trials. Using the supplied training and validation labels with known years through 2013, the Phase I forecast was 0.61734. The calibration script added 0.26476 to the Phase I log odds, moving the mean from 0.49402 to 0.55568. It kept Phase II and III unchanged. This improved reported log loss by 0.00161. Changing which rows received a shift and how far they moved produced different results.

- [Historical forecasts](results/historical_prior_scores.csv) compare equal and recent weighting on three time windows.
- [Historical HINT proxy](results/proxy_window_results.csv) approximates missing molecular inputs and sentence embeddings. The Phase I adjustment helped in all three windows. Phase II/III sharpening results transferred poorly to Kaggle. [Agreement with direct inference](results/test_proxy_fidelity.csv) was high, but the proxy may overlap HINT's original training cohort.
- [Input repairs](results/variant_summary.csv) changed 56 predictions in the combined case. Dropout averaging worsened mean proxy loss by about 0.002. Neither approach entered the report baseline.

## Replay

From this folder, run `python src/hint_prior_shift.py` and `python src/fixed_shifts.py` to reproduce the four scored files in `../generated/`. The [project check](../../verify.py) compares their bytes.

For the optional [input audit](src/hint_input_variants.py) and [dropout experiment](src/hint_dropout.py), pass `--hint-source` and `--checkpoints` using the [notebook](../q2_hint_inference.ipynb) revisions and staff cache under `data/sentence2embedding.pkl` in the HINT checkout. The [proxy script](src/hint_validation_proxy.py) uses the stages `encode`, `score`, then `summarize`, all with the same `--scratch` directory. Encoding needs the HINT source and a local `dmis-lab/biobert-base-cased-v1.1` directory via `--biobert` (Transformers 4.57.6). Scoring needs the HINT source and checkpoints.
