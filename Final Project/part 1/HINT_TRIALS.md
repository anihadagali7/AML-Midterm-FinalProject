# Part 1 HINT experiments

The original Part 1 CSV scored **0.61076**. A local replay with the notebook's
Torch 2.9.1 and RDKit 2025.9.1 matched all 1,500 probabilities to within
`1.2e-16`. Every trial below starts from the corresponding frozen phase
checkpoint. The results here use only the course data and public model weights.

## Kaggle results

The team reported **third place with 0.60915** for the Phase I adjustment on
December 15, 2026. Raising the mean Phase I prediction from 0.494 to 0.556
reduced log loss by **0.00161**. The sharpening follow-up increased loss by
0.00426, so the Phase I adjustment is the selected submission.

| Submission | Kaggle log loss | Change from raw HINT |
| --- | ---: | ---: |
| [Unadjusted pretrained HINT](hint_part1_submission.csv) | 0.61076 | 0 |
| [02 Phase I adjustment](hint_prior_trials/02_phase1_half_recent.csv) | **0.60915** | **−0.00161** |
| [05 Phase II and III sharpening](hint_prior_trials/05_sharpen_phases2_3.csv) | 0.61502 | +0.00426 |

Submission 06 combines the changes to disjoint phases. The two recorded
changes imply a score of approximately 0.61341 on the same leaderboard rows.
06 has no recorded Kaggle score.

## Candidate recipes

| File | What it tests | Evidence |
| --- | --- | --- |
| [02_phase1_half_recent.csv](hint_prior_trials/02_phase1_half_recent.csv) | Raise only the Phase I mean, from 0.494 to 0.556. | Improves full-test log loss exactly when at least 263 of 500 Phase I trials succeed. At 57% success, the aggregate loss would drop by 0.0040. |
| [05_sharpen_phases2_3.csv](hint_prior_trials/05_sharpen_phases2_3.csv) | Multiply Phase II and III logits by 1.25, then preserve each phase mean. | Improves the proxy in two of three Phase II windows and all three Phase III windows. This tests confidence independently of the Phase I change. |
| [06_phase1_uplift_sharpen.csv](hint_prior_trials/06_phase1_uplift_sharpen.csv) | Combine the Phase I adjustment with Phase II and III sharpening. | The recorded scores favor keeping the Phase I adjustment alone. |
| [03_phase1_and_3_half_recent.csv](hint_prior_trials/03_phase1_and_3_half_recent.csv) | Add a small Phase III intercept to the moderate Phase I adjustment. | The additional change helps if at least 361 of 500 Phase III trials succeed. Phase III had a larger historical rise, with considerable variation across windows. |
| [04_phase1_full_recent.csv](hint_prior_trials/04_phase1_full_recent.csv) | Raise the Phase I mean to the full recency estimate of 0.617. | More upside at high prevalence. It needs at least 279 of 500 Phase I successes to help. |
| [01_phase1_to_pooled.csv](hint_prior_trials/01_phase1_to_pooled.csv) | Aim for the full historical Phase I prior, 0.567. | It needs at least 266 of 500 Phase I successes to help. It is close to the first candidate, so the two buy similar information. |
| [06_all_input_repairs.csv](hint_input_trials/06_all_input_repairs.csv) | Keep original scoring and fix ICD list parsing plus unambiguous protocol headings. | Changes 56 predictions. Across all possible test labels, the log-loss change is between −0.00220 and +0.00187. |

The calibration CSVs postprocess frozen HINT predictions. The staff notebook's
direct HINT evaluation remains the Q2 comparison baseline. The private
competition's rules on probability calibration are unverified.

## Why Phase I has the strongest case

The three chronological holdouts contain 215, 287 and 94 Phase I trials, with
observed success rates of **56.3%, 64.1% and 66.0%**. A three-year exponentially
weighted prior predicted these and the other phases from earlier cohorts.
Averaged over the three folds and phases, its constant-prediction log loss
was **0.63795**, versus **0.65567** for the expanding pooled prior. These are
scores for prevalence forecasting. The test success rate is unknown.

A constant shift \(s\) to the logits changes mean phase log loss by
\(A-sr\), where \(A\) is the mean change in the log normalizer over the test
predictions and \(r\) is the actual phase success rate. This gives the exact
full-test break-even rates above. A leaderboard subset can have different
break-even rates. The change preserves
the ordering of trials within each phase. [Historical scores](hint_prior_trials/historical_prior_scores.csv) and [sensitivity calculations](hint_prior_trials/sensitivity.csv).

## Historical HINT proxy

The staff BioBERT cache fully covers the test set. Its 27,228 unique validation
sentences have only 1,206 exact matches in that cache. I reconstructed missing
embeddings with BioBERT v1.1, verifying the pooling and segment configuration
against the staff cache. Historical SMILES use the supplied course field plus
unambiguous drug-to-structure matches from the staff SMILES, with a zero
molecular feature when neither is available. On the unlabeled test features,
this proxy reproduces the actual HINT predictions at Pearson r above 0.998
and absolute probability differences of 0.0038–0.0047 on average by phase.

| Earlier data through | Held-out window | Phase I half-prior change | Phase II sharper, same mean | Phase III sharper, same mean |
| --- | --- | ---: | ---: | ---: |
| 2007 | 2008–09 | −0.00346 | +0.00060 | −0.01295 |
| 2009 | 2010–11 | −0.00582 | −0.00973 | −0.01238 |
| 2011 | 2012–13 | −0.00856 | −0.01608 | −0.00025 |

These are changes in phase-level log loss. A negative change is an improvement.
The proxy uses 1,685 labeled trials, and some may overlap HINT's original
training cohort. The windows hold out the trials from the prior calculation.
The Phase I improvement carried over to Kaggle. The sharpening improvement
from the proxy reversed on Kaggle. Withholding molecular structures from the
proxy preserved both directions within the proxy.
[Proxy fidelity](hint_proxy_results/test_proxy_fidelity.csv) and [all window results](hint_proxy_results/proxy_window_results.csv).

Native graph dropout averaging was worse by **0.00203** on average across phases
and windows. Its average shifts pulled Phase III down slightly on test.
[Dropout trial](hint_dropout_trials/01_native_dropout.csv).

## Input audit

- The legacy ICD splitter mishandles mixed quoting around empty groups. Literal
  parsing restores recognized ICD codes for 36 Phase III rows, including three
  previously falling through to the encoder's default.
- Standalone section headings change the eligibility features for 21 trials.
  The resulting probabilities move by more than \(10^{-5}\) for 20 trials.
- The SMILES parser returns differently escaped strings on 130 rows. The legacy
  strings already parse in RDKit, so the conservative repair recovers no
  additional molecules. ICD ancestor backoff also adds zero predictions
  beyond the literal parser in this cohort.

The individual repairs, duplicate comparisons, and log-loss bounds are in
[the input trial directory](hint_input_trials/variant_summary.csv).

## Reproduce

Run [hint_prior_shift.py](hint_prior_shift.py) with NumPy, pandas and SciPy to
regenerate the calibration experiments from the tracked data. For
[hint_input_variants.py](hint_input_variants.py), pass the local HINT checkout
and checkpoint directory with `--hint-source` and `--checkpoints`. Use the source
revision, checkpoint revisions, package versions and staff embedding file
specified in [the Q2 notebook](q2_hint_inference.ipynb). HINT expects that file
at `data/sentence2embedding.pkl` within its checkout.

Run [hint_dropout.py](hint_dropout.py) with the same HINT assets to replay the
dropout trial. To reproduce the historical proxy, download
[`dmis-lab/biobert-base-cased-v1.1`](https://huggingface.co/dmis-lab/biobert-base-cased-v1.1)
and run [hint_validation_proxy.py](hint_validation_proxy.py) through the three
stages below. Encoding uses Transformers 4.57.6. Scoring uses the notebook's
Torch and RDKit versions.

```sh
python hint_validation_proxy.py encode --hint-source "$HINT" --biobert "$BIOBERT" --scratch "$SCRATCH"
python hint_validation_proxy.py score --hint-source "$HINT" --checkpoints "$CHECKPOINTS" --scratch "$SCRATCH"
python hint_validation_proxy.py summarize --scratch "$SCRATCH"
```
