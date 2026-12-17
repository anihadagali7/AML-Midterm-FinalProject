# Part 2 validation

[Locked scoring rule and Midterm private results](SCORE_V1.md) · [Reference scores](results/validation/score_v1/scores.csv)

[Submission ledger](submissions/LEDGER.md) · [Original four checks](results/validation/saved/summary.csv) · [Midterm replay](results/validation/archive/summary.csv) · [Year and trial sensitivity](results/validation/stress.csv)

## Why these checks

We estimate the probability of success for 1,500 trial-phase rows from 1,442 distinct trials. Each phase has 500 test rows. We compute binary log loss separately in each phase and average the three losses. Lower is better. This rewards useful probabilities and penalizes confident mistakes, including changes that leave a 0.5 classification unchanged.

The training set contains 8,037 rows and supplied validation contains 1,013. Labeled trials with known start years run through 2013, while test trials start in 2014–2021. The supplied validation set spans several historical years. We ask three additional questions before trusting a change.

1. **Will it transfer to later cohorts?** Fit through each historical cutoff and predict the next two years. Repeat with a two-year gap to check sensitivity to older evidence.
2. **Will it transfer to unfamiliar trials?** Hold out entire trials in repeated grouped cross-validation. A mixed-phase trial can have two rows with the same outcome. Splitting those rows independently could expose the answer during training.
3. **Is the apparent gain stable?** Compare models on the same trials, resample whole trials together and inspect individual phases and years. A gain concentrated in a few trials can disappear on a different half of the test set.

## How to use the suite

For the full report replay, run `python verify.py` in the [Final Project folder](../README.md#verify-without-retraining). For Part 2 alone, run these commands from `Final Project/part 2/` with the [replay dependencies](../requirements-replay.txt).

```sh
python src/validation_check.py
python src/validation_results.py
python src/score_v1.py
python src/test_score_v1.py
```

The first command checks the saved inputs and replays the original and restored checks. The second joins the reported public scores after evaluation. The third recomputes the frozen rule for the six controls. The fourth checks that those controls still match their recorded scores and split differences. All writes go under ignored `generated/benchmark/`.

| Question | Which evidence to use |
| --- | --- |
| What did we know when choosing the first uploads? | [Original four checks](submissions/LEDGER.md) and [timeline](#what-was-available-at-submission-time). These compare against file 15 in the December follow-ups. |
| How did every uploaded model perform on the restored splits? | [Restored table](results/validation/scored.csv). The public column is team-reported. All four local columns are absolute phase-balanced log losses. |
| How do we rank a new experiment? | [Frozen rule](SCORE_V1.md) and [control scores](results/validation/score_v1/scores.csv). The baseline is always file 18. A score below zero indicates local improvement. |
| Where did a model get worse? | [Individual checks](results/validation/score_v1/checks.csv) and [phase differences](results/validation/score_v1/phases.csv). Positive values mean higher loss than 18. |

For example, 24 improves the weighted longer-gap loss by 0.001020, while grouped CV worsens by 0.000599. Its composite difference is −0.000313. The 95% bootstrap interval spans zero. This tradeoff supports retaining both files for comparison. The number −0.000313 is a local ranking statistic and cannot be subtracted from the public score to predict a new Kaggle result.

### Testing a new model

Write a small experiment script in `src/` that calls [score_v1.run](src/score_v1.py) with a callback taking `name, train, rows, frame, controls`. Use only the training labels within each split. Return a dictionary mapping new model names to logit arrays aligned with the unlabeled evaluation rows. Use grouped out-of-fold estimates for any supervised training features. Fit all 13 splits before comparing candidates. Save outputs to a separate directory under `generated/` with `score_v1.save`. Inspect the phase and split tables before choosing a candidate. Record the recipe and local prediction before looking at Kaggle.

## Split definitions and overlap

The Midterm and Final have the same row IDs, trial groups, phases, years and observed labels. Only the ICD field differs, in 255 training, 32 validation and 37 test rows. The original Final benchmark used official validation and three forward periods. We restored the [Midterm splits](predictions/validation/protocol.json.gz) by ID and regenerated the longer-gap splits using the [Midterm cutoffs](../../Midterm/part2/src/improvement_robustness.py).

| Check | Training rows | Evaluation rows | Interpretation |
| --- | --- | --- | --- |
| Official | 8,037 | 1,013 | Supplied selection split |
| Forward | Through 2007, 2009 or 2011 | 2008–09, 2010–11 or 2012–13 | Predict the next two years |
| Longer gap | Through 2005, 2007 or 2009 | Same three evaluation periods | Leave two intervening years out of fitting |
| Grouped CV | Two thirds of the labeled pool per fold | Remaining third, three folds twice | Test transfer to other trials from the historical mix |

All 13 fits exclude the evaluation trials, including their other phase rows. The [split loader](src/validation_splits.py) reads the compressed ID lists from Midterm commit `5f0c3304`. The [manifest](predictions/validation/manifest.json) checks the original uncompressed protocol hash and the saved inputs. Only split membership is inherited from that file. The Midterm assigned 27 unknown years to 2007 for splitting. The original Final forward checks dropped them. Keep the four-check replay and the restored results separate. The 429 official validation rows also scored in a forward period count toward both summaries. The longer-gap checks reuse the same 3,731 evaluation rows as the forward checks. Averaging all 13 scores together would overstate the amount of independent evidence.

The metric averages log loss equally over phases. The descriptive summaries weight periods equally. The separate [selection score](SCORE_V1.md) gives the latest period twice as much weight. CV pools out-of-fold predictions for all 9,050 rows in a repeat before averaging the two repeat scores. Cross-fitting within models uses separate grouped folds. The worst column gives the maximum loss across the three periods. The matched columns reweight each phase by the test frequencies of phase design and companion availability. For the 140 unpaired mixed-phase test rows, the corresponding historical calculation turns off trial pooling. This diagnostic assumes missing companions behave like their historical counterparts.

Paired intervals use 2,000 Poisson bootstrap draws over trial IDs, sharing each trial's weight across its rows and both CV repeats. Negative changes favor the proposed model. Intervals describe differences on the reused samples. They omit model-selection uncertainty, refitting variability and any future shift. The [stress table](results/validation/stress.csv) also removes the five most favorable trial contributions per subgroup while keeping the original weights. Small subgroups can have fewer than five favorable trials.

## Decision after the December 16 uploads

**Keep 18 first and 24 as the alternative.** The team reported 18 in second place publicly on December 16. Both add the team's HINT-lite model on single-phase trials. File 18 uses 10%, file 24 uses 20%, and both keep the mixed-phase predictions of 15. The public lead over 24 is only 0.00019.

| File | Official | Forward | Longer gap | Grouped CV | Reported public |
| --- | ---: | ---: | ---: | ---: | ---: |
| 15 | 0.55061 | 0.52752 | 0.56201 | 0.57677 | 0.57750 |
| **18** | **0.55046** | 0.52711 | 0.56052 | 0.57692 | **0.57727** |
| 24 | 0.55064 | 0.52708 | 0.55939 | 0.57752 | 0.57746 |

[All 11 scored submissions](results/validation/scored.csv) · [Scores by split](results/validation/directions_full/splits.csv) · [Phase breakdown](results/validation/directions_full/phases.csv) · [Paired differences against 18](results/validation/directions_full/paired_vs_18.csv)

- Both CV repeats favored 18 over 24. The mean loss difference for 24 minus 18 was +0.00060, with a paired 95% interval of +0.00016 to +0.00105.
- File 24 won five of six chronological comparisons. It lost the ordinary 2010–11 window after restoring the Midterm training IDs. Across the three ordinary windows, the difference was only −0.00003, with an interval of −0.00076 to +0.00071. On longer gaps it was −0.00113, with an interval of −0.00178 to −0.00043.
- File 18 improved on 15 in each of the six chronological comparisons and official validation. It gave up 0.00015 in grouped CV, with an interval spanning zero. Neither the public split nor the historical comparisons establish the private winner.

### Did the restored checks track Kaggle?

Grouped CV flagged 11 and 20, which looked strong on the chronological tests and performed worse than 15 publicly. It also preferred 17, 19 and 23 to 15 even though all three lost publicly. Across the 11 uploads, [Spearman rank correlations with public loss](results/validation/agreement.csv) were +0.06 for CV, −0.14 for official validation, −0.32 for the ordinary forward mean and −0.29 for the longer-gap mean. The small set of related, adaptively selected submissions makes these descriptive checks. Reversing a score or fitting a new weighted average to this history would risk overfitting it.

### Direction for the remaining five slots

The neural contribution helped Phase I across the historical suites. In grouped CV, increasing it from 10% to 20% raised loss in Phases II and III. We tried increasing it on single-phase I alone, leaving the other weights at file 18. This local-only check, `hint_phase_i`, changed official loss by +0.000002, forward by −0.000030, longer-gap by −0.000326 and CV by −0.000063. Every paired interval contained zero. We chose this check after inspecting the phase breakdown. It is too weak to spend a submission on by itself.

For the next model, test a change that can improve ranking within phases. One option is to train the history features using only trials from strictly earlier start years, then compare against the grouped history features in 18. Start year alone cannot establish when outcomes became known. Another is to compare how closely the current neighbors match the disease and treatment jointly for trials with little prior drug history. Use the same 13 splits and paired losses against 18 before choosing uploads. Keep the public scores separate from parameter fitting.

## What was available at submission time

The original four checks and trial bootstrap were available for all five uploads. The full grouped CV repeats finished after the uploads. The complete 13-split results are retrospective.

| File | Additional evidence available by upload |
| --- | --- |
| 18 | Lower loss in all nine original forward phase-by-period cells. The archive replay established that the scoring method worked. |
| 19 | In the reduced model below, the mixed II/III adjustment helped all six chronological checks and both pooled CV repeats. |
| 20 | A diagnostic test of conflicting evidence. More confidence helped the reduced model on future cohorts and hurt its grouped CV. |
| 24 | File 18 had helped publicly. Increasing its neural weight helped the three original time windows but slightly hurt official validation. |
| 23 | The reduced model favored using year in grouped CV and the gap tests. Full longer-gap results became available before upload and favored 23 over 25. |

## What the four original checks showed

File 11 improved on 15 by 0.00528 in forward loss. Matching the test design mix preserved the advantage. Its official advantage of 0.00437 became a disadvantage of 0.00067 on the 584 validation rows outside the forward periods. This slice contains earlier and undated trials. Its role is to show sensitivity to cohort choice. The result alone cannot explain the public score.

File 17's apparent forward improvement of 0.00080 had a paired 95% interval from −0.00195 to +0.00034 for the loss change. The difference between 12 and 15 was similarly small relative to its interval. [Paired differences](results/validation/saved/paired.csv)

## Controlled follow-ups

All changes start from file 15's pooled logits. HINT-lite here is the team's separately trained multimodal network. The Part 1 checkpoints and stopping reasons stay out of these models.

| CSV | Change | Rows changed | Official | Forward | Matched forward |
| --- | --- | ---: | ---: | ---: | ---: |
| 15 | Reference | 0 | 0.55061 | 0.52800 | 0.53392 |
| 18 | Blend 10% HINT-lite on single-phase trials | 1,244 | 0.55046 | 0.52706 | 0.53312 |
| 19 | Subtract 0.25 from log odds for mixed II/III trials | 53 | 0.54995 | 0.52704 | 0.53247 |
| 20 | Multiply single-phase logits by 1.05 | 1,244 | 0.55064 | 0.52691 | 0.53287 |
| 21 | Apply 18 and 19 on their separate groups | 1,297 | 0.54979 | 0.52610 | 0.53167 |
| 22 | Apply 18 followed by 20 | 1,244 | 0.55032 | 0.52593 | 0.53203 |
| 23 | Use 75% year-aware allocation within 18’s program component | 1,500 | 0.55017 | 0.52711 | 0.53317 |
| 24 | Increase 18’s HINT-lite allocation to 20% | 1,244 | 0.55064 | 0.52650 | 0.53269 |
| 25 | Multiply 23’s single-phase logits by 0.95 | 1,500 | 0.55069 | 0.52865 | 0.53465 |

Files 18–22 were defined before the first upload in this batch. We added 23 and 24 after receiving the scores for 18–20. File 18 reduced reported loss by 0.00023 versus 15, while 19 and 20 raised it by 0.00069 and 0.00108. This is why we tested the HINT-lite contribution separately from the calibration changes. The difference between 18 and 23 is the weighting of two already trained program models. File 24 changes just the HINT-lite weight relative to 18. We considered file 25 after file 24. It gave up ground on official validation and forward periods. The team submitted 23 for the last slot. Files 21, 22 and 25 are unscored.

[Exact definitions](src/validation_directions.py) · [All original-split checks](results/validation/directions_saved/summary.csv) · [Candidate hashes](results/validation/candidate_audit.csv)

File 18 improved all nine phase-by-period cells in the original forward tests. File 22 improved all six individual years. File 19 changes 53 rows from 45 trials, including only eight paired trials. A small set of unexpected outcomes could reverse that improvement. The strong result for 21 is the sum of two changes on disjoint groups, so it adds no independent evidence.

### Reduced model sensitivity check

To examine calibration before the biomedical refits finished, we combined the original Midterm file 13 held-out logits at 62.5% with Final program-tree and program-year logits at 22.5% and 15%. We used both [fold-local preprocessing](results/validation/directions_strict/summary.csv) and the [published preprocessing](results/validation/directions_published/summary.csv) for the archived Midterm component. Both use the refitted Final program features. The reduced model omits the separate PubMedBERT components and cannot measure the HINT-lite addition.

In both versions, 19's adjustment lowered loss on official validation, all six chronological checks and both pooled CV repeats. The grouped CV difference was small and its interval included zero. Increasing single-phase confidence helped the time windows and hurt grouped CV by about 0.00055–0.00058. Uncommon-line matching also looked good on average here despite the weaker reported result for 17. These checks help identify conflicting evidence without guaranteeing private performance.

## Additional replay and training commands

Run from this folder. Use the same replay environment as above. The optional archive check needs Git history through commit `5f0c3304`.

```sh
python src/validation_check.py --saved-only --archive
python src/validation.py saved
python src/validation_directions.py saved
python src/validation_candidates.py
```

The [candidate exporter](src/validation_candidates.py) writes upload CSVs to `generated/benchmark/candidates/` and their audit to `generated/benchmark/candidate_audit.csv`. It checks all six previously scored test files before writing, then verifies sample ordering, probabilities and identical predictions within paired trials. No command uploads files.

For fresh fits, use the [training dependencies](README.md#refit-the-models), the Midterm dependencies and the PubMedBERT cache. Each component resumes after completed folds. Use a fresh `generated/benchmark/` run directory when changing the protocol, inputs or model code. The official split uses the existing recorded predictions. The other 12 splits refit the six needed components. The published recipe uses supplied label-free input features for some text vocabularies, embedding scaling and PCA. The strict comparison above covers the archived Midterm control and the reduced sensitivity check. The full Final ensemble retains its published preprocessing.

```sh
python src/embed.py
python src/validation_mid.py
python src/validation_fit.py program
python src/validation_fit.py text
python src/validation_fit.py hint
python src/validation.py refit
python src/validation_directions.py refit
python src/validation_directions.py strict
python src/validation_directions.py published
```

The refit commands write under `generated/benchmark/`. To deliberately replace the retained validation predictions with a complete new run, `python src/validation_pack.py` packs the 12 new component tables and hashes the inputs. Keep the corresponding score tables with that run. The recorded run used Python 3.12, CatBoost 1.2.10, scikit-learn 1.9.0, PyTorch 2.15.0, Transformers 4.57.6 and the NeuML/pubmedbert-base-embeddings weights with SHA-256 `929ddc16369bb4ff6f8e92a6ee9f5e0748f2bef33989b5617533dd50beebe4ef`. Numerical and hardware differences can affect fresh fits.

The [Midterm adapter](src/validation_mid.py) builds the two required stacks, sharing the label-free matrices across splits and recency settings. It refits each supervised base, inner prediction and legacy model. The [text adapter](src/validation_text.py) fits only the two required CatBoost variants. The program and HINT-lite fits use the original implementations. All model calls receive evaluation features with the label removed. Test refits for the proposed CSVs reuse the recorded component probabilities on the 1,500 unlabeled inputs.

## Sampling sensitivity

[Historical resampling](src/validation_resample.py) draws 3,000 synthetic test cohorts from the three original forward windows, matching the test counts of each phase design and companion pattern. Each simulated paired trial contributes its own two linked losses. We divide each simulated cohort at the trial level, using an illustrative one-third or one-half first share. The team reports that Kaggle uses approximately half the test rows publicly. The exact partition and whether it keeps paired trials together are unknown.

For files 12 and 15 the two subsets disagreed on which file won in 43–44% of these simulations. For 17 versus 15 they disagreed in 48–49%. The [results](results/validation/resampling.csv) illustrate how easily small differences can reverse under historical variation. They condition on the empirical mix of earlier trials, exclude refit uncertainty and cannot capture a new distribution shift. Run `python src/validation_resample.py` to repeat the simulation.
