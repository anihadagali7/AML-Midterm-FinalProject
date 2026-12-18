# Part 2 validation

**File 26 is the selected submission.** File 18 remains the [fixed scoring reference](SCORE_V1.md). The [score table](results/validation/scored.csv) covers all 14 uploads, with the [Midterm refit](results/validation/full/summary.csv) as a separate control. [Reported submissions](submissions/LEDGER.md) · [Model history](../MODEL_DEVELOPMENT.md)

## Why these checks

We average binary log loss equally over Phases I, II and III. The test set has 1,500 rows from 1,442 trials with 500 rows per phase. Labeled trials with known starts run through 2013. Test starts span 2014–2021. Official validation mixes historical years, so we also ask how well predictions transfer to later periods and different trials.

| Check | Fitting population | Evaluation |
| --- | --- | --- |
| Official | 8,037 training rows | 1,013 supplied validation rows |
| Forward | Through 2007, 2009 or 2011 | Next two years, ending in 2009, 2011 or 2013 |
| Longer gap | Through 2005, 2007 or 2009 | Same three periods after skipping two years |
| Grouped CV | Two thirds of the 9,050 labeled rows by trial | Remaining third, three folds twice |

Every supervised fit excludes its evaluation trials. Forward and gap summaries weight the three windows equally. CV pools out-of-fold rows before scoring each repeat. We average the two repeat scores. The six time checks reuse 3,731 evaluation rows and 429 also appear in official validation. Results describe development on overlapping samples.

[Restored IDs](predictions/validation/protocol.json.gz) follow the Midterm split rule. The [split loader](src/evaluation/splits.py) assigns 27 unknown years to 2007 for splitting. The [original four checks](results/validation/saved/summary.csv) omitted those rows from chronological fits. For example, file 18's original forward mean was 0.52706 and its restored mean was 0.52711. The Midterm and Final share trial IDs and labels. ICD fields changed in 255 training, 32 validation and 37 test rows.

## What was available at submission time

Files through 17 used the original four checks. The December 16 batch compared against file 15. Full grouped CV finished after those uploads. We retained 18 over 24 publicly and froze the scoring rule before files 26–28. The rule reweights periods and penalizes the worst regression. It ranks candidates separately from the absolute metrics in the score table.

| File | Official | Forward | Longer gap | Grouped CV | Public |
| --- | ---: | ---: | ---: | ---: | ---: |
| 18 | 0.55046 | 0.52711 | 0.56052 | 0.57692 | 0.57727 |
| 26 | 0.55081 | 0.52684 | 0.55927 | 0.57602 | **0.57719** |
| 27 | 0.55034 | 0.52669 | 0.55899 | 0.57700 | 0.57781 |
| 28 | 0.55081 | 0.52684 | 0.55927 | 0.57602 | 0.57745 |

[Final splits](results/validation/final/splits.csv) · [By phase](results/validation/final/phases.csv) · [Differences from 18](results/validation/score_v1/checks.csv)

**Missing phases.** All historical mixed-phase trials have both rows, so file 28 ties 26 on ordinary checks. The [matched columns](results/validation/final/summary.csv) weight phase designs by test frequencies and simulate the 140 missing companions by scoring unpooled views for 26 and pooled views for 28. The simulation favored 28 by 0.00078 on forward loss. Its public result was 0.00026 worse. The true missingness mechanism is unknown.

**Agreement with public results.** Across 14 uploads the [Spearman correlations](results/validation/agreement.csv) between local and public losses were −0.28 official, −0.16 forward, −0.15 longer gap and +0.23 CV. The dec16 rows preserve the earlier eleven-file comparison. The uploads are related, adaptively selected and share evaluation data. The correlations cannot validate a new selection rule.

The [early sensitivity analysis](results/validation/stress.csv) removes the five most favorable trial contributions while preserving the original weights. [Historical resampling](src/evaluation/resampling.py) simulates 3,000 cohorts matching the test design from original forward windows. For files 12 and 15, the two subsets disagreed on the winner in 43–44% of [simulations](results/validation/resampling.csv). Public and private membership are unknown.

## Replay and refitting

Run `python verify.py` from [Final Project](../README.md#verify-without-retraining) to check all recorded results. For Part 2 alone, use the [replay environment](../requirements-replay.txt) and run both command blocks from `part 2/src`.

```sh
python -m evaluation.checks
python -m compare_finalists
python -m evaluation.leaderboard
python -m evaluation.test_score_v1
```

The first two commands replay split predictions and check exports. The third joins the reported scores after evaluation. The last checks the original six controls. Results go under `generated/benchmark/`. An optional `python -m evaluation.checks --saved-only --archive` checks [Midterm evidence](results/validation/archive/summary.csv) using Git history through 5f0c3304.

For a full refit use the [training environment](README.md#refit-the-models) and existing PubMedBERT cache. Some label-free vocabulary, scaling and PCA steps use all supplied inputs. Historical outcome features use fitting labels only. A trial's earlier start year does not establish that the outcome was known at prediction time.

```sh
python -m models.refit_midterm
python -m models.refit_folds program
python -m models.refit_folds text
python -m models.refit_folds hint
python -m evaluation.validation refit
python -m evaluation.fixed_weights refit
python -m models.trial_history
```

The first four commands refit the 12 additional splits and reuse official predictions. Use a fresh generated directory for changed inputs. The last fits the two later components on all 13 splits and test, comparing each against saved values. The recorded run used Python 3.12, CatBoost 1.2.10, scikit-learn 1.9.0, PyTorch 2.15.0, Transformers 4.57.6 and NeuML/pubmedbert-base-embeddings. Numerical differences are possible across environments.
