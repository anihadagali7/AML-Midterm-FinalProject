# Part 1, Question 4: Evaluating the Midterm model beyond Log Loss

## Proposed approach

A single number such as Log Loss mixes two different properties of a probabilistic classifier:

- **Discrimination:** does the model rank successful trials above failed ones?
- **Calibration:** when it says 70%, do about 70% of those trials succeed?

It also says nothing about the **decisions** a user would make with a threshold. We therefore evaluate the
Midterm model with three complementary views, each per phase, because phases differ in base rate and in how
they are scored on Kaggle:

1. **Discrimination: ROC-AUC (with a 2,000-sample bootstrap 95% CI) and PR-AUC.** These do not depend on
   calibration or threshold. They answer whether the features separate the classes at all. A portfolio manager
   triaging trials needs this.
2. **Calibration and Brier decomposition.** We report:
   - expected calibration error (ECE, 10 quantile bins);
   - calibration-in-the-large (mean prediction minus observed rate);
   - calibration slope (logistic regression of y on logit p; 1 is ideal, > 1 means under-confident);
   - the raw Brier score and a binned Murphy decomposition. Reliability − Resolution + Uncertainty describes the score after replacing probabilities by bin means.
   - the **Brier skill score** relative to a featureless predictor that outputs the training success rate of
     the trial's phase.

   The skill score says how much of the achievable improvement over "just know the phase" the model delivers.
3. **Decision view at the 0.5 threshold:** F1, **failure recall** (specificity, the share of failed trials
   flagged as failing) and balanced accuracy. Failure recall connects to Question 3. A false "success"
   represents capital committed to a doomed trial, which is costlier than a false alarm. F1 with success as the
   positive class hides this.

All models are fit on the 8,037 training rows and scored on the 1,013 `outcome_val.csv` rows. For contrast, we
include the Midterm eligibility-text logistic baseline and the constant phase-prior predictor. Code:
[q4_alternative_metrics.py](q4_alternative_metrics.py). See the [full table](results/q4_metrics.csv).

## Results (Midterm final model; baseline in parentheses)

| Metric | Phase I (n=149) | Phase II (n=501) | Phase III (n=363) |
| --- | --- | --- | --- |
| Log loss ↓ (phase prior: 0.683 / 0.692 / 0.640) | 0.559 (0.556) | 0.587 (0.600) | 0.513 (0.529) |
| ROC-AUC ↑ [95% CI] | 0.791 [0.71, 0.86] (0.783) | 0.757 [0.71, 0.80] (0.740) | 0.795 [0.75, 0.84] (0.774) |
| PR-AUC ↑ (positive = success) | 0.832 (0.835) | 0.735 (0.717) | 0.883 (0.862) |
| Brier ↓ | 0.188 (0.188) | 0.200 (0.206) | 0.171 (0.176) |
| Brier skill vs. phase prior ↑ | 0.234 (0.231) | 0.197 (0.173) | 0.235 (0.214) |
| Resolution ↑ / Reliability ↓ | 0.077 / 0.018 | 0.051 / 0.002 | 0.059 / 0.006 |
| ECE ↓ | **0.100** (0.063) | 0.029 (0.027) | 0.059 (0.058) |
| Mean pred − observed rate | −0.032 | −0.001 | +0.022 |
| Calibration slope (1 = ideal) | 1.20 | 0.95 | 1.18 |
| F1 at 0.5 ↑ | 0.788 (0.765) | 0.647 (0.657) | 0.839 (0.833) |
| **Failure recall at 0.5** ↑ | 0.719 (0.562) | 0.770 (0.702) | **0.431** (0.423) |
| Balanced accuracy at 0.5 ↑ | 0.753 (0.693) | 0.686 (0.677) | 0.682 (0.674) |

![Reliability diagram](results/q4_reliability.png)

## What this shows beyond Log Loss

1. **Ranking and calibration can move independently.** The Midterm model ranked Phase I outcomes slightly better than the eligibility baseline (ROC-AUC 0.791 versus 0.783), yet log loss and ECE were worse. The confidence intervals overlap. With about 15 Phase I observations per bin, the calibration estimates are noisy.
2. **Average calibration masks differences.** The pooled ECE was 0.039, compared with 0.100 in Phase I. Mean Phase I predictions fell 3.2 percentage points below observed success. The binned Brier reliability term was largest in Phase I. This suggested trying calibration alongside richer features. The decomposition alone cannot explain the remaining log loss.
3. **The threshold matters.** The model ranked Phase III trials best by ROC-AUC but flagged just 43% of Phase III failures at 0.5. In Phase II, failure recall rose from 0.702 to 0.770 while success-class F1 fell from 0.657 to 0.647. Which change matters depends on the cost of each error.

For the report, pair log loss with per-phase ROC-AUC, reliability plots and failure recall. [Part 2 comparisons](../MODEL_DEVELOPMENT.md) test whether changes to features and probability calibration transferred to later cohorts.
