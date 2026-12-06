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
   - the Brier score with its Murphy decomposition, BS = Reliability − Resolution + Uncertainty;
   - the **Brier skill score** relative to a featureless predictor that outputs the training success rate of
     the trial's phase.

   The skill score says how much of the achievable improvement over "just know the phase" the model delivers.
3. **Decision view at the 0.5 threshold:** F1, **failure recall** (specificity, the share of failed trials
   flagged as failing) and balanced accuracy. Failure recall connects to Question 3. A false "success"
   represents capital committed to a doomed trial, which is costlier than a false alarm. F1 with success as the
   positive class hides this.

All models are fit on the 8,037 training rows and scored on the 1,013 `outcome_val.csv` rows. For contrast, we
include the Midterm eligibility-text logistic baseline and the constant phase-prior predictor. Code:
[q4_alternative_metrics.py](q4_alternative_metrics.py). Full table: `q4_metrics.csv`.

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

![Reliability diagram](q4_reliability.png)

## What this shows beyond Log Loss

1. **The model ranks well, but probabilities are inherently uncertain.**
   - ROC-AUC is 0.76–0.80 in every phase, so the features separate outcomes clearly. Yet the Brier skill over
     the phase prior is only about 0.20–0.23.
   - The decomposition explains why. Reliability, the miscalibration penalty, is tiny (≤ 0.018). The loss is
     dominated by irreducible *uncertainty*: base rates near 0.5 give p(1 − p) ≈ 0.22–0.25. Resolution is only
     0.05–0.08.
   - So the Midterm model's remaining Log Loss is mostly a **lack of discriminative information**, not poor
     calibration. Improving Log Loss further requires new signal, such as features that predict efficacy
     (Question 3), rather than recalibration.
2. **Calibration is good overall but uneven by phase.**
   - Pooled ECE is 0.039 and the slope is 1.03, but Phase I has ECE 0.10. That is worse than the baseline's
     0.063, even though the final model has the higher Phase I ROC-AUC.
   - Phase I is under-predicted by 3 points and the slope of 1.20 says its probabilities are too conservative.
     Phase III's slope of 1.18 says the same.
   - Phase I has only about 15 trials per bin, so part of this is noise. Still, Log Loss alone (0.559 vs.
     0.556) shows the baseline "winning" Phase I. The split shows the final model ranks Phase I better and loses
     only on calibration. A phase-wise recalibration step (Platt or temperature scaling per phase) is a cheap,
     targeted fix for Part 2.
3. **Threshold metrics tell a different and more alarming story in Phase III.**
   - At 0.5, the model flags only **43% of Phase III failures**, even though Phase III has the best ROC-AUC and
     Log Loss. Phase III's high base rate (0.66) pushes 81% of trials above 0.5.
   - This is the same mechanism behind the high Phase III false-success rates in Question 3. Log Loss and F1
     both reward this behavior. F1 treats success as the positive class, and predicting the majority class
     inflates it.
   - Failure recall and balanced accuracy expose it. A decision-maker who cares about avoiding doomed trials
     should use a phase-specific threshold, or the ranking (AUC), rather than a fixed 0.5 cut.
4. **Metrics disagree on whether the final model beat the baseline.**
   - The final model improves ROC-AUC, Brier skill, failure recall and balanced accuracy in all three phases.
     It improves Log Loss in Phases II and III.
   - But F1 drops in Phase II (0.657 → 0.647), and Log Loss and ECE are slightly worse in Phase I.
   - The F1 drop comes from predicting success *less* often (40.5% vs. 46.5% of Phase II trials). That is the
     direction that catches more failures (failure recall 0.70 → 0.77). Judging by F1 alone would have reversed
     the conclusion.
   - The AUC confidence intervals overlap, so the ranking gains are modest. The improvement is consistent but
     small.

**Recommendation.** Report Log Loss (the competition metric) together with per-phase ROC-AUC for ranking, a
reliability diagram with ECE for calibration, and failure recall or balanced accuracy for decisions. For
Part 2, this points to two levers:
- more discriminative features, to raise resolution;
- per-phase calibration, to fix the Phase I and III slopes.

Neither can be identified from Log Loss alone.
