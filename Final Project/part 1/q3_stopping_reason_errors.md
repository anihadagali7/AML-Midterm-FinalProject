# Part 1, Question 3: Midterm model errors by stopping reason (validation set)

## Setup

- **Model:** our final Midterm recipe (file 13), **fit on the 8,037 training rows only**, scoring the 1,013 rows
  in `outcome_val.csv`. Its validation phase-mean log loss is 0.55328. The predictions
  ([midterm_file13_val_predictions.csv](midterm_file13_val_predictions.csv)) come from the Midterm experiment
  record. Their IDs and labels match `outcome_val.csv` row for row.
- **Labels:** the ground-truth `stopping_reason_val.csv` covers 198 validation trials, all of which failed
  (label = 0). 19 of them have two or three reasons, and they are counted in every category they belong to.
- **Error:** a trial counts as *incorrectly predicted as successful* when the predicted P(success) is ≥ 0.5.
  Because every annotated trial failed, the error rate is the share of each category with p ≥ 0.5.
- Code: [q3_stopping_reason_errors.py](q3_stopping_reason_errors.py). Outputs: `q3_reason_errors.csv`,
  `q3_reason_errors_by_phase.csv` and `q3_reason_errors.png`. Intervals are 95% Wilson intervals.

## Results

| Stopping reason | # samples | Predicted successful | Fraction wrong | 95% CI | Mean P(success) |
| --- | ---: | ---: | ---: | --- | ---: |
| Safety | 21 | 5 | **0.238** | 0.11–0.45 | 0.40 |
| Funding | 9 | 2 | **0.222** | 0.06–0.55 | 0.44 |
| Efficacy | 20 | 10 | **0.500** | 0.30–0.70 | 0.56 |
| Recruitment | 135 | 30 | **0.222** | 0.16–0.30 | 0.37 |
| Other | 34 | 16 | **0.471** | 0.32–0.63 | 0.47 |
| *All annotated failures* | 198 | 54 | 0.273 | 0.22–0.34 | 0.40 |
| *Failed, no stopping reason* | 254 | 95 | 0.374 | 0.32–0.44 | 0.45 |
| *All failed validation trials* | 452 | 149 | 0.330 | 0.29–0.37 | 0.43 |

![False-success rate by stopping reason](q3_reason_errors.png)

**By phase:** fraction wrong, shown as wrong / n.

| Phase | Safety | Funding | Efficacy | Recruitment | Other |
| --- | --- | --- | --- | --- | --- |
| I | 0.38 (3/8) | 0.25 (1/4) | 1.00 (1/1) | 0.13 (3/24) | 0.75 (3/4) |
| II | 0.11 (1/9) | 0.00 (0/4) | 0.36 (4/11) | 0.17 (15/90) | 0.25 (5/20) |
| III | 0.25 (1/4) | 1.00 (1/1) | 0.62 (5/8) | 0.57 (12/21) | 0.80 (8/10) |

## Discussion

1. **Efficacy failures are the hardest: half are predicted to succeed.** It is the only category whose mean
   predicted probability is above 0.5 (0.56). A trial that fails on efficacy usually *looks* like a good trial
   before it starts: it enrolled, was safe and was funded. The failure appears only when the endpoint data
   arrive. Our model sees only pre-trial descriptors (eligibility text, disease, drug, ICD codes, metadata),
   which carry little information about whether the drug actually works. The 254 failed trials with no
   stopping reason behave similarly (37% wrong). Most of them presumably ran to completion and then missed
   their endpoint, which is effectively a silent efficacy failure.
2. **Operational failures are caught more often.** Recruitment (22%), Funding (22%) and Safety (24%) all fall
   below the overall 27%. Recruitment problems are partly visible in the protocol: long, restrictive
   eligibility criteria, rare diseases and small sponsors. Our TF-IDF and neighbor features capture these, and
   similar past trials that under-enrolled pull the prediction down (mean P = 0.37). Recruitment is 68% of the
   annotated set (135/198), so it largely determines the annotated average.
3. **"Other" is close to Efficacy (47%).** This category mixes sponsor decisions, strategic or business
   reasons and study-design changes. These are external to the protocol text, so a pre-trial model has little
   to go on.
4. **Phase matters as much as the reason.** Phase III errors are high in every category, for example
   Recruitment 57% vs. 13–17% in Phases I/II. Phase III has the highest base success rate (0.65 in train+val)
   and success rates rise over time. Our recency-weighted, log-loss-calibrated model therefore assigns most
   Phase III trials probabilities above 0.5, which is correct on average but pushes the failures over the
   threshold. Phase II has the lowest base rate (0.48) and the fewest false successes. A fixed 0.5 threshold
   interacts with each phase's prior. This is one reason Log Loss and a single-threshold error rate can tell
   different stories (see Question 4).
5. **Caveats.** Funding (n = 9), Efficacy (20) and Safety (21) are small, and their intervals overlap. Only the
   gap between Efficacy/Other and Recruitment approaches significance: Recruitment's interval is 0.16–0.30 and
   Efficacy's is 0.30–0.70. Many phase-level cells have fewer than 5 trials and should not be read individually.
   The annotations cover only 198 of the 452 failed validation trials (44%), and those annotated trials are
   biased toward trials that stopped early.

**Implication for Part 2:** the remaining error is concentrated in failures that cannot be seen from the
protocol, efficacy failures in particular, and in Phase III. Improvements should target features that predict
efficacy, such as drug mechanism, molecular structure and the disease's historical success rate (the kind of
knowledge HINT injects through its ADMET and disease-risk modules), and phase-aware calibration, rather than
more eligibility-text modeling.
