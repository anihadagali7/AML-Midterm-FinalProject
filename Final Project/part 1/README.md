# Part 1 | Evaluate pretrained HINT

**Use the [unchanged checkpoint predictions](hint_part1_submission.csv) and 0.61076 for Q2.** The Midterm file 13 comparison is 0.58465. The selected [Part 2 model](../part%202/submissions/p2_26_adaptive_history.csv) scored 0.57719. The [calibration study](supplement/README.md) is optional supporting evidence for the recency discussion.

| Question | Write-up | Reproduction and report assets |
| --- | --- | --- |
| 1. How does HINT represent trials? | [Architecture and Midterm comparison](q1_hint_architecture.md) | [Fu et al.](../assignment/HINT%20Paper.pdf) |
| 2. How does pretrained HINT score? | [Results and interpretation](q2_hint_vs_midterm.md) | [Completed inference notebook](q2_hint_inference.ipynb) · [Staff version](../assignment/HINT_Final_Project.ipynb) |
| 3. Which failed trials did the Midterm model call successful? | [Stopping reasons](q3_stopping_reason_errors.md) | [Code](q3_stopping_reason_errors.py) · [Counts](results/q3_reason_errors.csv) · [By phase](results/q3_reason_errors_by_phase.csv) · [Figure](results/q3_reason_errors.png) |
| 4. What does log loss miss? | [Ranking, calibration and decisions](q4_alternative_metrics.md) | [Code](q4_alternative_metrics.py) · [Metrics](results/q4_metrics.csv) · [Figure](results/q4_reliability.png) |

## Reproduce the analysis

For Q2, upload [outcome_test.csv](../data/outcome_test.csv) and [hint_smiles.csv](../data/part1_only/hint_smiles.csv) to the completed Colab notebook. It pins the software, loads the staff cache and the three pretrained checkpoints, and scores 500 rows per phase. This step requires network access.

Q3 and Q4 use the [original Midterm validation predictions](inputs/) from models trained on 8,037 rows. Their 1,013 validation rows were held out. The preserved Midterm file 13 validation loss of 0.55328 differs from the Final data refit of 0.55430 in [Part 2](../part%202/README.md). Keep these comparisons separate.

From this folder, run `python q3_stopping_reason_errors.py` and `python q4_alternative_metrics.py`. The scripts write new tables and figures under `generated/results/`. The [recorded results](results/) remain unchanged. Q3 uses the supplied stopping reasons only for analysis. Q4 uses 2,000 bootstrap resamples and ten probability bins.

[Back to the model history](../MODEL_DEVELOPMENT.md)
