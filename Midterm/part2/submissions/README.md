# Part Two manual Kaggle submissions

See [commit and score-tag history](HISTORY.md) for the trial phases and the separate
record commit for each confirmed submission. Run `python3 Midterm/part2/run.py verify_submission_tags.py`
from the repository root to check every tag against its exact CSV and original evidence.

**Current best: file 13, Kaggle 0.58465, user-reported first place.** The improvement
over file 10 is 0.00144 and over Ani's 0.58688 is 0.00223. It beats the previously
reported leader's 0.58526 by 0.00061. Preserve this exact file as the scored reference.
The [current ledger](leaderboard_results.json) records the score against its hash.

**Winning submission:** [13_file10_legacy30.csv](13_file10_legacy30.csv) blends
70% file 10 with 30% of the original ensemble, refitted on all 9,050 labeled rows.
File 15 scored 0.58492 and did not improve it. **Hold file 16 and the final slot:**
its small local gains are insufficient evidence for another upload. Three of four
additional uploads have reported results; the user reports nine total submissions.
See the [common comparison and evidence](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part2/experiments/leaderboard_sprint/RESULTS.md)
and [four-submission queue](sprint_queue.json).

The [complete common benchmark](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part2/experiments/all_submissions/RESULTS.md) directly
compares all ten files and both Ani winners on the same fixed splits. Use its
tables for cross-recipe comparisons; the historical 01–06 temporal scores below
used a different holdout and should not be compared with the newer scores.
On the common strict benchmark, file 10 improves file 02's chronological mean
from 0.540324 to 0.535890 and longer-gap mean from 0.568506 to 0.563189, while
grouped CV worsens from 0.578048 to 0.586891. The chronological intervals include
zero; the later Kaggle score provides separate evidence of an improvement.

**Previous best: [10_ani_fast2_neighbors_half.csv](10_ani_fast2_neighbors_half.csv).**
It beats Ani's recency model on all six chronological windows in both preprocessing
tracks, with a small grouped-CV improvement. [09_ani_replace_knn5.csv](09_ani_replace_knn5.csv)
has the larger gain on the original three windows, but a small CV regression.
File 10 scored **0.58609**; file 09 remains unscored.
The chronological uncertainty intervals remain unchanged by the Kaggle result.

| Candidate | Strict chronological mean | Strict grouped CV | Larger-gap mean | Kaggle |
| --- | ---: | ---: | ---: | --- |
| Ani recency reference | 0.537446 | 0.587411 | 0.564681 | 0.58688 |
| 09: sharper recent kNN | 0.535213 | 0.589230 | 0.563657 | Unknown |
| 10: recent-neighbor blend | 0.535890 | 0.586891 | 0.563189 | **0.58609** |
| 11: 20% original-ensemble blend | 0.533926 | 0.581169 | 0.561563 | **0.58474** |
| 13: 30% original-ensemble blend | 0.533405 | 0.578966 | 0.561247 | **0.58465** |
| 15: recent tree and phase trend | 0.532700 | 0.578254 | 0.560879 | 0.58492 |
| 16: 30% original ensemble + 20% sharp neighbors | 0.533037 | 0.579112 | 0.561154 | Unknown; hold |

See [full findings](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part2/experiments/ani_extensions/RESULTS.md) and the
[recipes, checksums and native bundle manifest](ani_extensions_manifest.json).
The export manifest is frozen at its pre-Kaggle state; the current ledger records
later scores. The all-submission benchmark retains its original ledger snapshot
so local fitting and selection evidence remain reproducible.
The [previous research round](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part2/experiments/stack_improvements/RESULTS.md) and its
[empty promotion manifest](stack_improvements_manifest.json) remain historical records.

Historical results below used Ani's **0.58688** reference. Our 03 scored **0.59562**, then 02 improved to **0.58993**, file 10 to **0.58609**, and file 11 to **0.58474**. Initial 01/04 remain unscored. **Hold 05/06; use the fixed benchmark for future comparisons.**

| submission | validation_logloss | temporal_logloss | kaggle_score |
| --- | --- | --- | --- |
| 01_balanced_ensemble.csv | 0.55413 | 0.55258 |  |
| 02_text_heavy.csv | 0.55359 | 0.55783 | 0.58993 |
| 03_phase_specialized.csv | 0.55126 | 0.55328 | 0.59562 |
| 04_capped_year.csv | 0.55397 | 0.55387 |  |

## Historical follow-ups — on hold

Hold **05/06** after the Ani comparison. The new chronological benchmark favors Ani over our linear endpoint.

| submission | validation_logloss | temporal_logloss | kaggle_score |
| --- | --- | --- | --- |
| 05_text_later_phases.csv | 0.55860 | 0.56431 |  |
| 06_lighter_tree_blend.csv | 0.55572 | 0.56071 |  |

## Optional Ani-anchored candidates

07 blends 75% of the known 0.58688 reference with 25% of Ani's capped Phase III trend alternative. It has small favorable point differences across both benchmark tracks, but temporal intervals include zero. 08 is an Ani-heavy linear blend: it improves grouped CV but is less consistent across time. Neither has a known Kaggle score. These are historical proposals; file 13 is now the confirmed best. See [the benchmark report](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part2/experiments/local_benchmark/RESULTS.md).

| submission | mean_abs_change_from_ani | kaggle_score |
| --- | --- | --- |
| 07_ani_mild_phase3_trend.csv | 0.00453 |  |
| 08_ani_linear25.csv | 0.01280 |  |

All numbered files have exactly 1,500 rows and columns `ID,label`. Index CSVs are bookkeeping and should not be uploaded. Leaderboard results are tied to file hashes in `leaderboard_results.json`; exact recipes are in the corresponding manifest JSONs.
