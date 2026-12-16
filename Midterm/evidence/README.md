# Selected Midterm evidence

These six files are byte-for-byte copies from
[5f0c3304](https://github.com/anihadagali7/AML-Midterm-FinalProject/tree/5f0c3304b7073dad3f36a9d1f46e630b840cdabb).
The paths below are relative to that commit. Use `git show 5f0c3304:<path>`
to inspect a source file.

| Local copy | Original path |
| --- | --- |
| [Part 1 component scores](part1_components.npz) | `part1/experiments/cand2_followup_v1/blend_final_predictions.npz` |
| [Part 1 matched comparisons](part1_comparison.csv) | `part1/experiments/cand2_followup_v1/results/summary.csv` |
| [Part 2 component probabilities](part2_components.npz) | `part2/experiments/final_handin/recorded_components.npz` |
| [Part 2 model and packet hashes](part2_provenance.json) | `part2/experiments/final_handin/recorded_components_provenance.json` |
| [Part 2 recency comparisons](part2_recency.csv) | `part2/experiments/ani_extensions/decision/strict/summary.csv` |
| [Part 2 longer time gaps](part2_time_gaps.csv) | `part2/experiments/ani_extensions/decision/gaps/strict/summary.csv` |

Use the `current` rows for [Part 1 grouped comparisons](../part1/REPORT_GUIDE.md).
The `J` rows refer to a separate historical diagnostic.
For Part 2, `fast2_neighbors_half` is file 10. The [hand-in comparison](../submission/midterm/part2/results/common_benchmark.csv)
also includes the later blends, with `mix_legacy01_0.3` identifying file 13.

The [replay script](../verify.py) uses recorded test predictions. For a new
fit on the Final Project inputs, use the [control model](../../Final%20Project/part%202/src/m00_midterm_control.py).
