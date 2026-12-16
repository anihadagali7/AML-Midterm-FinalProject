# Part 1: stopping reasons

**Selected report winner: 80% anchored / 20% strict-inductive five-seed Cand2, reported Kaggle sample-wise F1 0.89935.** Model exploration is closed for this report phase. The [matched comparisons](../evidence/part1_comparison.csv), scored files and [submission notebooks](../submission/midterm/part1/README.md) are available here. For the full studies and portable notebook build, see the [historical checkout](../README.md#historical-experiments-and-notebook-builds).

## Read this first

1. [Winning model](MODEL.md): inputs, both components, fitting boundaries, and the final prediction rule.
2. [Report guide](REPORT_GUIDE.md): comparable measurements, per-label results, negative findings, and limitations. Its tables are generated from retained evidence.
3. [Exact checkpoint and report handoff](REPORT_HANDOFF.md): immutable score tag, CSV hash, source references, and report files.
4. [Research index](RESEARCH_INDEX.html): every research family, including the later PySR and complementary-head trials.

The [report source](../report/main.tex) and [compiled PDF](../submission/report.pdf) describe the selected blend. The [executed notebook](part1.ipynb) describes and refits its anchored component. Use the [winning exporter](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/experiments/cand2_followup_v1/export_blend.py) for the complete blend; the notebook alone is not the final model.

## Testing and verification

[TESTING_POLICY.md](TESTING_POLICY.md) defines the saved grouped folds, access boundaries, metric, and advancement rule. Train157 and Pooled235 each use eight repeats of five folds. Original validation uses a separate 157-label fit; chronology combines three earlier-to-later windows. The winner's blend comparisons reuse verified held-out component scores.

The winner improved both grouped means versus anchored, but its 5/1/2 Train157 and 4/1/3 Pooled235 wins/ties/losses did not satisfy the original five-wins-in-both-pools rule. The subsequent authorized exploratory submission supplied the highest reported Kaggle score. The previous 75/25 anchored/LDA blend still has a higher Pooled235 mean. These are reused development comparisons, not an untouched holdout or a significance test.

Run `python3 Midterm/verify.py` from the repository root to reconstruct the selected labels from both components and check the scored files. The [historical verification guide](reporting/README.md) covers the full research checks and original environments.

## Folder guide

| Location | Purpose |
|---|---|
| [MODEL.md](MODEL.md), [REPORT_GUIDE.md](REPORT_GUIDE.md), [REPORT_HANDOFF.md](REPORT_HANDOFF.md) | Current report entry points |
| [reporting/](reporting/) | Generated comparison and submission tables, verification, integration record |
| [submissions/](submissions/README.md) | Exact scored artifacts, immutable result records, historical unsubmitted files |
| [experiments/](https://github.com/anihadagali7/AML-Midterm-FinalProject/tree/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/experiments) and [research/](RESEARCH_INDEX.html) | Historical studies in Git, indexed by research question |
| [data/](data/) | Supplied Part 1 inputs |
| [part1.ipynb](part1.ipynb), [anchored_solution.py](anchored_solution.py) | Anchored component, preserved for exact reproduction |
| [RESEARCH_HANDOFF.md](RESEARCH_HANDOFF.md) | Closed research phase and outcome summary |
| [TESTING_POLICY.md](TESTING_POLICY.md), [RETENTION.md](RETENTION.md), [AGENTS.md](AGENTS.md) | Evaluation, storage, and workflow rules |
| [Historical notebooks](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/historical_notebooks/README.md) | Earlier entry notebooks and exports |

The archive preserves the original study paths for frozen protocols and hashes. Preparation-time manifests and archived READMEs describe their original checkpoints; later [scored records](submissions/README.md) determine submitted status. The report winner is explicitly identified above, regardless of historical filenames containing “best” or “current.”
