# Part 1 retention policy

Keep **complete results for active leaders and useful matched controls**. For unsuccessful experiments, keep the recipe and results well documented, then remove the bulky generated evidence. This extends the [existing LDA retention policy](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/lda_ensemble/EVIDENCE.html) across Part 1.

## Keep for every experiment

- Source code or notebook, exact settings, data/feature choices, seeds, saved protocol or split reference, and decision rule.
- Complete compact score tables, the declared parent/control, selection criteria, and a short conclusion. Include negative results, failures, and limitations.
- Enough dependency and environment information to regenerate the experiment when it becomes useful again.

## Keep detailed evidence selectively

- The selected anchored80/Cand2_20 winner and previous 75/25 anchored/LDA control: frozen recipe, exact scored CSV, full component/blend predictions, and matched evaluation evidence. Preserve the existing anchored and LDA component artifacts and fitting/generated-label records without duplicating them.
- The common grouped comparison and competitive LDA/Ani references: predictions, scores, truth, IDs, and audits needed to rescore and make paired comparisons.
- Exact scored submission CSVs, their hashes, source/recipe, fitting population/access, score provenance, and immutable tags. Preserve selected historical checkpoint models when their result records identify them.
- Original supplied inputs and saved split assignments. Keep useful benchmark-control predictions when existing comparisons or replay helpers depend on them.

A former within-study winner does not automatically earn permanent full storage. Preserve its conclusions and any submitted artifact; retain detailed outputs only when it remains a useful reference or dependency.

## Remove after checking summaries

Remove unsuccessful fitted models, repeated generated datasets, transformed feature matrices, per-trial label audits, fold caches, prediction dumps, and logs. Check their aggregate scores against the retained summaries before removal. Do not replace them with a duplicate compressed archive or an exhaustive discarded-file inventory.

Retain compact per-study counts and verification results. Historical manifests may still name discarded outputs: those hashes describe the original run, not the current retained files. Current retention manifests define what can still be verified.

Run historical replays in disposable output directories. Extract useful summaries and remove regenerated bulk afterward. Regenerate upstream model/data dependencies when an old notebook expects a discarded artifact; keep its original recipe unchanged.

## Current records

| Research family | Retention and verification |
|---|---|
| Report integration | [Current audit](reporting/INTEGRATION.md); no scored recipes or artifacts rewritten |
| Selected Cand2 blend and candidate audit | [Winner evidence](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/experiments/cand2_followup_v1/README.md), [strict final export](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/experiments/cand2_submission_v1/README.md), [candidate controls](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/experiments/dylan_v2_candidates_v1/README.md); exact score packets remain useful for matched comparisons |
| Graph, refinement, Other, and partial-label studies | [Research index](RESEARCH_INDEX.html) links fixed settings, complete compact summaries, failures, and retention records; log-odds and partial-Other scored CSVs retained |
| Complementary heads | [Full v1/v2 evidence and closeout](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/complementary_submission_v1/README.md); useful matched predictions and exact .89316 CSV retained, unsuccessful fold caches and fitted estimators removed |
| Closed weight/partner follow-ups | [Closeout](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/blend_followup_v1/README.md); two exact unsubmitted exports retained as provenance, redundant candidate arrays removed |
| Older main Part 1 experiments | [31-study catalog and cleanup verification](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/legacy_retention_v1/README.md) |
| Earlier simple/trusted iterations | [Compact records and comparison correction](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/early_iterations/README.md) |
| Anchored transductive ablations | [Fixed recipes, complete compact results and interpretation](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/anchored_transductive_v1/README.md); unsuccessful prediction caches removed after rescoring |
| Anchored neighbor/blend ablations | [Three fixed ideas and complete results](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/anchored_neighbor_blend_v1/README.md); full evidence for the submitted 0.89850 blend and matched controls, compact results for unsuccessful neighbor changes |
| PySR symbolic classifiers | [Complete negative study](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/pysr_v1/README.md); all 84 cases, sufficient statistics, equations, fit audits and controls retained; nonwinning prediction caches removed after independent rescoring |
| User-requested PySR blend trial | [Full235 preparation](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/pysr_blend_submission_v1/README.md); reported 0.89423; exact scored CSV, equations, recipes, summaries and provenance retained. Final fitted state, generated-label copy and score dump were removed after verification; the unused isolated Python/Julia environment was also removed |
| Submitted 75/25 blend | [Frozen final-235 preparation and score record](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/anchored_lda_blend_submission_v1/README.md); exact scored CSV and complete scores retained, existing component fits referenced |
| LDA and feature research | [Existing retention and replay guide](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/lda_ensemble/EVIDENCE.html) |
| New Directions | [Existing compact archive](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/research/new_directions/index.html); unchanged by this cleanup |
| Current leaders | [Comparison](https://github.com/anihadagali7/AML-Midterm-FinalProject/blob/5f0c3304b7073dad3f36a9d1f46e630b840cdabb/part1/experiments/current_leaders_grouped_v1/comparison.csv) and [verification commands](README.md#testing-and-verification) |

This is storage cleanup. It does not change scores, fitting boundaries, model selection, or submission status. Older Git commits and scored tags remain intact; removing files from the current checkout does not rewrite repository history.
