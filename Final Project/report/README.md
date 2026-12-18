# From Mechanism to Memory

[Read the revised PDF](final-report.pdf) · [Edit the LaTeX](main.tex) · [Assignment](../assignment/AML_2026___Final_Project.pdf) · [Model development](../MODEL_DEVELOPMENT.md) · [Submission ledger](../part%202/submissions/LEDGER.md)

The paper traces the development of the Midterm ensemble through biomedical text features, treatment histories and adaptive weighting. It compares submission 26 (0.57719 public log loss) with the Midterm and frozen HINT. The [Midterm report](midterm-report.pdf) is available for context.

## Reading and editing

| Assignment requirement | Draft and supporting material |
| --- | --- |
| Cover, team contributions and abstract | [Author block](main.tex) and [abstract](sec/0_abstract.tex) |
| Motivation and data | [Introduction](sec/1_intro.tex) and [trial counts](../part%202/VALIDATION.md) |
| Related work and Q1 | [HINT architecture](sec/2_related.tex), [Midterm comparison](sec/3_methods.tex) and [references](main.bib) |
| Q2 through Q4 | [Results](sec/4_results.tex), [frozen HINT inference](../part%201/q2_hint_inference.ipynb), [stopping reasons](../part%201/results/q3_reason_errors.csv) and [alternative metrics](../part%201/results/q4_metrics.csv) |
| Creativity and training choices | [Methods](sec/3_methods.tex) covers representations, history, pooling and HINT-lite. [Training instructions](../part%202/README.md#refit-the-models) give the implementation details. |
| Performance and optimization | [Results](sec/4_results.tex) covers [13-split comparisons](../part%202/results/validation/scored.csv), [tuning](../part%202/results/catboost_scan.csv), [matched text controls](../part%202/results/text_ablation.csv), [attribution](../part%202/results/attribution.csv) and [selection](../part%202/SCORE_V1.md). |
| Insight, limitations and future work | [Discussion](sec/5_discussion.tex) examines trial-level consistency, failure detection, the HINT comparison and the limits of the public scores. |
| Format and references | The [assigned Overleaf URL](https://www.overleaf.com/latex/templates/cvpr-2018-template/qgmrfntfbqns) serves the CVPR 2026 source. We use its numbered, named-author option, 10 pt, two columns, US letter. Keep the body within six pages including figures. References begin on page seven. |

## Reproduce the report

From this directory with Python 3.12 and the [replay dependencies](../requirements-replay.txt), run

```sh
python ../verify.py
python evidence.py
python figures.py
tectonic -X compile main.tex
```

[Evidence checks](evidence.py) replay all 14 submitted models on the 13 splits, verify the local losses, and report annotated errors, pooling comparisons, the two changes in file 26 and the hindsight experiment. The oracle sees held-out labels only after prediction. It chooses one component per trial by minimizing the sum of the rows' contributions to phase-averaged loss. [Figure code](figures.py) rebuilds all three plots in `fig/` from the recorded tables.

For Overleaf, upload the report folder including `sec/`, `fig/`, `cvpr.sty`, `ieeenat_fullname.bst`, `preamble.tex` and `main.bib`. Select `main.tex` as the root file. Review `main.pdf` and replace `final-report.pdf` after checking pagination. The assignment calls for a single report PDF and a separate code folder named `final` including experiment and figure sources.
