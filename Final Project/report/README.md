# Final Project report

The [current PDF](final-report.pdf) and LaTeX draft still describe file 18. **The selected model is [26](../part%202/README.md#selected-model), with public loss 0.57719.** The six body pages are full. Replace outdated comparisons as you revise. Keep references on page seven.

## Revision checklist

1. Update the abstract, introduction, methods, tables and discussion together. The gain is 0.00746 over Midterm 13 and 0.03357 over frozen HINT. File 15 supplies the base logits. File 26 uses 10% or 20% HINT-lite on single-phase rows depending on treatment history, then mixes in a 5% earlier-trial model on every row. Earlier starts do not guarantee observed outcomes at prediction time.
2. Use the [restored validation table](../MODEL_DEVELOPMENT.md#results-to-use-in-the-report) for the headline comparison. Label the [original four-check ablations](../part%202/results/text_ablation.csv) separately. Update agreement to [14 uploads](../part%202/results/validation/agreement.csv). File 11 led three local measures. File 27 led the frozen rule. File 26 led publicly by 0.00008 over 18. The private outcome is unknown.
3. Focus the explanation on the matched biomedical text test and [pooling and neighbors](../part%202/results/attribution.csv). The Midterm already used text and related trials. Distinguish local evidence from public changes across multiple simultaneous adjustments.
4. Correct [Q3](../part%201/q3_stopping_reason_errors.md) throughout, including figure labels. The 198 annotated rows cover 171 trials. The Midterm predicted success on 30 of 135 recruitment failures and correctly flagged 105. For Q2 use unchanged HINT at 0.61076. The calibration experiment alone cannot explain the rest of its gap.
5. Confirm team responsibilities in [main.tex](main.tex), check the [assignment template and length](../README.md#report-checklist), regenerate figures and rebuild the PDF.

## Sources

| File | Contents |
| --- | --- |
| [main.tex](main.tex) | Title, author block, team responsibilities, section includes |
| [sec/0_abstract.tex](sec/0_abstract.tex) | Abstract |
| [sec/1_intro.tex](sec/1_intro.tex) | Motivation, dataset, temporal shift |
| [sec/2_related.tex](sec/2_related.tex) | HINT and the methods our models build on |
| [sec/3_methods.tex](sec/3_methods.tex) | Evaluation protocol, frozen HINT, Midterm control, new representations, models, final blend |
| [sec/4_results.tex](sec/4_results.tex) | Q2 HINT comparison, Q3 stopping reasons, Q4 metrics, Part 2 components and ablations |
| [sec/5_discussion.tex](sec/5_discussion.tex) | Why the final model wins, limitations, future work |
| [main.bib](main.bib) | References |
| [figures.py](figures.py) | Regenerates everything in `fig/` |

## Build

Run `python figures.py` here with NumPy, pandas and Matplotlib for the two report figures. Review the captions and page breaks after any changes. Compile with `tectonic -X compile main.tex` or run pdfLaTeX twice, BibTeX, then pdfLaTeX twice. Review `main.pdf` before replacing `final-report.pdf`.

The [Midterm report](midterm-report.pdf) is here for reference. See the [Part 1 answers](../part%201/README.md), [model development](../MODEL_DEVELOPMENT.md) and [submission ledger](../part%202/submissions/LEDGER.md) for evidence.
