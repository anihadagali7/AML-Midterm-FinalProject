# Final Project report

**Built PDF: [final-report.pdf](final-report.pdf) — 6 body pages + 1 page of references.**
The limit is 6 pages excluding references, so the body must end by page 6.

The reported model is **file 18 (0.57727 public)**, with file 15 as its base. Re-check
[the ledger](../part%202/submissions/LEDGER.md) and
[MODEL_DEVELOPMENT.md](../MODEL_DEVELOPMENT.md) before submitting: the selected model and
its deltas changed once already after the first draft was written.

Build `main.tex` with pdfLaTeX + BibTeX (two passes, BibTeX, two more), or upload the folder
to Overleaf. It also builds with a single `tectonic -X compile main.tex`.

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

Numbers come from [MODEL_DEVELOPMENT.md](../MODEL_DEVELOPMENT.md), the
[Part 1 answers](../part%201/README.md), [part 2/results/](../part%202/results/) and the
[submission ledger](../part%202/submissions/LEDGER.md).

Run `python figures.py` from this folder (needs NumPy, pandas, Matplotlib) to rebuild
`fig/q3_reason_errors.png` and `fig/tuning.png`. It reads recorded result tables; it retrains
nothing. Both figures are sized for one column — **changing their height changes the page
count**, so re-check the body ends on page 6 after editing them.

## Staying inside 6 pages

The body fills all six pages with no slack. Anything added needs something of equal size
removed. Levers already spent: `\usepackage{microtype}` is enabled in
[preamble.tex](preamble.tex), tables are `\footnotesize` with `\tabcolsep` at 2pt, and the
per-phase reliability diagram was cut (its ECE and calibration-slope numbers live in the Q4
table instead). To check after an edit, compile and confirm the References heading still
lands at the top of page 7.

[midterm-report.pdf](midterm-report.pdf) is the Midterm write-up, kept here for reference.

---

# CVPR/ICCV/3DV Official LaTeX template 

**Note:** the Microsoft Word version of the template is in the branch [`main-msword`](https://github.com/cvpr-org/author-kit/tree/main-msword).

### History (in reverse chronological order)

- updated for CVPR 2026 [Vladimir Pavlovic](mailto:vladimir@rutgers.edu)
- added styles for `subsubsection` and fixed the wrong PDF bookmarks by [Di Fang](https://github.com/fang-d)
- modernized for CVPR 2025 by [Christian Richardt](https://richardt.name/)
- fixed page centering for CVPR 2025 by [Stefan Roth](mailto:stefan.roth@NOSPAMtu-darmstadt.de)
- inline enumerations and `cvprblue` links for CVPR 2025 by [Ioannis Gkioulekas
](https://www.cs.cmu.edu/~igkioule/)
- added automated LaTeX build testing for CVPR 2025 by [Ahan Shabanov](https://ahanio.github.io)
- references in `cvprblue` for CVPR 2024 by [Klaus Greff](https://github.com/Qwlouse) 
- added natbib for CVPR 2024 by [Christian Richardt](https://richardt.name/)
- replaced buggy (review-mode) line numbering for 3DV 2024 by [Adín Ramírez Rivera
](https://openreview.net/profile?id=~Ad%C3%ADn_Ram%C3%ADrez_Rivera1)
- logic for inline supplementary for 3DV 2024 by [Andrea Tagliasacchi](https://taiya.github.io) 
- modernized for CVPR 2022 by [Stefan Roth](mailto:stefan.roth@NOSPAMtu-darmstadt.de)
- created cvpr.sty file to unify review/rebuttal/final versions by [Ming-Ming Cheng](https://github.com/MCG-NKU/CVPR_Template)
- developed CVPR 2005 template  by [Paolo Ienne](mailto:Paolo.Ienne@di.epfl.ch) and [Andrew Fitzgibbon](mailto:awf@acm.org)
