# KMINI: Menu Selection on a Microcontroller and Field Extraction During Pretraining

**KMINI Project · Preprint · 26 December 2026 · 7 pages**

[Read the PDF](https://arkazzae.github.io/KMINI/KMINI.pdf) · [Download LaTeX sources (ZIP)](https://arkazzae.github.io/KMINI/KMINI-source.zip) · [Repository copy](KMINI.pdf) · [Evaluation guide](../docs/evaluation.md)

We report the KMINI 2.4M release measurements and an interim analysis of the 27.5M encoder. The analysis cutoff is 33,239,125,139 input tokens at step 260,000. The final training stage and proposed follow-up trials are outside this snapshot.

This project preprint has not undergone peer review or been submitted to arXiv. It uses the official [ACL style files](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) in `preprint` mode. The upstream files [acl.sty](acl.sty) and [acl_natbib.bst](acl_natbib.bst) are included unchanged with their original notices.

## Recompute the summaries

Run from the repository root with Python 3.9 or later. [summarize.py](summarize.py) uses the standard library. The figure in the report and the plot on the installer page read the checkpoint CSV directly.

```sh
python3 paper/summarize.py
```

- [checkpoints.csv](checkpoints.csv) contains all 13 paired measurements at 20,000-step intervals. `tokens` counts non-padding positions including special tokens. `val_mlm` is loss and `val_mlm_acc` is a fraction. The remaining columns are percentages or F1 points. Suffixes `_1` and `_2` identify the two fine-tuning seeds. `new_em` precedes adaptation. `em`, `f1`, `precision` and `recall` follow it.
- [fields.csv](fields.csv) contains all 25 field names at the last checkpoint. `gold` and `train` count spans. `seen` counts validation occurrences whose normalized word sequence appears under the same field in the corresponding SNIPS draw. `f1` is the post-adaptation span score.
- The script checks measurement spacing, token ordering, score ranges, consistency with a 700-request denominator and field support. It averages the rounded probe scores with equal weight per seed and checkpoint. The exploratory windows use steps 20k–80k and 200k–260k. Changes are computed before display rounding.

The [2.4M model card](../models/kmini-2.4m/) and [release](https://github.com/Arkazzae/KMINI/releases/tag/kmini-1-v0.1.0) describe the earlier selector. The [27.5M reference probe](../models/kmini-27.5m/experiments/) documents the evaluation protocol. No request texts, row predictions, private datasets or encoder weights are included in these tables.

## Build the paper

Unpack the source ZIP into an empty directory or work from this repository's `paper/` directory. Use pdfLaTeX and BibTeX with a TeX Live installation including PGFPlots, Times, Inconsolata and microtype. Run these commands in the directory containing [main.tex](main.tex).

```sh
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The output is `main.pdf`. The figure reads [checkpoints.csv](checkpoints.csv). The tables are typeset directly in the manuscript. BibTeX reads [references.bib](references.bib). Keep all five source files together at the archive root.

The [Pages builder](../web/site.py) copies the reviewed `KMINI.pdf` and creates the source ZIP separately. After edits, rebuild and check the paper before replacing the reviewed PDF. See [arXiv's TeX instructions](https://info.arxiv.org/help/submit_tex.html) for source requirements. The project byline is for this repository edition. Before a formal submission, confirm the full author list, affiliations and consent under [arXiv's author guidance](https://info.arxiv.org/help/prep.html).
