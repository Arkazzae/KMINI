# KMINI 2.4M: Selecting Actions and Abstaining on an ESP8266

**KMINI Project · Preprint · 26 December 2026 · 7 pages**

[Read the PDF](https://arkazzae.github.io/KMINI/KMINI.pdf) · [LaTeX archive](https://arkazzae.github.io/KMINI/KMINI-source.zip) · [Repository PDF](KMINI.pdf) · [Model card](../models/kmini-2.4m/) · [USB installer](https://arkazzae.github.io/KMINI/)

This paper studies the released English action selector. The default INT8 file makes 14,196 correct decisions on 16,218 sealed menu presentations in desktop C. The ESP8266EX comparison covers 300 validation presentations. It measures latency, memory and agreement with desktop C.

The preprint has not been submitted to arXiv or peer reviewed. It uses the official [ACL style files](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) in `preprint` mode. The upstream files [acl.sty](acl.sty) and [acl_natbib.bst](acl_natbib.bst) are included unchanged with their original notices.

## Recompute the decision rates

From the repository root, run `python3 paper/summarize.py`. The [script](summarize.py) uses the Python standard library. The paper's Figure 1 reads both CSVs directly.

- [domains.csv](domains.csv) partitions the sealed core into known intents, held-out subjects and held-out banking. Each row describes the released file at its stored threshold.
- [thresholds.csv](thresholds.csv) applies three validation-selected thresholds to the same sealed core. Thresholds shown here are rounded labels for the recorded policies. The released threshold is `0.39377734065055847`.
- `present` counts menus with a correct option. The three outcomes are `correct_pick`, `wrong_pick` and `missed`. `absent` counts menus with no fitting option. On these menus, `false_accept` counts any selection.
- Decision accuracy is `(correct_pick + absent - false_accept) / (present + absent)`. The stacked bars in Figure 1 use all presentations within a group as their denominator. Conditional false acceptance uses only `absent`.

The counts come from the release evaluation's aggregate rates and denominators. Each conditional fraction was rounded to four decimal places. Multiplying by its denominator and rounding to the nearest integer recovers a unique count for the recorded groups. No individual sealed request or prediction is distributed. The primary metric counts both option orderings of a retained example.

## Repeat the example from Appendix A

Download the [released weights](https://huggingface.co/Arkazzae/KMINI-1/tree/a2759a072c22fec7d1f18753091b19ad525b44cb) as `kmini1.bin`. From the repository root run

```sh
cc -O2 -o kmini models/kmini-2.4m/runtime/host.c models/kmini-2.4m/runtime/kmini.c -lm
./kmini kmini1.bin <<'MENUS'
turn the heating down a bit|Lower the temperature|Raise the temperature|Turn on the lights|Set a timer
turn the heating down a bit|Turn on the fan|Raise the temperature|Turn on the lights|Set a timer
MENUS
```

The default model accepts both requests. For the second menu it incorrectly selects “Raise the temperature”. Compare the best option's probability to 0.692 to reproduce the stricter decision. These illustrative requests are separate from the benchmark.

## Build the paper

Unpack the six files in the [source ZIP](https://arkazzae.github.io/KMINI/KMINI-source.zip) together, or work from `paper/`. Use TeX Live with pdfLaTeX, BibTeX, PGFPlots, Times, Inconsolata and microtype. Run `latexmk -pdf main.tex` or the following commands in the directory containing [main.tex](main.tex).

```sh
pdflatex -halt-on-error main.tex
bibtex main
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

The output is `main.pdf`. The [Pages builder](../web/site.py) copies the reviewed `KMINI.pdf` and creates a separate source ZIP containing the TeX source, the [bibliography](references.bib), both styles and both data tables. Before a formal submission, confirm the author list, affiliations and consent under [arXiv's guidance](https://info.arxiv.org/help/prep.html) and check the [TeX requirements](https://info.arxiv.org/help/submit_tex.html).
