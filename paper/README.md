# Menu selection on a microcontroller and field extraction during pretraining

**KMINI Project · Technical report v1 · 26 December 2026**
[Read the PDF](https://arkazzae.github.io/KMINI/KMINI.pdf) · [Repository copy](KMINI.pdf) · [LaTeX source](main.tex) · [Evaluation guide](../docs/evaluation.md)

We report the KMINI 2.4M release measurements and an interim analysis of a separate 27.5M encoder. This project report has not undergone peer review. The analysis cutoff is 33,239,125,139 input tokens at step 260,000. The final training stage and proposed follow-up trials are outside this snapshot.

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

Use Tectonic with a populated TeX cache or network access on the first run. From the repository root, run

```sh
mkdir -p build/paper
(cd paper && tectonic --outdir ../build/paper main.tex)
```

Review `build/paper/main.pdf` before replacing `paper/KMINI.pdf`. The Pages workflow publishes the reviewed PDF. It does not compile TeX.
