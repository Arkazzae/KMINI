# KMINI 27.5M preliminary extraction results

**26 December 2026 · 13 checkpoints · 26 fine-tuning runs**

This snapshot covers one encoder pretraining run through step 260,000 (33,239,125,139 input tokens). It precedes the planned learning-rate decay and masking change. The same 700 SNIPS validation requests and two fine-tuning seeds are reused throughout. The observations are correlated.

At the cutoff, the two runs scored 48.4% and 45.4% sentence exact match after adaptation on 350 examples. Mean span F1 was 71.05. Comparing the first four checkpoints with the last four, mean span F1 rose from 69.45 to 71.08 while exact match changed from 46.91% to 46.73%. These are descriptive statistics for an unfinished run.

See the [protocol](../README.md#reference-measurement), [metric definitions](../../../../docs/evaluation.md) and [proposed development comparison](../README.md#controlled-comparison).

## Recompute the summaries

Run from the repository root with Python 3.9 or later. [summarize.py](summarize.py) uses the standard library.

```sh
python3 models/kmini-27.5m/experiments/results/summarize.py
```

- [checkpoints.csv](checkpoints.csv) contains all 13 paired measurements at 20,000-step intervals. `tokens` counts non-padding positions including special tokens. `val_mlm` is loss and `val_mlm_acc` is a fraction. The remaining columns are percentages or F1 points. Suffixes `_1` and `_2` identify the two fine-tuning seeds. `new_em` precedes adaptation. `em`, `f1`, `precision` and `recall` follow it.
- [fields.csv](fields.csv) contains all 25 field names at the last checkpoint. `gold` and `train` count spans. `seen` counts validation occurrences whose normalized word sequence appears under the same field in the corresponding SNIPS draw. `f1` is the post-adaptation span score.
- The script checks measurement spacing, token ordering, score ranges, consistency with a 700-request denominator and field support. It averages the rounded probe scores with equal weight per seed and checkpoint. The exploratory windows use steps 20k–80k and 200k–260k. Changes are computed before display rounding.

These files contain aggregate scores only. The encoder, individual predictions and original requests are outside this snapshot.
