# How to read the KMINI evaluations

The [KMINI 2.4M preprint](../paper/KMINI.pdf) covers action selection from a menu. The separate [27.5M experiment](../models/kmini-27.5m/experiments/results/) supplies a field description selected using the known intent. Neither result measures the success rate of an end-to-end voice assistant.

## 2.4M decision accuracy

For a menu with a correct option, count a success only if `act == 1` and `best` is that option. For a menu without a correct option, count a success when `act == 0`. Keep the two denominators separate when choosing an operating threshold. Predicting a wrong option when a right one exists and acting when no option fits are different failures.

| Evaluation | Menus | Model | Correct decisions |
|---|---:|---|---:|
| Open comparison | 16,114 | Mean of three runs before INT8 export | 87.4% |
| Sealed core | 16,218 | Mean of three INT8 runs | 87.73% |
| Sealed core | 16,218 | Released INT8 file, seed 3 | 87.53% |

The sealed core excludes 978 additional out-of-scope requests. Do not infer the quantization effect from the difference between the two splits. The [training recipe](../models/kmini-2.4m/training/#export-and-check) describes a like-for-like export check. The small public example is useful for checking the pipeline on a new machine.

## 27.5M extraction scores

A checkpoint is a saved encoder. Each probe loads a copy, trains a new head and updates that copy. The pretraining process continues with its own parameters.

| Log key | Read it as |
|---|---|
| `val_mlm` | Average masked-token cross-entropy over 24 fixed validation batches. Lower is better. |
| `val_mlm_acc` | Fraction of masked positions predicted correctly, averaged over validation batches. |
| `known` | MASSIVE test after 1,500 supervised updates on MASSIVE and PRESTO. |
| `new` | SNIPS validation after those updates, before SNIPS adaptation. |
| `tuned350` | The same validation set after 375 more updates with 350 sampled SNIPS training rows and both previous sources. |
| `whole_json` | Percentage of requests whose complete set of **selected** fields matches exactly, including absent fields. |
| `f1` | Micro F1 of exact word spans within a request and field. Both boundaries must match. |
| `slots` | Per-field span F1. A rare field may change sharply after a single correction. |

### A worked example

For `book a table for six in london` the positions are `book=0`, `a=1`, `table=2`, `for=3`, `six=4`, `in=5`, `london=6`. The following example illustrates two gold values and one absent field. Assume all remaining fields are empty on both sides.

| Field | Gold | Prediction |
|---|---|---|
| Party size | `[4,5)` | `[4,5)` |
| City | `[6,7)` | Empty |
| Restaurant name | Empty | Empty |

The half-open interval `[4,5)` contains only word 4. With one correct span, one missed span and no extra spans, precision is 100%, recall is 50% and F1 is 66.7%. The request scores zero for exact match. Predicting `[5,7)` for the city would add one false positive while still missing the gold city. That would give 50% F1 and leave exact match at zero.

The reference test has 700 requests, 3,300 request–field pairs and 1,237 gold values after schema filtering. An always-empty response is exact on 37 requests (5.3%). There are no points for JSON formatting, choosing a tool or executing it. See the [schema and scorer](../models/kmini-27.5m/experiments/reference.py).

### Compare checkpoints without changing the question

1. Use [the reference procedure](../models/kmini-27.5m/experiments/#reference-measurement) for the historical curve. Preserve source order, field descriptions and seeds. Each seed changes the sample of 350, initialization and update order.
2. Keep the 700 original validation requests separate when choosing changes. The [controlled comparison](../models/kmini-27.5m/experiments/#controlled-comparison) reserves a different 700 requests from training. Use the same development split across all its trials.
3. Start with the paired `base` and `more` results to measure the effect of 350 versus 1,400 examples at fixed updates. Compare `slow` and `frozen` to `base` separately. Report both the gains and losses by sentence in `paired.csv`. Check `fields.csv` before attributing errors to a particular field.
4. Record the encoder step, tokenizer, data revision, split, random seeds and per-seed precision, recall, F1 and exact match. Save predictions locally for error analysis.

The [snapshot](../models/kmini-27.5m/experiments/results/checkpoints.csv) ends at 260,000 pretraining updates, before the scheduled decay. It contains aggregate scores, so it cannot identify individual mistakes. To inspect the window averages without model weights, run `python3 models/kmini-27.5m/experiments/results/summarize.py` from the repository root.
