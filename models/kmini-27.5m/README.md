# KMINI 27.5M

[Preliminary results](experiments/results/) · [Checkpoint scores](experiments/results/checkpoints.csv) · [How to read the metrics](../../docs/evaluation.md)

KMINI 27.5M is a bidirectional English encoder. It maps each token to a 384-dimensional vector. The first experiment asks whether a small model can find a value in a request when given a short description of the field.

For example, given `Book a table for six in London` and the description `number of people`, the target is `six`. For `city`, it is `London`. For `restaurant name`, the correct answer is empty.

**Status** · Pretraining is complete. [KMINI 40M](../kmini-40m/) includes this encoder. This folder documents pretraining and the interim extraction experiments. There is no separate 27.5M release.

| Component | Configuration |
|---|---|
| Encoder | 27,534,720 parameters including the embedding table |
| Attention | 12 layers, 6 heads, width 384, bidirectional attention with rotary positions |
| Feed-forward | SwiGLU, hidden width 1,024 |
| Normalization | RMSNorm before each sublayer and at the output |
| Text | Lowercase WordPiece with 16,384 entries and separate digits |
| Pretraining | Masked language modeling, 256 tokens per sequence, target of 50 billion input tokens |

## Interim extraction results

The 26 December 2026 snapshot covers 13 checkpoints through step 260,000 (33.24 billion tokens). At this step, two seeds scored 48.4% and 45.4% sentence exact match after adaptation on 350 examples. Mean span F1 was 71.05. These scores use 700 SNIPS validation requests with the correct intent supplied. See the [experiment results](experiments/results/) for the full curve and limitations.

## Getting started

Run from `models/kmini-27.5m/` using Python 3.12. The following example makes a small vocabulary and a two-layer model on the CPU. It writes an encoder, its tokenizer and the recovery state to a fresh directory. It requires no network after installation.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r training/requirements.txt
python training/example.py --out build/example
python training/test_training.py
python experiments/test_probe.py
```

- [Training recipe](training/) covers preparing the corpus, running the full model and resuming it.
- [Extraction experiments](experiments/) document the reference measurement and a separate development comparison.
- [KMINI 2.4M](../kmini-2.4m/) includes the released menu selector and ESP8266 runtime.
