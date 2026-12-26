# Training KMINI 27.5M

The full run trains an encoder from random weights to predict masked tokens. This portable implementation shares the encoder, masking rule, optimizer and schedule with the research run. It reads local data supplied by the caller. The training corpus, exclusion lists, model weights and evaluations stay outside Git.

Run commands from `models/kmini-27.5m/` in a Python 3.12 environment. Install [requirements.txt](requirements.txt) with a PyTorch build for your hardware. The full configuration uses BF16 on a GPU. The [small offline example](../README.md#getting-started) is the fastest way to test the pipeline.

## 1. Prepare text

| Source | Share of training tokens | Local input |
|---|---:|---|
| FineWeb-Edu | 50% | `data/fwedu/*.parquet` |
| FineWeb | 49.5% | `data/fw/*.parquet` |
| Short text from GooAQ and English C4 | 0.5% | `data/short.txt` |

The run used the 10BT samples of both web collections and about 4.5 million short texts. Parquet inputs need a `text` column. Plain text files with one document per line also work. To prepare the short-text pool, see the [2.4M corpus builder](../../kmini-2.4m/training/corpus.py) and its [recipe](../../kmini-2.4m/training/README.md#1-distil-english-embeddings).

Collect the texts to keep out of pretraining in `data/held-out.txt`, one per line. Include all SNIPS requests, non-training MASSIVE examples, the PRESTO test set and other held-out evaluation texts. Repeat `--exclude` with the same files at both steps to add more text or JSONL files with a `text` field. Exclusion compares normalized passages and sentence pieces. Paraphrases can still pass this check.

```sh
python -m pip install 'pyarrow>=16'
python training/passages.py --fwedu data/fwedu/*.parquet --fw data/fw/*.parquet \
  --short data/short.txt --exclude data/held-out.txt --out build/passages
python training/tokenizer.py --passages build/passages --out build/tokenizer
python training/stream.py --passages build/passages --tokenizer build/tokenizer/tokenizer.json \
  --exclude data/held-out.txt --budget 51500000000 --out build/stream
```

[passages.py](passages.py) groups English sentences into passages of up to 192 words. It accepts short texts from three words. [tokenizer.py](tokenizer.py) samples up to three million lines with a target mix of 45% educational, 35% general web and 20% short text. It skips the first 50,000 lines of each shard. Use large enough shards to supply a 16,384-entry vocabulary.

[stream.py](stream.py) reserves the first 20,000 lines of the first file of each source for validation and keeps normalized copies of selected validation passages out of training. It creates 24 validation batches. Training batches group similar lengths, shuffle within chunks and repeat the sources as necessary. A segment holds up to 20,000 batches. Allow space for both passages and the expanded stream. A 51.5B-token stream leaves a margin for the 50B-token run.

Use a new passage directory for changed inputs. For an interrupted stream build, move the unfinished `seg-*.part` directory aside and repeat the same command with unchanged inputs. The builder replays ordering and skips complete segments. Wait for the stream's `DONE` file before training.

## 2. Train the encoder

```sh
python training/pretrain.py --stream build/stream --tokenizer build/tokenizer/tokenizer.json \
  --out build/run --device cuda --tokens 50000000000 --seed 1 --workers 4 \
  --accum 4 --lr 0.001 --warmup 0.01 --decay 0.2 --mask-rate 0.30 --mask-late 0.15 \
  --log-every 100 --measure-every 2000 --save-every 500 --keep-every 20000
```

| Setting | Value |
|---|---|
| Batch | Up to 32,768 padded positions, four batches per optimizer step |
| Objective | Cross-entropy at masked positions, embeddings tied to output weights |
| Masking | Replace 30% of eligible tokens with `[MASK]`, then 15% for the last fifth of training |
| AdamW | Betas 0.9 and 0.98, epsilon 1e-6, weight decay 0.01 on matrices except the embedding table |
| Gradient norm | Clip at 1.0, log the norm measured before clipping |
| Learning rate | Linear warm-up for 1%, constant at 0.001 until 80%, then linear decay toward zero |

[pretrain.py](pretrain.py) estimates the step count from the first segment. The research run planned 391,140 steps. Another corpus or tokenizer can change that number. The log counts input tokens excluding padding, including special tokens. Validation keeps fixed masks at the original rate.

The encoder has 27,534,720 parameters. [model.py](model.py) keeps the pretraining heads in a separate file for checkpoint compatibility. The two optional teacher projections are unused by this recipe.

## 3. Resume and evaluate

`state.pt` is replaced after a completed save. Run the same command to resume. To stop at a planned boundary, add `--stop-at 500` for the first invocation and omit it on the next. The recovery file contains the optimizer, weights, step, token count and settings. Do not mix output directories from different runs.

The output includes `about.json`, `log.jsonl`, a recovery file and encoder directories such as `step-0020000/`. The final encoder is in `final/`. To load it from the model directory, run

```sh
python - <<'PY'
from training.model import load_encoder
import torch

encoder, tokenizer = load_encoder("build/run/final")
ids = torch.tensor([tokenizer.encode("Book a table for six in London").ids])
with torch.no_grad():
    print(encoder.eval()(ids, ids != 0).shape)
PY
```

Follow the [extraction protocol](../experiments/) to measure the saved encoder. Corpus snapshots, exclusion lists, tokenizer training and shard ordering can change the weights. This recipe describes the settings and provides a runnable implementation without claiming a byte-identical reproduction.
