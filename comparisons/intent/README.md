# KMINI 2.4M on HINT3

[Scores by chatbot](hint3.csv) · [Per-query outcomes](hint3.json) · [Evaluation script](hint3.py) · [KMINI 2.4M](../../models/kmini-2.4m/)

How often does the released INT8 model pick the right intent if the correct label is available? We used 1,021 in-scope customer requests from [HINT3 v2](https://github.com/hellohaptik/HINT3/tree/99965c892ea9a6801a87083d3861b0b04c91a4e7/dataset/v2/test). We scored the first choice even when the selector would have declined the menu.

![Correct choices on three HINT3 chatbots, including all 1,021 requests combined.](hint3.png)

KMINI and all-MiniLM-L6-v2 finished two requests apart. MiniLM led on CureKart and PowerPlay11. KMINI led on SOFMattress. The overall difference is too small to establish a reliable advantage.

| Model | Parameters | CureKart / 459 | PowerPlay11 / 309 | SOFMattress / 253 | Total / 1,021 |
|---|---:|---:|---:|---:|---:|
| [KMINI 2.4M INT8](https://huggingface.co/Arkazzae/KMINI-2.4M) | 2.40M | 246 | 151 | 119 | **516 · 50.54%** |
| [Potion Base 2M](https://huggingface.co/minishlab/potion-base-2M) | 1.89M | 199 | 128 | 90 | 417 · 40.84% |
| [Potion Base 8M](https://huggingface.co/minishlab/potion-base-8M) | 7.56M | 236 | 150 | 107 | 493 · 48.29% |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 22.71M | 252 | 152 | 110 | 514 · 50.34% |
| [Static Retrieval MRL](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1) | 31.25M | 195 | 146 | 96 | 437 · 42.80% |

## Protocol

* Each chatbot gets a menu of all distinct labels in its in-scope test rows. CureKart and SOFMattress have 20 labels each. PowerPlay11 has 55. We split camel case and underscores, lowercase the labels and sort by the resulting text. No example utterances or hand-written intent descriptions accompany them.
* KMINI scores the whole menu. The embedding baselines choose the highest cosine similarity between each query and the label texts. The models have different training objectives. In particular, Static Retrieval MRL is a retrieval encoder and KMINI was trained to select actions.
* We used the shipped `kmini1.bin` with the C desktop runner. A temporary copy changes only `KM_MAX_OPTIONS` from 32 to 55 for the larger menu. We verified identical predictions from both builds on the two smaller menus. Nine embedded line breaks became spaces for the line-based interface. One CureKart input failed validation and counts as a miss.
* The overall percentage pools all requests. In [the outcome file](hint3.json), `1` is correct, `0` is incorrect and `E` is an error. Each string follows filtered CSV order. The [paper](../../paper/KMINI.pdf) reports a separate mean across three training runs evaluated in Python.
* This forced-choice test differs from the original [HINT3 study](https://aclanthology.org/2020.insights-1.16/). It gives every system the test label inventory and excludes out-of-scope queries. It measures neither abstention nor board latency. Training overlap for other models is unknown.

### Smaller static embeddings

We also kept the first 64 and 128 dimensions of the same Static Retrieval MRL vectors before normalization, following the [January 2025 release description](https://huggingface.co/blog/static-embeddings). The source model is a single 30,522 × 1,024 table. Our run loaded the full checkpoint. The column counts below describe the subset needed for those dimensions.

| Dimensions | Table entries used | Correct / 1,021 |
|---:|---:|---:|
| 64 | 1,953,408 | 381 · 37.32% |
| 128 | 3,906,816 | 394 · 38.59% |
| 1,024 | 31,254,528 | 437 · 42.80% |

## Reproduce the results

Use Python 3.12 and a C compiler from this directory. The script downloads the three public test files, checks their SHA-256 digests and uses pinned model revisions. The measurements used macOS on Apple silicon. Library or compiler changes can affect ties.

~~~sh
python3.12 -m venv /tmp/kmini-hint3-env
/tmp/kmini-hint3-env/bin/python -m pip install -r requirements.txt
/tmp/kmini-hint3-env/bin/python -I -B hint3.py
~~~

With no arguments, the script compares both result files byte for byte. Pass `--out /path/to/empty-directory` to save a fresh run. The [chart script](../figures.js) uses the per-query outcomes.
