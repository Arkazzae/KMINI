# How KMINI 40M was trained

KMINI Project · v36.1_36101 · 39,996,339 fitted parameters

The [MIT license](LICENSE) covers the KMINI code, tokenizer and released weights. “Research preview” describes the level of testing. The distribution contains inference files, small project-authored demonstrations and diagnostics, and aggregate training records. Upstream data, models and tools have their own terms. We do not distribute the training corpora, third-party model weights, user audio or raw benchmark requests.

## What was fitted

1. **Pretraining.** The project initialized the [27.5M encoder](https://github.com/Arkazzae/KMINI/tree/main/models/kmini-27.5m/training) from scratch. Masked language modeling used about 50.004 billion input tokens including repeated exposures. Each sequence contained up to 256 tokens. The model uses a 16,384-entry lowercase WordPiece vocabulary, 12 bidirectional blocks, six attention heads, width 384 and SwiGLU with hidden width 1,024.
2. **Reading requests and writing arguments.** Successive training stages taught intent selection, extraction, copying and typed argument construction. Later heads learned to select among candidate calls. Several stages use generated utterances, revised examples, negatives and earlier model outputs. The final package shares a single encoder across these paths. It can read a request more than once.
3. **Choosing a reading.** The v33 pool contained 5,707 examples. The system compares three property orders. Reader J34001 then trained for three epochs on 36,807 examples from v34. The v35 filter saw 12,521 training examples. Its training, calibration and evaluation sets were grouped by shared function names, descriptions and request patterns. The released filter uses threshold 0.014.
4. **Choosing the reader.** The final 865-parameter switch uses 22 features of the request and catalog. From 3,975 training requests with one function each, the two readers differed in correctness on 2,558. Only these disagreements contributed to class-balanced binary cross-entropy. Seed 36001, AdamW, learning rate 0.004, weight decay 0.02, batch size 128, 80 epochs, gradient norm limit 1. At inference a score of at least 0.65 can redirect a specialized reading to the general reader on up to 16 shortlisted functions.
5. **Revisiting Booleans.** The 27,760-parameter classifier reads overlapping five-token neighborhoods over frozen representations and word embeddings. The 38,035 field labels came from 9,000 paired contrasts, 2,035 historical training fields and 6,000 three-way contrasts. The three classes are false, true and unspecified. Seed 36101, cross-entropy, AdamW with betas 0.9 and 0.98, weight decay 0.02, batch size 224, 12 epochs, gradient norm limit 1. The epoch learning rate is `0.002 × (0.15 + 0.85 × (1 + cos(π × epoch / 12)) / 2)`, starting at epoch zero. A confident binary prediction can change an existing top-level Boolean after filtering. The threshold is 0.90. This stage cannot fill in a missing field.

The total comprises 39,996,333 neural parameters and six fitted scalars. The [runtime configuration](trial/config.json) fixes the operating points. [Training counts](training-counts.json) records row counts, source groupings and SHA-256 digests of selected intermediate archives. Several archives reuse or transform earlier rows. Adding their counts would overstate the number of unique examples. The records cover selected stages. An exact from-scratch reconstruction would require historical data snapshots, intermediate checkpoints and filtering decisions outside this release.

## Sources and transformations

The names below identify upstream pools represented in the project pipeline. They do not indicate endorsement. Licenses are listed as declared upstream. Data from a collection can include material governed by additional terms.

### Text pretraining

| Source | Use | Credit and terms |
|---|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 50% target share, sampled educational English passages | Hugging Face FineWeb team, [ODC-BY](https://opendatacommons.org/licenses/by/1-0/) |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) | 49.5% target share, sampled general English passages | Hugging Face FineWeb team, ODC-BY |
| [GooAQ](https://github.com/allenai/gooaq) and [C4](https://huggingface.co/datasets/allenai/c4) | Short-text pool, 0.5% combined target share | Allen Institute for AI, [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) for GooAQ and ODC-BY for C4 |

FineWeb pools used the 10BT samples. Passages were filtered, segmented and tokenized. The tokenizer had its own sampling mix. Web collection terms do not replace rights in individual documents.

### Requests and schemas

- English utterances and annotations were filtered and converted to intent and slot examples. Sources include [PRESTO](https://github.com/google-research-datasets/presto) from Google Research, [HWU64](https://github.com/xliuhw/NLU-Evaluation-Data) from Liu et al., [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) from Amazon and [SLURP](https://github.com/pswietojanski/slurp) by Bastianelli, Vanzo, Swietojanski and Rieser (2020). The project used text and labels under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It did not train a speech recognizer here.
- API catalogs used transformed descriptions, parameter types and project-generated requests and arguments. Upstream schemas came from [Google API discovery documents](https://github.com/googleapis/google-api-python-client/tree/66adda091c795bee356fa5289e3093226c92ad7d) (Google, Apache 2.0), [GitHub REST API descriptions](https://github.com/github/rest-api-description/tree/969698b2f8d0d511d3ed208a3868d0772d4f5df6) (© 2020 GitHub, MIT) and [Stripe OpenAPI](https://github.com/stripe/openapi/tree/2b75040c793dde22a3382eed6054a4bdbcf6e028) (© 2011– Stripe, Inc., MIT).
- The [verified MCP tools](https://huggingface.co/datasets/AgenticResourceDiscovery/verified-mcp-tools) catalog supplied names, descriptions and schemas. Credit to the **Neuronto Agentic Resource Discovery (ARD) Index**, [neuronto.com](https://neuronto.com), CC BY 4.0. We selected and transformed cards and generated arguments without contacting the described endpoints.

### Function-calling examples

- Earlier stages filtered, reformatted and combined examples from [Agent-Ark Toucan-1.5M](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M), [Team-ACE ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) and [Glaive function calling v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2). The dataset cards list Apache 2.0. Some data is model-generated.
- NVIDIA's [Nemotron SFT Agentic v2](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2/tree/7c804833427f633ccd53b582dbf02525fd680f78) supplied additional examples. Its source collections have mixed terms, including CC BY 4.0, Apache 2.0 and MIT. Consult the pinned card for component credits.
- NVIDIA's [Nemotron SFT Agentic v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4/tree/18b60c5a9925a85b6c45a6b6ca53e57a18701a51) supplied filtered tool-calling conversations, including 32,875 rows in the v18.1 archive. Its card identifies [OpenMDW 1.1](https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1) and credits [NVIDIA Nemotron Personas USA](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA), CC BY 4.0. Three v18.1 archive rows came from [stindardlogic/tool-calling-english-100k](https://huggingface.co/datasets/stindardlogic/tool-calling-english-100k/tree/8f0d887922fff1bd491b5d09fed67eb9c2039f35), Apache 2.0.
- KMINI Project also constructed synthetic catalogs, counterexamples, spelling and value changes, paraphrases, argument revisions, withdrawals and paired Boolean requests. Some are deliberately narrow stress tests. See the [preprint](https://github.com/Arkazzae/KMINI/blob/main/models/kmini-40m/paper/KMINI-40M.pdf) for development measurements and failures.

## Evaluation boundaries

The release comparison uses [BFCL v3](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda) from the Berkeley Function Calling Leaderboard team and the evaluation split of [Mobile Actions](https://huggingface.co/datasets/google/mobile-actions/tree/e920309bc2acbc2e99a5e3201cf37df2b9fd9151) from Google, CC BY 4.0 for Mobile Actions. Inputs were converted to a common request and catalog representation. The [replay scripts](https://github.com/Arkazzae/KMINI/tree/main/models/kmini-40m/benchmark) obtain the data from the original publishers.

These are external benchmarks scored by KMINI Project. They were used repeatedly during development. We screened selected project pools for overlaps. We cannot exclude contamination of earlier archives, web pretraining or other models. The results are development evidence, with no claim of an untouched test set, third-party certification or official leaderboard placement.
