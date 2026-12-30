# Technical appendix for the original KMINI 40M evaluation

The [ten-system comparison](https://github.com/Arkazzae/KMINI/tree/main/comparisons/tools) covers BFCL and the 640 single-call requests in Google Mobile Actions. This directory also preserves the original single-call runs without a clock.

## Google Mobile Actions appendix

Of the 961 evaluation requests, 320 need two calls and one needs three. KMINI returns at most one call, so it completed **0 of 321** multi-call requests. Across the full split it matched **361 of 961 (37.57%)** without the clock and **314 of 961 (32.67%)** with it. The clock adds the date, time and weekday supplied by each example.

![Ten systems on 640 single-call requests, 321 multi-call requests and all 961 requests, with and without the supplied clock.](../mobile-clock.png)

[Full table, scoring rules and order checks](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/APPENDIX.md#google-mobile-actions) · [Reproduction steps](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/REPRODUCE.md#reproduce-the-clock-study)

## Original evaluation

[Model card](../README.md) · [Scores](scores.csv) · [Paired counts](paired.csv) · [Pinned inputs](datasets.json) · [Per-example flags](data/) · [Chart code](figures/)

KMINI Project ran nine models on the same public requests and starting tool lists. The comparison measures each complete system, including its input validator, prompt format and response parser. The task is to propose a single complete call or to abstain. No external tool was executed.

## Check the numbers without models or network access

Use Python 3.12 from this directory. The standard library is sufficient.

~~~sh
python3.12 -I -B test_scoring.py
python3.12 -I -B suite.py --audit
~~~

The audit checks the tables against the recorded outcomes. It cannot verify the original predictions by itself. Each file in [data](data/) records a model revision, parameter count and SHA-256 digests. The `ok` string has one digit per request in source order. The `status` string uses C for a proposed call, A for a clean abstention and E for an error, including a rejected schema or extra calls. [index.json](data/index.json) identifies the category at each position. The paired table counts both correct, only KMINI correct, only the other system correct and neither correct. Correlated requests make these descriptive counts.

## Reconstruct the public inputs

~~~sh
mkdir -p ../replay
python3.12 -I -B suite.py --fetch --prepare ../replay/inputs.json
~~~

This downloads the pinned files to a local cache, verifies their hashes, creates the unlabeled requests and checks the resulting arrays against their published digests. The source order of tool properties is preserved. The input digest uses UTF-8 compact JSON with sorted object keys. For generative models, an additional digest checks the exact token IDs after formatting. Use a fresh output filename on each run. Keep downloaded data and predictions local.

### What gets scored

| Dataset and split | Requests | Condition for success |
|---|---:|---|
| BFCL v3, single call | 2,061 | Correct function name and accepted arguments |
| BFCL v3, no call | 1,122 | A clean reply with no function call |
| BFCL Live, single call | 1,311 | Subset of the 2,061 positive requests |
| BFCL Live, no call | 882 | Subset of the 1,122 negatives |
| Google Mobile Actions, single call | 640 | Equality of canonical JSON for the complete call |

**BFCL.** We use the [BFCL v3 snapshot](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda). The categories in order are `simple`, `multiple`, `exec_simple`, `exec_multiple`, `live_simple`, `live_multiple`, `irrelevance` and `live_irrelevance`. “Multiple” requires picking one function from several available options. The [Live categories](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html) use user contributions. All scripts and languages in these files are retained. The charts do not sum overlapping subsets.

The local [scorer](scorer.py) checks required and unexpected keys, allowed values and types. It normalizes case, spaces and selected punctuation in BFCL strings. Some references allow alternative values or omitted keys. The 150 `exec` rows use comparisons to parsed literal arguments. No functions are run. These rows use Python value equality, which can equate a Boolean and a number. The other BFCL rows distinguish those types. Parallel calls, multi-turn interactions, execution success and agent tasks are outside the comparison. These numbers cannot be entered into the official BFCL ranking.

**Mobile Actions.** We use Google's [pinned evaluation split](https://huggingface.co/datasets/google/mobile-actions/tree/e920309bc2acbc2e99a5e3201cf37df2b9fd9151), taking the user utterance and function list. Every system sees these inputs without the developer message or its date and time. Ground-truth null arguments are removed. A prediction must match the name and complete arguments, including array order, spelling and JSON value types. All 961 evaluation rows are processed. The 321 requiring more than one call have category `multi` and are outside the reported rates and paired counts. Their flag is zero by convention. This is a local single-call evaluation, distinct from other Mobile Actions protocols.

**Failures.** A wrong argument invalidates the entire call. Errors count as misses, including on no-call rows. No retries, answer repair, manual corrections or post-hoc schema substitutions were used. A clean abstention can include prose for a system trained to answer in prose. We do not grade the usefulness of that prose.

## Run the released KMINI model

Download the [full CPU bundle](https://github.com/Arkazzae/KMINI/releases/download/kmini-40m-v0.1.0/KMINI-40M-v0.1.0.zip) or populate the parent directory in a Git checkout. If using the ZIP, set MODEL to its extracted root. For Git, run the following commands from this directory.

~~~sh
python3.12 -I -B ../download_weights.py
MODEL=..
python3.12 -m venv ../replay/cpu
../replay/cpu/bin/python -m pip install --only-binary=:all: -r "$MODEL/requirements.txt"
../replay/cpu/bin/python -I -B predict.py --model "$MODEL" --input ../replay/inputs.json --workers 2 --threads 1 --out ../replay/kmini.json
python3.12 -I -B suite.py --score ../replay/kmini.json --compare kmini
~~~

This imports the verified release, calls `kmini.compare` once per row and scores its output. Only use a trusted model directory. Errors reported as `input_ValueError` are validation failures. The runner records errors without including the user's text. Unexpected exceptions stop the run.

We used ten single-threaded CPU workers on an AMD Ryzen 9 9900X, Linux, Python 3.12, PyTorch 2.14.1+rocm7.2, NumPy 2.5.5, tokenizers 0.23.3 and safetensors 0.8.0. GPU visibility was disabled. The release includes FP32 weights. The installation pins in requirements.txt were tested on Apple Silicon with PyTorch 2.16.0. Use the original build for the closest match to the Linux measurement. Different builds and hardware can change decisions near thresholds. Parallelism across independent examples changes throughput.

## Replay the other eight systems

Use a separate environment with the correct PyTorch distribution for the GPU. The recorded runs used an AMD Radeon AI Pro R9700 with PyTorch 2.14.1+rocm7.2 and Transformers 5.27.1. On a compatible machine with PyTorch installed, run the following commands.

~~~sh
python3.12 -m pip install 'transformers==5.27.1' huggingface_hub safetensors
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export USE_HUB_KERNELS=0 TORCHDYNAMO_DISABLE=1
python3.12 -I -B peers.py qwen --prompts-only --input ../replay/inputs.json
python3.12 -I -B peers.py qwen --input ../replay/inputs.json --out ../replay/qwen.json
python3.12 -I -B suite.py --score ../replay/qwen.json --compare qwen
~~~

Replace `qwen` with the ID of any model below. `--prompts-only` skips weights and works on CPU. The full command needs a compatible GPU. Both commands can read a pinned local snapshot with `--model <directory>`. Downloads use the original model publishers, and each model's own terms apply. Only safetensors weights are loaded. Remote repository code is disabled.

| ID | Publisher and checkpoint | Revision | Parameters |
|---|---|---|---:|
| `smol` | [Chloemp/smollm2-135m-xlam-fullft](https://huggingface.co/Chloemp/smollm2-135m-xlam-fullft/tree/050f71474648a88c470640c1b820aff9b8aa6113) | [`050f714746`](data/smol.json) | 134,515,008 |
| `lfm230` | [LiquidAI/LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M/tree/40cb2ad3b3044d5a41eee083a6103c8b523afa45) | [`40cb2ad3b3`](data/lfm230.json) | 229,693,184 |
| `granite` | [ibm-granite/granite-4.0-350m](https://huggingface.co/ibm-granite/granite-4.0-350m/tree/bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2) | [`bd8a149706`](data/granite.json) | 352,379,904 |
| `lfm350` | [LiquidAI/LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M/tree/9921cd4d82c0e3986887aa4b376f9446729ef8a3) | [`9921cd4d82`](data/lfm350.json) | 354,483,968 |
| `hammer` | [MadeAgents/Hammer2.1-0.5b](https://huggingface.co/MadeAgents/Hammer2.1-0.5b/tree/a8e95a3b1d250b96f76080125f37e022ebcfc0da) | [`a8e95a3b1d`](data/hammer.json) | 493,789,952 |
| `qwen25` | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | [`7ae557604a`](data/qwen25.json) | 494,032,768 |
| `qwen` | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | [`c1899de289`](data/qwen.json) | 596,049,920 |
| `xlam` | [Salesforce/xLAM-1b-fc-r](https://huggingface.co/Salesforce/xLAM-1b-fc-r/tree/20e8e2d0d15a9a26b179ec5bba0c51521a4664a4) | [`20e8e2d0d1`](data/xlam.json) | 1,346,471,936 |

Generation was greedy in BF16 with SDPA and left padding, up to 512 new tokens within the model's context. For batching, unfinished sequences continue with the full prefix after up to 96 and then 160 more tokens. Batch limits, padded-token budgets, context lengths, template files and revision IDs are in the result files. We recorded SHA-256 digests of the tokenized prompts, raw completion tuples and parsed proposals. We do not redistribute generations or the source requests. `--compare` reports differences in per-example correctness and exits with a nonzero code if any differ. Parsed-output hashes can differ even when correctness matches.

### Interface differences

- **Qwen3** uses its tool template with thinking disabled. **Qwen2.5** and **Granite** use their native function templates. The adapter parses JSON inside `<tool_call>` elements. Ordinary text with no apparent tool call counts as an abstention.
- **LFM2.5** uses its own template. The parser reads the Python-style list in the model's tool delimiters as syntax, accepts literal values and never evaluates generated code. Ordinary text without a tool call counts as abstention.
- **Hammer 2.1** uses its published Transformers template. The adapter accepts a call object or array in JSON or a restricted Python literal syntax, optionally inside one code fence. Empty lists indicate abstention. The parser accepts values only. It rejects duplicate keys, calls inside arguments and unsupported syntax.
- **SmolLM2 xLAM** is Chloemp's community fine-tune. **xLAM-1b-fc-r** uses task and format instructions extracted from Salesforce's pinned card. Both receive a simplified property map without the top-level required list. They must return a JSON array. For xLAM we also accept an object wrapping the array in `tool_calls`. An empty list indicates abstention. The very low SmolLM2 results include many malformed or truncated replies and apply only to this checkpoint and adapter.

**Hammer parser audit.** The first adapter expected JSON arrays. It classified 891 of 961 Mobile Actions generations as malformed. A separate formatting check with a lighting request produced Python-style dictionaries with single quotes. We changed the adapter after seeing the format failure, replayed both datasets and compared the raw generation hashes. Both raw generation hashes matched. Only the interpretation of the outputs changed. The [first adapter’s results](data/hammer-json-only.json) are included for transparency. That parser scored 113/2,061 on BFCL calls, 818/1,122 on no-call inputs and 16/640 on Mobile Actions. Use `peers.py hammer --strict-hammer` with the same input and output options to reproduce it. The tables use the native-format adapter. Neither parser alters argument values.

This comparison covers dynamic catalogs. A fixed phone-only specialist cannot be given the same arbitrary BFCL catalogs. The model set was chosen by the project and expanded after earlier results were available. It is not a representative sample of all small models. Prompting, schema conversion, precision and parsers differ. We make no speed, energy, memory or cost inference from parameter counts.

## Overlap and reuse

We compared the evaluation requests against [seven named training archives](data/overlap-selected.json) covering 114,684 rows and a [wider historical pool](data/overlap-all.json) of 50 distinct training files containing 2,437,191 rows. The wider pool includes the seven archives, reused examples, intermediate experiments and discarded variants. It is not a count of unique training examples seen by the final model.

We found zero verbatim and zero normalized request matches among the 3,823 scored rows. After replacing digit sequences with a placeholder, six BFCL call requests and four no-call requests matched historical patterns. Two of those matches were present in the seven named archives. We retained every row in the scores. The overlap counts are project-reported aggregates. The published file digests can identify snapshots for someone with access to the underlying data.

The original training texts are outside the release. [overlap.py](overlap.py) reads local training JSONL archives with a `text` field and the reconstructed inputs. It reports exact, normalized and digit-masked matches. The latter are approximate template matches. Normalization uses Unicode NFKC, case folding and alphanumeric token runs. The test only checks request strings. It cannot detect paraphrases, shared schemas, web-pretraining exposure or overlap in a third-party model. Repeated evaluation informed model development.

## Rebuild the graphics

With Node.js and npm installed, run `cd figures && npm ci --ignore-scripts && npm run build` from this directory. The plotting code calculates percentages from integer numerators and denominators in scores.csv. On the size plot, labels can move to avoid collisions. Point coordinates are fixed by parameter count and complete-call accuracy. The x-axis is logarithmic. Both percentage scales run from zero to 100. The banner is generated separately from geometric lettering and vector paths.
