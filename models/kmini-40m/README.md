---
license: mit
language:
- en
library_name: pytorch
tags:
- function-calling
- tool-use
- structured-output
- cpu
- safetensors
- english
datasets:
- HuggingFaceFW/fineweb-edu
- HuggingFaceFW/fineweb
- allenai/c4
- AmazonScience/massive
- Agent-Ark/Toucan-1.5M
- Team-ACE/ToolACE
- glaiveai/glaive-function-calling-v2
- nvidia/Nemotron-SFT-Agentic-v2
- nvidia/Nemotron-SFT-Agentic-v4
- AgenticResourceDiscovery/verified-mcp-tools
---
![KMINI 40M. One JSON proposal from a catalog of functions.](banner.png)

# KMINI 40M

[Download ZIP](https://github.com/Arkazzae/KMINI/releases/download/kmini-40m-v0.1.0/KMINI-40M-v0.1.0.zip) · [Hugging Face](https://huggingface.co/Arkazzae/KMINI-40M) · [GitHub](https://github.com/Arkazzae/KMINI/tree/main/models/kmini-40m) · [Paper](https://github.com/Arkazzae/KMINI/blob/main/models/kmini-40m/paper/KMINI-40M.pdf) · [Reproduce the scores](https://github.com/Arkazzae/KMINI/tree/main/models/kmini-40m/benchmark)

**Turn an English request into a JSON function call on your CPU.** Supply your app’s function definitions with each request. KMINI picks a function and fills in its arguments, or returns `null`. The model runs offline with 160 MB of weights.

[Run it locally](#run-it) · [Use your own functions](USAGE.md) · [Compare CPU models](https://github.com/Arkazzae/KMINI/tree/main/comparisons/tools) · [KMINI collection](https://huggingface.co/collections/Arkazzae/kmini-6b353faa421cdd0b89d0387b)

## One request, two APIs

We asked for a fare estimate twice. Between requests, we changed the name and argument structure of one function in the eight-function catalog. The same model produced both calls.

![How much would a van from Paddington to Heathrow cost? The first catalog gives estimate_fare with trip.origin, trip.destination and vehicle. The second gives get_ride_quote with pickup, destination and vehicle.](catalogs.png)

[Run the example](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/catalog_demo.py) · [Copy the JSON](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/catalog_demo.json)

## Choosing the right function on BFCL Live

KMINI 40M returned **92 more correct calls** than the full [Needle 3](https://huggingface.co/Cactus-Compute/needle3) (121M) on the [BFCL Live](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html) single-call subset. KMINI matched the function and arguments on 494 of 1,311 requests (37.7%), compared with 402 (30.7%) for Needle 3.

**90 of those 92 extra matches came from requests with multiple functions to choose from.** On those 1,053 requests, KMINI matched 392 calls and Needle 3 matched 302. With only one function available, the counts were 102 and 100.

![Complete calls and correct abstentions on CPU, comparing KMINI 40M with Needle 2 and the 6-layer, 7-layer and full versions of Needle 3.](compact.png)

Across the broader BFCL v3 subset, KMINI returned **940 complete calls** covering [473 distinct function names](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/data/names.csv). Against [Needle 2](https://huggingface.co/Cactus-Compute/needle2) (45M), that is **83 more correct calls**. KMINI also made **198 more correct abstentions**. The full Needle 3 led on abstentions, and both Needle 2 and the full Needle 3 led on Mobile Actions.

We ran the CPU comparison on public inputs with a local scorer. The 33M and 50M rows are the closest exports of the same Needle 3 checkpoint on either side of 40M. These results cover selected tasks and have no official leaderboard rank.

[Exact counts and code](https://github.com/Arkazzae/KMINI/tree/main/comparisons/tools) · [Paired outcomes](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/data/paired.csv) · [Checks and limitations](https://github.com/Arkazzae/KMINI/tree/main/comparisons/tools#protocol-and-limits)

## Google Mobile Actions, from 40M to 1.35B

KMINI matched **361 of 640 calls** (56.4%). Salesforce xLAM-1b-fc-r, the largest model in the comparison, got **401** (62.7%). KMINI finished 6.25 percentage points behind xLAM with **97% fewer parameters**.

![Full-call accuracy against parameter count for nine models on 640 Google Mobile Actions requests. The table below lists every result.](accuracy-by-size.png)

**KMINI matched [115 calls that xLAM missed](benchmark/paired.csv)**. xLAM got 155 right that KMINI missed. Both matched 246 calls and missed 124.

Against Hammer 2.1 (494M), KMINI matched 86 more Mobile Actions calls (361 vs. 275). Hammer led on the broader BFCL call test (1,249 vs. 940).

## BFCL Live against larger models

KMINI correctly abstained on **655 of 882 requests** where none of the tools applied. That is 89 more than xLAM. On the 1,311 requests requiring a call, xLAM led with 747 complete matches to KMINI’s 494.

![BFCL Live comparison of complete calls and correct abstentions. Percentages use different denominators.](bfcl-live.png)

### Results for KMINI and eight larger models

These nine systems used the same requests, starting tool catalogs and local scoring rules as the CPU comparison. A call needs the right function **and** all its arguments. Parse errors and rejected inputs count as misses, including on no-call tasks. Live is a subset of the BFCL v3 rows. Percentages below use separate denominators.

| Model | Size | Mobile calls | BFCL calls | BFCL abstain | Live calls | Live abstain |
|---|---:|---:|---:|---:|---:|---:|
| **KMINI 40M** | **40M** | **56.4%** | **45.6%** | **74.1%** | **37.7%** | **74.3%** |
| [SmolLM2 xLAM](https://huggingface.co/Chloemp/smollm2-135m-xlam-fullft/tree/050f71474648a88c470640c1b820aff9b8aa6113) | 135M | 0.5% | 18.9% | 0.2% | 9.4% | 0.2% |
| [LFM2.5 230M](https://huggingface.co/LiquidAI/LFM2.5-230M/tree/40cb2ad3b3044d5a41eee083a6103c8b523afa45) | 230M | 66.4% | 61.6% | 77.6% | 48.3% | 78.8% |
| [Granite 4.0](https://huggingface.co/ibm-granite/granite-4.0-350m/tree/bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2) | 352M | 64.7% | 59.0% | 69.1% | 49.9% | 63.2% |
| [LFM2.5 350M](https://huggingface.co/LiquidAI/LFM2.5-350M/tree/9921cd4d82c0e3986887aa4b376f9446729ef8a3) | 354M | 71.6% | 63.6% | 75.7% | 51.5% | 76.4% |
| [Hammer 2.1](https://huggingface.co/MadeAgents/Hammer2.1-0.5b/tree/a8e95a3b1d250b96f76080125f37e022ebcfc0da) | 494M | 43.0% | 60.6% | 72.9% | 49.1% | 71.5% |
| [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | 494M | 68.9% | 52.8% | 66.0% | 38.8% | 68.3% |
| [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | 596M | 68.9% | 61.0% | 83.0% | 48.8% | 81.4% |
| [xLAM-1b-fc-r](https://huggingface.co/Salesforce/xLAM-1b-fc-r/tree/20e8e2d0d15a9a26b179ec5bba0c51521a4664a4) | 1.35B | 62.7% | 68.3% | 65.3% | 57.0% | 64.2% |
| Requests | | 640 | 2,061 | 1,122 | 1,311 | 882 |

**How to read the comparison.** [BFCL Live](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html) includes user contributions. The table also covers a broader [BFCL v3 subset](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda) and the single-call portion of [Google Mobile Actions](https://huggingface.co/datasets/google/mobile-actions/tree/e920309bc2acbc2e99a5e3201cf37df2b9fd9151). For execution tasks, the scorer compares arguments without running the function. Mobile Actions excludes 321 multi-call requests. No model received the developer message with the clock. The local BFCL results have no official leaderboard rank.

Each system uses its own input format and parser. KMINI uses FP32 weights on CPU. The eight larger systems in this table use greedy decoding in BF16 on GPU. The SmolLM2 row is a community fine-tune with frequent output-format failures. Parameter counts do not measure speed or memory. We used these datasets during development. Training overlap cannot be ruled out.

[Exact counts](benchmark/scores.csv) · [Paired outcomes](benchmark/paired.csv) · [Model revisions and per-request flags](https://github.com/Arkazzae/KMINI/tree/main/models/kmini-40m/benchmark/data) · [Protocol and limitations](benchmark/README.md)

## Run it

Download the [complete ZIP](https://github.com/Arkazzae/KMINI/releases/download/kmini-40m-v0.1.0/KMINI-40M-v0.1.0.zip) and extract it, or use the Hugging Face CLI.

~~~sh
hf download Arkazzae/KMINI-40M --revision v0.1.0 --local-dir kmini-40m
cd kmini-40m
~~~

From the directory containing `console.py`, use Python 3.12. This release has a custom PyTorch runtime. The weights and tokenizer are bundled. Installation can require a network connection.

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -I -B console.py --raw --text "How much would a van from Paddington to Heathrow cost?"
~~~

For Python integration, use a dedicated interpreter with this directory on the import path.

~~~python
from kmini import engine_for, compare

model = engine_for()
result = compare(model, "Calculate the volume of a cylinder with radius 7.5 and height 31.")
print(result["proposal"])
# {'name': 'calculate_volume', 'arguments': {'radius': 7.5, 'height': 31}}
~~~

Pass your own list of function definitions to `engine_for(tools)`. The [usage guide](USAGE.md) covers catalog format, diagnostics, streaming, the single-call Python API and installation from a Git checkout.

## What ships

| Component | Release |
|---|---|
| Version | v0.1.0 research preview · build `v36.1_36101` |
| Fitted parameters | 39,996,333 neural parameters plus six fitted scalar coefficients |
| Encoder | One shared 27,534,720-parameter bidirectional Transformer, trained from scratch |
| Runtime | Python 3.12 and PyTorch on CPU, FP32 weights in 26 safetensors files |
| Inputs | English text and a dynamic tool catalog using a subset of JSON Schema |
| Output | At most one proposed function call with arguments |

The weight files total 160,097,164 bytes. Run `python3.12 -I -B inspect_weights.py` to verify the files and count the parameters. This check uses only the Python standard library.

The shared encoder reads text and schemas. A learned switch chooses a reader. The model considers different property orders, selects a candidate and can withhold it. A final classifier can revise an existing top-level Boolean. These steps reuse weights across multiple passes. See the [recipe, data credits and transformations](DATA.md) and the [research preprint](https://github.com/Arkazzae/KMINI/tree/main/models/kmini-40m/paper).

## Limitations

KMINI can select the wrong service, reverse a Boolean, invent an identifier or propose an action after a cancellation. A clean JSON object can still be wrong. Inspect the proposal and ask for confirmation before any external action. Check authorization, ranges and schema constraints independently.

The API accepts up to 1,024 request tokens, but some reader paths use at most 180. Long descriptions may be truncated. Unsupported constraints can cause an input error. A `skipped` filter status means the base proposal survived without a final check. Use the detailed interface to distinguish abstentions from errors. This preview targets single requests with known tool definitions. It does not support free-form conversation, speech recognition or multi-step execution.

On the full BFCL v3 subset the CPU package matched **940 of 2,061** requested calls. It correctly abstained on **831 of 1,122** no-call inputs and proposed an unwanted call on 211. Input validation rejected 93 positive and 80 negative requests. All 173 are included as misses.

## License and citation

The KMINI code, tokenizer and released weights use the [MIT license](LICENSE). [Data sources and comparison models](DATA.md) retain their own terms.

KMINI Project (2026). [*KMINI 40M. When Does Revising a Function Call Help?*](https://github.com/Arkazzae/KMINI/blob/main/models/kmini-40m/paper/KMINI-40M.pdf) Research preprint, revision 2. [LaTeX source and supporting data](https://github.com/Arkazzae/KMINI/releases/download/kmini-40m-v0.1.0/KMINI-40M-LaTeX-r2.zip). The paper documents the earlier research path. The tables above measure the public CPU package.
