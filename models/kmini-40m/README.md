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

[Download ZIP](https://github.com/Arkazzae/KMINI/releases/download/kmini-40m-v0.1.0/KMINI-40M-v0.1.0.zip) · [Hugging Face](https://huggingface.co/Arkazzae/KMINI-40M) · [GitHub](https://github.com/Arkazzae/KMINI/tree/main/models/kmini-40m) · [Paper](https://github.com/Arkazzae/KMINI/blob/main/models/kmini-40m/paper/KMINI-40M.pdf) · [Reproduce the scores](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/REPRODUCE.md)

**Give KMINI your app’s functions and an English request.** It proposes one JSON call with arguments or abstains. After setup, inference runs offline on a CPU. The 26 FP32 weight files take 160 MB on disk.

You can rename a function or change its arguments at runtime. The example below uses the same weights for two versions of an API. Review each proposal before acting on it.

[Run it locally](#run-it) · [Use your own functions](USAGE.md) · [Compare ten systems](https://github.com/Arkazzae/KMINI/tree/main/comparisons/tools) · [KMINI collection](https://huggingface.co/collections/Arkazzae/kmini-6b353faa421cdd0b89d0387b)

## One request, two APIs

We asked, “How much would a van from Paddington to Heathrow cost?” With the first catalog, KMINI put the route inside `trip`. With the second, it returned `pickup` and `destination` as top-level arguments. Only one of the eight function definitions changed.

![How much would a van from Paddington to Heathrow cost? The first catalog gives estimate_fare with trip.origin, trip.destination and vehicle. The second gives get_ride_quote with pickup, destination and vehicle.](catalogs.png)

[Run the example](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/catalog_demo.py) · [Copy the JSON](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/catalog_demo.json)

## Function calling on public datasets

**KMINI Project ran these local evaluations on public data used during development.** The BFCL results cover selected categories and carry no official rank. The Mobile Actions comparison covers every evaluation request. Training overlap is possible.

### BFCL Live on CPU

When a call was required, KMINI returned the right function and arguments **494 times in 1,311 requests**. When no function applied, it correctly abstained **655 times in 882 requests**. The other 227 no-call cases include 154 unwanted calls and 73 errors.

![BFCL Live on CPU. KMINI was correct on 1,149 of 2,193 requests, Needle 2 on 865 and the full Needle 3 on 1,179. The chart separates calls and abstentions.](live-balance.png)

KMINI proposed a call on 1,105 of the 1,311 requests that required one. Needle 3 proposed a call on 800. KMINI completed more requested calls, while Needle 3 avoided more unwanted calls and had the higher total. Each correct decision counts once. The result depends on the mix of requests.

### BFCL v3 across ten systems

The [Live categories](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html) are part of the [broader v3 selection](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda). Both totals include calls and abstentions. Errors count as misses.

| System | Size | Live calls | Live abstain | Live total | v3 calls | v3 abstain | v3 total |
|---|---:|---:|---:|---:|---:|---:|---:|
| KMINI 40M | 40M | 37.7% | 74.3% | 52.4% | 45.6% | 74.1% | 55.6% |
| Needle 2 | ~45M | 30.0% | 53.5% | 39.4% | 41.6% | 56.4% | 46.8% |
| Needle 3 | 121M | 30.7% | 88.1% | 53.8% | 42.8% | 85.5% | 57.8% |
| LFM2.5 230M | 230M | 48.3% | 78.8% | 60.6% | 61.6% | 77.6% | 67.2% |
| Granite 4.0 | 352M | 49.9% | 63.2% | 55.2% | 59.0% | 69.1% | 62.6% |
| LFM2.5 350M | 354M | 51.5% | 76.4% | 61.5% | 63.6% | 75.7% | 67.8% |
| Hammer 2.1 | 494M | 49.1% | 71.5% | 58.1% | 60.6% | 72.9% | 64.9% |
| Qwen2.5 0.5B | 494M | 38.8% | 68.3% | 50.7% | 52.8% | 66.0% | 57.4% |
| Qwen3 0.6B | 596M | 48.8% | 81.4% | 61.9% | 61.0% | 83.0% | 68.8% |
| xLAM-1b-fc-r | 1.35B | 57.0% | 64.2% | 59.9% | 68.3% | 65.3% | 67.3% |
| Requests | | 1,311 | 882 | 2,193 | 2,061 | 1,122 | 3,183 |

KMINI, Needle 2 and the full 20-layer Needle 3 ran on CPU. The seven larger models ran in BF16 on GPU. Each system used its own interface and parser. These scores measure accuracy. Parameter count alone cannot predict memory use or latency.

[Exact BFCL counts and errors](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/data/bfcl.csv) · [Paired decisions](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/data/live_proposals.csv) · [Scoring rules](https://github.com/Arkazzae/KMINI/tree/main/comparisons/tools#bfcl-v3)

### Google Mobile Actions

We tested [all 961 evaluation requests](https://huggingface.co/datasets/google/mobile-actions/tree/e920309bc2acbc2e99a5e3201cf37df2b9fd9151) under two conditions. One condition used the original user text. The other added the example’s date, time and weekday at the start of the request. Each score requires the complete set of calls and arguments.

![Mobile Actions, without and with the supplied clock. The comparison separates 640 single calls, 321 multi-call requests and the full 961 requests across ten systems.](mobile-clock.png)

Across all 961 requests KMINI scored **37.57%** without the clock and **32.67%** with it. It matched **361 of 640** single calls without the clock and **314 of 640** with it. KMINI proposes at most one call, so it scored **0 of 321** on requests for several actions.

On 41 calendar requests with clock context, the only error was a space where the API requires `T` between date and time. All 41 count as misses.

[Paired results and calendar errors](https://github.com/Arkazzae/KMINI/tree/main/comparisons/tools#google-mobile-actions) · [Counts and ordered matches](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/data/clock/mobile.csv) · [Reproduce the runs](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/REPRODUCE.md) · [Technical appendix](https://github.com/Arkazzae/KMINI/blob/main/comparisons/tools/APPENDIX.md)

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
