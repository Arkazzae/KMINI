# Function calling with a catalog supplied at runtime

[KMINI 40M](../../models/kmini-40m/) · [BFCL v3](#bfcl-v3) · [Google Mobile Actions](#google-mobile-actions) · [Reproduce the scores](REPRODUCE.md) · [Technical appendix](APPENDIX.md)

We compared ten systems that accept function definitions with a request. Each received the same source text and tools within each condition. Each used its own interface, including schema conversion, input validation, decoding and parsing. No tool ran.

**Scope.** KMINI Project ran this evaluation locally on public data used during model development. The BFCL categories are a selection. The Mobile Actions study includes all 961 evaluation rows. We expanded the model list after seeing earlier results. The [overlap checks](../../models/kmini-40m/benchmark/README.md#overlap-and-reuse) cover the original 3,823 scored rows and cannot rule out training exposure. These results have no official leaderboard rank.

## What changes with the API?

The [catalog demo](catalog_demo.py) sends one request to the same KMINI instance twice. The second catalog changes one of the eight functions. Its name, field names and nesting all change. Neither version of the request mentions a function name.

![A request for a van from Paddington to Heathrow produces a nested trip in estimate_fare and separate fields in get_ride_quote.](catalogs.png)

[Complete JSON output](catalog_demo.json) · [Original catalog](../../models/kmini-40m/examples.json)

This is a usage example. The scores below come from public datasets.

## BFCL v3

![BFCL Live on CPU. Complete calls, correct abstentions and total correct responses out of 2,193 for KMINI 40M, Needle 2 and the full Needle 3.](../../models/kmini-40m/live-balance.png)

A correct call needs the target function and accepted arguments. A clean response with no proposed call earns a point only when no function applies. Every error counts as a miss. We count each request once within each total. This summary weights the two tasks by the number of examples in this particular mix.

The [Live categories](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html) are part of the [broader v3 selection](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda). The 882 Live no-call rows divide into correct abstentions, unwanted proposals and errors. The last three columns refer to the broader selection. Model links open the pinned run records.

| System | Live calls | Live abstain | Live unwanted | Live no-call errors | Live total | v3 calls | v3 abstain | v3 total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [KMINI 40M](../../models/kmini-40m/benchmark/data/kmini.json) | 494 | 655 | 154 | 73 | 1149 | 940 | 831 | 1771 |
| [Needle 2](data/n2.json) | 393 | 472 | 342 | 68 | 865 | 857 | 633 | 1490 |
| [Needle 3](data/n3-20.json) | 402 | 777 | 74 | 31 | 1179 | 882 | 959 | 1841 |
| [LFM2.5 230M](../../models/kmini-40m/benchmark/data/lfm230.json) | 633 | 695 | 175 | 12 | 1328 | 1269 | 871 | 2140 |
| [Granite 4.0](../../models/kmini-40m/benchmark/data/granite.json) | 654 | 557 | 296 | 29 | 1211 | 1216 | 775 | 1991 |
| [LFM2.5 350M](../../models/kmini-40m/benchmark/data/lfm350.json) | 675 | 674 | 184 | 24 | 1349 | 1310 | 849 | 2159 |
| [Hammer 2.1](../../models/kmini-40m/benchmark/data/hammer.json) | 644 | 631 | 212 | 39 | 1275 | 1249 | 818 | 2067 |
| [Qwen2.5 0.5B](../../models/kmini-40m/benchmark/data/qwen25.json) | 509 | 602 | 223 | 57 | 1111 | 1088 | 740 | 1828 |
| [Qwen3 0.6B](../../models/kmini-40m/benchmark/data/qwen.json) | 640 | 718 | 133 | 31 | 1358 | 1258 | 931 | 2189 |
| [xLAM-1b-fc-r](../../models/kmini-40m/benchmark/data/xlam.json) | 747 | 566 | 286 | 30 | 1313 | 1408 | 733 | 2141 |
| Requests | 1,311 | 882 | 882 | 882 | 2,193 | 2,061 | 1,122 | 3,183 |

[All counts, including errors on call requests](data/bfcl.csv) · [Per-request categories](../../models/kmini-40m/benchmark/data/index.json) · [Local scorer](../../models/kmini-40m/benchmark/scorer.py)

### What drives the difference in calls?

KMINI returned a proposal on 1,105 of the 1,311 Live call requests. The full Needle 3 did so on 800. On the 1,053 requests where the model had to pick one function from several, both systems proposed a call on 585. Their correct counts on these shared cases were 273 and 271. Most of the gap came from how often each system proposed a call.

| Systems proposing a call | Requests with multiple functions available | KMINI correct | Needle 3 correct |
|---|---:|---:|---:|
| Both | 585 | 273 | 271 |
| KMINI only | 337 | 119 | 0 |
| Needle 3 only | 66 | 0 | 31 |
| Neither | 65 | 0 | 0 |

The systems selected these groups through their own behavior. The [paired counts](data/live_proposals.csv) describe this sample. On the 882 requests with no applicable function KMINI proposed 154 unwanted calls and Needle 3 proposed 74. Needle 3 had the higher total across both Live tasks.

The [scoring protocol](../../models/kmini-40m/benchmark/README.md#what-gets-scored) specifies allowed argument alternatives, string normalization and the 150 execution-category requests scored by comparing arguments. The selected categories omit parallel and multi-turn tasks. On BFCL, “multiple” means choosing one function from several.

## Google Mobile Actions

We ran all 961 [Google Mobile Actions evaluation requests](https://huggingface.co/datasets/google/mobile-actions/tree/e920309bc2acbc2e99a5e3201cf37df2b9fd9151) in two conditions. The first uses the original user message. The second adds the timestamp and weekday from that example's developer message. The common text prefix lets interfaces that accept only a user string receive the same information.

~~~text
Now: YYYY-MM-DDTHH:MM:SS Weekday
User: <original request>
~~~

The prefix is the only change to the input within each pair. The experiment measures this specific presentation of time. Prefix wording, position and extra tokens can all affect the result. The host clock and the rest of the developer message were omitted. The [input builder](with_time.py) verifies the source files and each weekday.

![Google Mobile Actions accuracy without and with clock context on 640 single, 321 multiple and 961 total requests.](../../models/kmini-40m/mobile-clock.png)

### All requests, paired by example

Each arrow shows **without clock → with clock**. Values are counts of complete matches. “Gained” and “lost” refer to individual requests that changed correctness on the full split. The final column adds a stricter check on call order for the timed run.

| System | Single / 640 | Multi / 321 | All / 961 | Gained | Lost | Ordered with clock / 961 |
|---|---:|---:|---:|---:|---:|---:|
| KMINI 40M | 361 → 314 | 0 → 0 | 361 → 314 | 16 | 63 | 314 |
| Needle 2 | 480 → 461 | 178 → 121 | 658 → 582 | 58 | 134 | 577 |
| Needle 3 | 485 → 476 | 177 → 173 | 662 → 649 | 38 | 51 | 649 |
| LFM2.5 230M | 425 → 442 | 145 → 151 | 570 → 593 | 113 | 90 | 593 |
| Granite 4.0 | 414 → 286 | 133 → 68 | 547 → 354 | 37 | 230 | 352 |
| LFM2.5 350M | 458 → 450 | 181 → 167 | 639 → 617 | 74 | 96 | 617 |
| Hammer 2.1 | 275 → 221 | 36 → 34 | 311 → 255 | 35 | 91 | 255 |
| Qwen2.5 0.5B | 441 → 420 | 132 → 135 | 573 → 555 | 58 | 76 | 555 |
| Qwen3 0.6B | 441 → 484 | 171 → 165 | 612 → 649 | 116 | 79 | 647 |
| xLAM-1b-fc-r | 401 → 368 | 154 → 172 | 555 → 540 | 74 | 89 | 540 |

A match requires every function name and argument, exact JSON types and array order inside arguments. We remove null fields from reference arguments. The main metric allows calls in any order and preserves duplicates. Missing or extra calls fail the whole request. Of the 321 multi-call rows, 320 require two calls and one requires three. KMINI can return only one call, which puts its maximum at 640 of 961 on this split.

The original 640 single-call results serve as the control. We used the same single-call interface for the prefixed inputs. On multi-call requests we replayed both conditions with a [list-preserving adapter](multi_calls.py) for all nine systems capable of returning multiple calls. KMINI's existing one-call outputs were sufficient to score every request. We used one response per scored example in each condition. The [paired CSV](data/clock/mobile.csv) gives counts, rates, errors and both order checks.

### Calendar events

On 134 single calendar requests, KMINI went from **103 to 60** correct. On the other 506 single calls it went from **258 to 254**. In the timed run, 41 KMINI calls differed from the reference only in the timestamp separator, with a space where the tool requires `T`. Of those, 32 passed without the prefix. All remain failures.

The two diagnostic columns describe errors in the timed run. “Now” counts responses whose event timestamp exactly matched the supplied clock when the target timestamp differed. “Space” counts calls whose sole discrepancy was the separator. We added these checks after inspecting the results. They describe the output and do not establish the cause.

| System | Calendar / 134 | Calendar with clock / 134 | Now | Space | Other / 506 | Other with clock / 506 |
|---|---:|---:|---:|---:|---:|---:|
| KMINI 40M | 103 | 60 | 0 | 41 | 258 | 254 |
| Needle 2 | 112 | 111 | 9 | 0 | 368 | 350 |
| Needle 3 | 105 | 91 | 20 | 0 | 380 | 385 |
| LFM2.5 230M | 101 | 56 | 34 | 0 | 324 | 386 |
| Granite 4.0 | 104 | 46 | 72 | 0 | 310 | 240 |
| LFM2.5 350M | 82 | 63 | 22 | 0 | 376 | 387 |
| Hammer 2.1 | 57 | 19 | 2 | 0 | 218 | 202 |
| Qwen2.5 0.5B | 69 | 60 | 7 | 0 | 372 | 360 |
| Qwen3 0.6B | 97 | 76 | 17 | 0 | 344 | 408 |
| xLAM-1b-fc-r | 69 | 82 | 0 | 0 | 332 | 286 |

[Scoring and audit code](clock_report.py) · [Flags and digests](data/clock/) · [Reproduction steps](REPRODUCE.md#reproduce-the-clock-study)

## Systems and limits

- KMINI used the released FP32 package on Linux x86-64. [Needle 2](https://huggingface.co/Cactus-Compute/needle2/tree/32e9e3a93b205f786929697446ae669cf0a84579) used its CQ2 engine on Linux x86-64 and the publisher’s rounded 45M parameter count. [Needle 3](https://huggingface.co/Cactus-Compute/needle3/tree/d6c7d6a2e9655505e0f8e23339356dd1705900eb) used the standard 20-layer CQ2/CQ4 distribution on macOS arm64. We disabled its automatic date injection.
- Needle received the original tool dictionaries. Each request used a fresh session with one `complete` call, up to 512 generated tokens. A successful empty list counts as an abstention, including internally withheld calls. An engine error, invalid response or timeout is a miss. Needle 2 used isolated processes with a 180-second timeout.
- The other seven systems used BF16 greedy decoding on GPU. They kept their [release prompts, budgets and parsers](../../models/kmini-40m/benchmark/README.md#interface-differences). Differences in precision, hardware and software prevent inferences about relative speed or memory from this comparison.
- [Google Mobile Actions](https://huggingface.co/datasets/google/mobile-actions) is available under CC BY 4.0. We publish per-example outcomes and hashes. The replay scripts obtain the source data from the publishers.

[Reproduce the comparison](REPRODUCE.md) · [Technical appendix and original figures](APPENDIX.md) · [Data and training notes](../../models/kmini-40m/DATA.md)
