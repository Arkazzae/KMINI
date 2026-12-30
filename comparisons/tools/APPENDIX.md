# Technical appendix for function calling

[Primary results](README.md) · [Reproduction steps](REPRODUCE.md) · [Original release protocol](../../models/kmini-40m/benchmark/README.md)

## Google Mobile Actions

The [main chart](README.md#google-mobile-actions) shows the 640 requests that ask for one call. This appendix adds the 321 requests that need two or three calls. The full score gives every request equal weight. Both conditions use the same tools. The clock condition adds each example's date, time and weekday to the user text.

KMINI can propose at most one call per request. It therefore completed **0 of 321** requests requiring several calls. Across all 961 requests it matched **361 (37.57%)** without the clock and **314 (32.67%)** with it.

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

[Reproduce both runs](REPRODUCE.md#reproduce-the-clock-study) · [Per-request flags](data/clock/)

## Output format failures

The [Chloemp SmolLM2 xLAM fine-tune](https://huggingface.co/Chloemp/smollm2-135m-xlam-fullft/tree/050f71474648a88c470640c1b820aff9b8aa6113) matched 3 of 640 single calls on Mobile Actions. Our adapter counted 352 responses as errors. It simplified the tool declarations and required a JSON array. This run measures the combination of one community checkpoint, our prompt and the parser. The failure rate makes it a poor baseline for a claim about SmolLM2. We retain the [flags and error counts](../../models/kmini-40m/benchmark/data/smol.json) for inspection.

## Needle 3 depth experiment

The publisher [supports selecting 2 to 20 layers](https://www.cactuscompute.com/needle). The two smaller exports bracket KMINI by parameter count. They share the original checkpoint and use different quantization from the default distribution. Depth and precision both change, so the scores cannot isolate the effect of depth. We count the full version once in the main comparison.

[Needle 3](https://huggingface.co/Cactus-Compute/needle3/tree/d6c7d6a2e9655505e0f8e23339356dd1705900eb) supports several depths from one checkpoint. We counted the arrays selected by the publisher’s `rung` function at each depth from 2 through 20, then picked the closest size on either side of KMINI. The 6-layer export has 33,047,733 values and the 7-layer export 50,287,525. Both use the standard W4A8 build on macOS arm64. The jump includes an additional memory table.

We also ran the unmodified 20-layer distribution on the same Mac. Its [config](https://huggingface.co/Cactus-Compute/needle3/blob/d6c7d6a2e9655505e0f8e23339356dd1705900eb/config.json) reports 121,021,910 parameters and mixed 2- and 4-bit quantization. The loader exposes 121,019,861 scalar values before quantization. Both round to 121.02M. The three rows represent **one model family**, with no additional training.

### Checks on formatting and loading

The original schemas include `dict` and `float` in BFCL and uppercase type names in Mobile Actions. As a sensitivity check we lowercased type strings and mapped `dict` to `object`, `tuple` to `array` and `float` to `number`. We left names, descriptions, values, field order and requests unchanged.

Both smaller Needle 3 exports returned identical scored output digests on all 4,144 inputs after the change. For KMINI, 3,816 catalogs produced identical normalized input and 168 were rejected both times. We reran the remaining 160 requests and observed zero output changes. [Control records](data/) contain the original and adapted input digests.

We checked all 1,311 Live call requests a second time with the default 20-layer loader and standardized type names. Every parsed response matched the primary run.

We also checked the explicit `weights=` loading path against the environment-variable path on the first row of each category. The parsed response and suppression flag matched for each of the ten rows at each depth.

## Original figures and records

These figures preserve the earlier study, including the additional exports and the high-error adapter. Mobile results here use 640 single calls with no supplied clock. The [full comparison above](#google-mobile-actions) includes multi-call requests and both clock conditions.

[Depth comparison](compact.png) · [Original parameter plot](../../models/kmini-40m/accuracy-by-size.png) · [Original Live comparison](../../models/kmini-40m/bfcl-live.png)

[CPU counts](data/scores.csv) · [Response types](data/responses.csv) · [Paired counts](data/paired.csv) · [GPU adapter archive](../../models/kmini-40m/benchmark/README.md)
