# Technical appendix for function calling

[Primary results](README.md) · [Reproduction steps](REPRODUCE.md) · [Original release protocol](../../models/kmini-40m/benchmark/README.md)

The main comparison uses the full published Needle distributions and seven larger generative models. These additional runs document checkpoint and interface choices. They use the original single-call adapter without a supplied clock.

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

These figures preserve the earlier study, including the additional exports and the high-error adapter. Mobile results here use 640 single calls with no supplied clock. The [updated study](README.md#google-mobile-actions) also covers all 321 multi-call requests and the clock condition.

[Depth comparison](compact.png) · [Original parameter plot](../../models/kmini-40m/accuracy-by-size.png) · [Original Live comparison](../../models/kmini-40m/bfcl-live.png)

[CPU counts](data/scores.csv) · [Response types](data/responses.csv) · [Paired counts](data/paired.csv) · [GPU adapter archive](../../models/kmini-40m/benchmark/README.md)
