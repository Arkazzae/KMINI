# Function calling on CPU

[KMINI 40M](../../models/kmini-40m/) · [Scores](data/scores.csv) · [Paired outcomes](data/paired.csv) · [Response types](data/responses.csv) · [Distinct function names](data/names.csv) · [Reproduction steps](#reproduce-the-comparison)

We tested systems that accept a list of function definitions at inference time. Each system receives the same request and tool schemas. A correct call needs the right function **and** accepted arguments. No tool was executed.

![CPU evaluation of KMINI 40M, Needle 2 and three sizes of Needle 3.](compact.png)

## What changes with the API?

The [catalog demo](catalog_demo.py) sends one request to the same KMINI instance twice. The second catalog changes one of the eight functions. Its name, field names and nesting all change. Neither version of the request mentions a function name.

![A request for a van from Paddington to Heathrow produces a nested trip in estimate_fare and separate fields in get_ride_quote.](catalogs.png)

[Complete JSON output](catalog_demo.json) · [Original catalog](../../models/kmini-40m/examples.json)

This is a usage example. The scores below come from public datasets.

## Results

| System | Parameters | BFCL Live calls / 1,311 | BFCL v3 calls / 2,061 | BFCL v3 abstentions / 1,122 | Mobile calls / 640 |
|---|---:|---:|---:|---:|---:|
| **KMINI 40M** | 40.00M | 494 (37.7%) | 940 (45.6%) | 831 (74.1%) | 361 (56.4%) |
| Needle 3 · 6 layers | 33.05M | 107 (8.2%) | 241 (11.7%) | 447 (39.8%) | 196 (30.6%) |
| Needle 2 | ~45M | 393 (30.0%) | 857 (41.6%) | 633 (56.4%) | 480 (75.0%) |
| Needle 3 · 7 layers | 50.29M | 139 (10.6%) | 330 (16.0%) | 354 (31.6%) | 241 (37.7%) |
| Needle 3 · 20 layers | 121.02M | 402 (30.7%) | 882 (42.8%) | 959 (85.5%) | 485 (75.8%) |

### Where the models differ

| BFCL Live condition | Requests | KMINI 40M | Needle 3, 121M | Difference in correct answers |
|---|---:|---:|---:|---:|
| One function available | 258 | 102 | 100 | +2 |
| Choose one of several functions | 1,053 | 392 | 302 | +90 |
| No matching function | 882 | 655 | 777 | −122 |

The first two rows cover requests requiring one call. In the second row, the supplied catalogs contain 2 to 37 functions. The last row measures correct abstentions. The per-category counts are in [scores.csv](data/scores.csv).

On BFCL Live calls KMINI and the full Needle 3 both got 280 requests right. KMINI alone got 214 right and Needle 3 alone got 122. Both missed 695. The resulting difference of **92 calls** equals 7.02 percentage points. The requests share tools and templates, so these are descriptive counts.

The [distinct-name count](data/names.csv) groups requests by the exact target function identifier. KMINI completed at least one call for **473 of 766** identifiers in the 2,061 BFCL call requests. A name counts once even if it appears in multiple schemas. This statistic does not establish how many APIs were unseen during training.

### Protocol and limits

* **BFCL v3.** We used the same [public snapshot](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda) and [local scorer](../../models/kmini-40m/benchmark/scorer.py) as the release. The 1,311 Live calls are part of the 2,061 calls. The 882 Live negatives are part of the 1,122 no-call cases. The scorer allows the published argument alternatives and applies type and value checks. Execution tasks use argument comparison. These are local results on selected categories, outside the official leaderboard.
* **Mobile Actions.** We used the [Google evaluation split](https://huggingface.co/datasets/google/mobile-actions/tree/e920309bc2acbc2e99a5e3201cf37df2b9fd9151). We ran 961 inputs and scored all 640 that require one call. Complete calls must match canonical JSON. The other 321 require multiple calls. No system received the developer message containing the date and time.
* **System boundaries.** KMINI uses its built-in schema checks and selection policy. Needle receives plain tool dictionaries and uses its native constrained decoding and validation. We create a fresh session per request, call `complete` once with a 512-token generation cap, and read the public `function_calls` list. We disable date injection in Needle 3. The cap applies only to the generative systems.
* **Failures.** A successful empty list counts as abstention, including when Needle 3 withholds a call internally. [Response counts](data/responses.csv) show these cases separately. A failed operation, malformed call, multiple calls or timeout counts as a miss, including on no-call requests. We used one attempt per request and left the outputs unchanged. The Needle 2 adapter runs each request in its own process with a 180-second timeout. The completed run recorded 1 timeout and 0 native process failures.
* **Scope.** We compare complete systems with different precision, processors and decoding policies. The table measures accuracy. Parameter count alone does not determine speed or storage. The KMINI team used these benchmarks during development. Training overlap is possible. See the [original protocol and overlap checks](../../models/kmini-40m/benchmark/) for details.

### Why these model sizes?

[Needle 2](https://huggingface.co/Cactus-Compute/needle2/tree/32e9e3a93b205f786929697446ae669cf0a84579) is a separate model. We use its publisher’s rounded 45M count and the CQ2 engine on Linux x86-64. KMINI uses 39,996,339 fitted values and FP32 weights on Linux x86-64.

[Needle 3](https://huggingface.co/Cactus-Compute/needle3/tree/d6c7d6a2e9655505e0f8e23339356dd1705900eb) supports several depths from one checkpoint. We counted the arrays selected by the publisher’s `rung` function at each depth from 2 through 20, then picked the closest size on either side of KMINI. The 6-layer export has 33,047,733 values and the 7-layer export 50,287,525. Both use the standard W4A8 build on macOS arm64. The jump includes an additional memory table.

We also ran the unmodified 20-layer distribution on the same Mac. Its [config](https://huggingface.co/Cactus-Compute/needle3/blob/d6c7d6a2e9655505e0f8e23339356dd1705900eb/config.json) reports 121,021,910 parameters and mixed 2- and 4-bit quantization. The loader exposes 121,019,861 scalar values before quantization. Both round to 121.02M. The three rows represent **one model family**, with no additional training.

### Checks on formatting and loading

The original schemas include `dict` and `float` in BFCL and uppercase type names in Mobile Actions. As a sensitivity check we lowercased type strings and mapped `dict` to `object`, `tuple` to `array` and `float` to `number`. We left names, descriptions, values, field order and requests unchanged.

Both smaller Needle 3 exports returned identical scored output digests on all 4,144 inputs after the change. For KMINI, 3,816 catalogs produced identical normalized input and 168 were rejected both times. We reran the remaining 160 requests and observed zero output changes. [Control records](data/) contain the original and adapted input digests.

We checked all 1,311 Live call requests a second time with the default 20-layer loader and standardized type names. Every parsed response matched the primary run.

We also checked the explicit `weights=` loading path against the environment-variable path on the first row of each category. The parsed response and suppression flag matched for each of the ten rows at each depth.

## Reproduce the comparison

Use Python 3.12 from this directory. Keep downloaded files and raw model responses outside the checkout. The named virtual environments below separate the model libraries.

### Check the published tables offline

~~~sh
python3.12 -I -B adapter_test.py
python3.12 -I -B report.py
python3.12 -I -B function_names.py
~~~

The scripts verify tables against the saved per-request flags. They cannot reconstruct model responses from flags alone. In the outcome files, `ok` has one bit per request. `status` uses `C` for a call, `A` for abstention and `E` for an error. `suppressed` identifies rows where the Needle 3 engine withheld a call.

### Prepare inputs and KMINI

Use the [KMINI CPU bundle](https://github.com/Arkazzae/KMINI/releases/tag/kmini-40m-v0.1.0). Set `MODEL` to the extracted directory, `PY` to the interpreter with its dependencies and `WORK` to a fresh absolute directory. Use the same input file across hosts.

~~~sh
B=../../models/kmini-40m/benchmark
mkdir -p "$WORK/data"
python3.12 -I -B "$B/suite.py" --fetch --prepare "$WORK/inputs.json"
python3.12 -I -B function_names.py --cache "$B/cache"
"$PY" -I -B catalog_demo.py --model "$MODEL"
"$PY" -I -B "$B/predict.py" --model "$MODEL" --threads 1 --workers 10 \
  --input "$WORK/inputs.json" --out "$WORK/kmini.json"
"$PY" -I -B verify_catalogs.py --model "$MODEL" --input "$WORK/inputs.json" \
  --predictions "$WORK/kmini.json" --out "$WORK/norm-kmini.json"
~~~

The original KMINI flags are in [the release benchmark](../../models/kmini-40m/benchmark/data/kmini.json). The control verifies the original prediction digests before reusing outputs. A different CPU or runtime may change predictions.

### Needle 3 on macOS arm64

~~~sh
python3.12 -m venv "$WORK/n3"
P="$WORK/n3/bin/python"
"$P" -m pip install 'cactus-compute[train]==4.4.2' jax==0.12.2 jaxlib==0.12.2 numpy==2.6.0
"$P" -I -B export_needle.py "$WORK/weights"
for n in 6 7 20
do
  W="$WORK/weights/needle3-$n.cact"
  "$P" -I -B predict_needle.py --layers "$n" --weights "$W" \
    --input "$WORK/inputs.json" --out "$WORK/n3-$n.json"
  "$P" -I -B adapter_test.py --input "$WORK/inputs.json" \
    --weights "$W" --predictions "$WORK/n3-$n.json"
  if [ "$n" != 20 ]
  then
    "$P" -I -B predict_needle.py --normalize-types --layers "$n" --weights "$W" \
      --input "$WORK/inputs.json" --out "$WORK/norm-n3-$n.json"
  fi
done
"$P" -I -B live_control.py --input "$WORK/inputs.json" --predictions "$WORK/n3-20.json"
~~~

The build script verifies checkpoint and export digests. The extra dependencies allow the official exporter to select layers and quantize them. It does not update the model.

### Needle 2 on Linux x86-64

~~~sh
python3.12 -m venv "$WORK/n2"
P="$WORK/n2/bin/python"
"$P" -m pip install 'cactus-needle==2.0.15'
curl -fL 'https://huggingface.co/Cactus-Compute/needle2/resolve/32e9e3a93b205f786929697446ae669cf0a84579/python/cactus_needle-2.0.4-py3-none-manylinux2014_x86_64.whl' -o "$WORK/n2.whl"
"$P" -I -B predict_needle2.py --wheel "$WORK/n2.whl" --input "$WORK/inputs.json" \
  --workers 12 --out "$WORK/n2.json"
~~~

### Score and rebuild

Copy the prediction files back to the host with the input cache. The default cache is `../../models/kmini-40m/benchmark/cache`.

~~~sh
for id in n2 n3-6 n3-7 n3-20 norm-n3-6 norm-n3-7 norm-kmini
do
  python3.12 -I -B report.py --score "$WORK/$id.json" --out "$WORK/data/$id.json"
done
python3.12 -I -B report.py --build "$WORK/data"
diff -u data/scores.csv "$WORK/data/scores.csv"
diff -u data/paired.csv "$WORK/data/paired.csv"
diff -u data/responses.csv "$WORK/data/responses.csv"
~~~

The [figure code](../figures.js) uses the recorded flags and checks the integer counts against the CSV. To rebuild both model cards’ graphics, run the following from this directory.

~~~sh
(cd ../../models/kmini-40m/benchmark/figures && npm ci --ignore-scripts)
node ../figures.js
~~~
