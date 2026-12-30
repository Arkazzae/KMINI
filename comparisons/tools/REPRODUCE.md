# Reproduce the comparison

[Results](README.md) · [Appendix](APPENDIX.md) · [Model card](../../models/kmini-40m/README.md)

Use Python 3.12 from this directory. Keep downloaded files and raw model responses outside the checkout. The named virtual environments below separate the model libraries.

## Check the published tables offline

~~~sh
python3.12 -I -B adapter_test.py
python3.12 -I -B report.py
python3.12 -I -B function_names.py
python3.12 -I -B live_balance.py
python3.12 -I -B clock_report.py
python3.12 -I -B test_clock.py
~~~

The scripts verify tables against the saved per-request flags. They cannot reconstruct model responses from flags alone. In the outcome files, `ok` has one bit per request. `status` uses `C` for a call, `A` for abstention and `E` for an error. `suppressed` identifies rows where the Needle 3 engine withheld a call.

## Original single-call runs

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

### Score and rebuild the original CPU comparison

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

## Reproduce the clock study

The main comparison includes KMINI, Needle 2, the full Needle 3 and the seven GPU systems listed below. The smaller depth exports and the community fine-tune only appear in the [technical appendix](APPENDIX.md). For a fast audit use the offline commands above.

### Match the input conditions

Use the original cache and environments described above. Run these commands from `comparisons/tools`. Copy the same `timed.json` to each host.

~~~sh
B=../../models/kmini-40m/benchmark
python3.12 -I -B with_time.py --cache "$B/cache" --out "$WORK/timed.json"
"$PY" -I -B "$B/predict.py" --model "$MODEL" --threads 1 --workers 10 \
  --input "$WORK/timed.json" --out "$WORK/kmini-time.json"
~~~

The script verifies the source hashes, extracts only the timestamp and weekday from each developer message and checks the weekday against the date. Removing the prefix must recover every original user string and tool list in the same order. No reference calls are in the prediction input.

### Preserve the list of calls

The single-call interface marks multiple calls as an error. For the 321 requests requiring several calls, `multi_calls.py` runs both conditions separately and retains each model’s full list from one response. It selects the same rows for both runs using the public category index. The model sees only the request and its tools. KMINI's public interface can only return one call or abstain, so both existing runs suffice. The scripts never concatenate answers, retry failures or execute a tool.

On the Needle 3 host, use the unmodified 20-layer weights from the preceding example. For a clock-only replay the base `cactus-compute==4.4.2` package and the pinned weights are sufficient.

~~~sh
P="$WORK/n3/bin/python"
W="$WORK/weights/needle3-20.cact"
"$P" -I -B predict_needle.py --layers 20 --weights "$W" --with-time \
  --input "$WORK/timed.json" --out "$WORK/n3-20-time.json"
"$P" -I -B multi_calls.py n3-20 --model "$W" \
  --input "$WORK/timed.json" --out "$WORK/n3-20-multi.json"
~~~

On the Needle 2 host, use the same wheel and Python environment as above. The first command extracts and verifies the native library.

~~~sh
P="$WORK/n2/bin/python"
"$P" -I -B predict_needle2.py --wheel "$WORK/n2.whl" --workers 12 --with-time \
  --input "$WORK/timed.json" --out "$WORK/n2-time.json"
"$P" -I -B multi_calls.py n2 --model "$WORK/n2.whl" --workers 12 \
  --input "$WORK/timed.json" --out "$WORK/n2-multi.json"
~~~

For the GPU systems, use the [release GPU environment](../../models/kmini-40m/benchmark/README.md#replay-the-other-eight-systems). Both scripts use the release tokenizer, templates, parsers and generation settings. The clock runner verifies the original prompt token hashes before generating the new outputs. The multi-call runs use their own batches of 321. Hardware and batching can affect generation.

~~~sh
for id in lfm230 granite lfm350 hammer qwen25 qwen xlam
do
  python3.12 -I -B clock_peers.py "$id" --input "$WORK/timed.json" \
    --out "$WORK/$id-time.json"
  python3.12 -I -B multi_calls.py "$id" --input "$WORK/timed.json" \
    --out "$WORK/$id-multi.json"
done
~~~

### Score and verify the paired runs

Collect the ten `*-time.json` and nine `*-multi.json` files in the same local directory. With the verified source cache available, run the commands below.

~~~sh
python3.12 -I -B clock_report.py --score "$WORK" --cache "$B/cache" --out "$WORK/rebuilt"
diff -u data/clock/mobile.csv "$WORK/rebuilt/mobile.csv"
~~~

The unprefixed 640 single-call flags come from the original release and Needle replays. The new timed runs also process all 961 requests. For both conditions, the primary score uses all 640 single-call flags plus all 321 outcomes from the list evaluation. The original interface’s zero placeholders for multi-call requests never substitute for a capable model's actual answers.

For single calls, `suite.correct` compares canonical JSON after removing null fields from the reference. For multiple calls, both sides must contain exactly the same calls, including any duplicates. The primary metric permits any call order. Each call must match completely, including array order within arguments. The CSV also reports exact sequence matches in `ordered_without` and `ordered_with`. All 961 rows receive equal weight. The `calendar` and `other_single` groups partition `single`. Never add nested groups to the total.

The [clock records](data/clock/) contain hashes and flags in dataset order. The group index uses `C` for a single calendar event, `O` for other single calls and `M` for multiple calls. Each `single_adapter` records the timed run's 961 outcomes. Each `multi` record contains 321 outcomes in source order for each condition. Error and suppression counts on the full adapter output include rows that the list evaluation supersedes. Use [mobile.csv](data/clock/mobile.csv) for the final denominators. The offline checks verify arithmetic and structure. Reproducing model decisions requires the engines and weights.

## Rebuild the figures

Run the following from this directory after auditing the CSVs.

~~~sh
(cd ../../models/kmini-40m/benchmark/figures && npm ci --ignore-scripts)
node ../results.js
~~~

The [figure source](../results.js) reads the recorded counts. The main Mobile Actions chart uses only the ten `single` rows in [mobile.csv](data/clock/mobile.csv). The [appendix chart](APPENDIX.md#google-mobile-actions) also uses the `multi` and `all` rows. The [older plotting script](../figures.js) rebuilds the catalog demo, HINT3 and the CPU depth appendix.

## Calendar diagnostic

For the 134 single calendar requests, the extra bit string `calendar_collision` marks a parsed `create_calendar_event` call whose `datetime` value equals the full timestamp in the prefix while differing from the reference. These are already misses. This post-hoc check does not change any score or establish why the model emitted that value.

The separate `calendar_space_only` flag requires every part of the call to match except for a single space instead of the required `T` between date and time. The `calendar_space_regressions` column counts the subset that passed without the prefix. The primary metric always uses the unmodified output.
