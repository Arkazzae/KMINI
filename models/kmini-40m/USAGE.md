# Using KMINI 40M

The release contains all inference code and pretrained files. It accepts a single English request and a function catalog. The normal API and console return a proposal or abstain. A separate calculator can dispatch two local math operations.

Treat every proposal as untrusted. A valid JSON object can contain an inverted Boolean, an invented identifier or the wrong function. Requests that cancel a previous instruction can also produce a call. Verify the complete action with the user, check permissions independently and constrain the executor.

## Installation

Download the [release ZIP](https://github.com/Arkazzae/KMINI/releases/download/kmini-40m-v0.1.0/KMINI-40M-v0.1.0.zip) and extract it, or use the Hugging Face CLI from the [model card](README.md). A Git checkout omits the weights. From the model folder in a checkout, run `python3.12 -I -B download_weights.py` to fetch only the 26 pinned files.

Run the following commands in the directory that contains `console.py`. Installation requires network access. The model runs offline afterward. On Linux, `sha256sum -c SHA256SUMS` also works.

~~~sh
shasum -a 256 -c SHA256SUMS
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -I -B console.py --raw --text "Calculate the average of 42 and 57."
~~~

~~~json
{"name":"compute_average","arguments":{"values":[42,57]}}
~~~

Run the built-in calculator to get 49.5. It takes only the two local math functions from the catalog. It will not dispatch a call that bypassed the final filter.

~~~sh
.venv/bin/python -I -B auto_math.py "Calculate the average of 42 and 57."
~~~

On a Mac you can now double-click **KMINI-40M.command**. Enter a blank request to exit. The launcher first checks the adjacent .venv, then an active virtual environment, then Python on PATH. It resolves input paths from the caller's working directory. If a ZIP utility drops the executable flag, use chmod +x KMINI-40M.command or invoke console.py directly.

## Supply a catalog

Save this catalog as `../my-tools.json` and the request “Calculate the volume of a cylinder with radius 7.5 and height 31.” as `../request.txt`. The loader verifies all bundled files, including [examples.json](examples.json). Run without Python optimization. Use a single process per model instance for isolation. Inference serializes access to temporary codec bindings.

~~~json
[
  {
    "name": "calculate_volume",
    "description": "Calculate the volume of a cylinder from the height and radius.",
    "parameters": {
      "type": "object",
      "properties": {
        "height": {"type": "number"},
        "radius": {"type": "number"}
      },
      "required": ["height", "radius"]
    }
  }
]
~~~

~~~sh
.venv/bin/python -I -B console.py --catalog ../my-tools.json --file ../request.txt
printf '%s\n' 'Compute the average of 17 and 45.' 'I am writing a poem about the moon.' | .venv/bin/python -I -B console.py --jsonl
~~~

An array of functions, a `{"tools":[...]}` object or individual `{"type":"function","function":{...}}` entries within the array are accepted. Function names must be distinct. The default catalog contains eight demonstrations. No account, server or earlier KMINI installation is needed after setup.

| Interface | Behavior |
|---|---|
| Plain | Interactive prompt, or one detailed JSON result for --text or --file. |
| --jsonl | One plain text request per line on stdin. Each JSON result has a line number, status, filter_status, proposal, error and executed flag. |
| --raw | One call or null per input line. A failed row keeps its position with null and emits a diagnostic on stderr. A skipped filter also emits a warning. |
| Exit status | 0 includes ordinary abstentions. Input or inference errors return 2. Invalid startup settings may stop processing before the first row. |

In Python, run this code with the package directory on the import path.

~~~python
from kmini import engine_for, compare

model = engine_for()
request = "Calculate the volume of a cylinder with radius 7.5 and height 31."
call = model(request)
print(call)
details = compare(model, request)
print(details["status"], details["filter_status"])
~~~

Pass a catalog to engine_for(tools) at startup or model(request, tools) for a single call. The short API returns a dictionary or None. Invalid input raises ValueError. A failed prediction raises RuntimeError. The detailed API reports prediction failures under status "error". It raises on invalid input. Normal results have status "proposal" or "abstained". The model itself never executes the call.

The final filter can report "passed", "withheld", "not_applicable" (no base proposal), "skipped" (the reader could not encode the card, so the base call remains) or "error". An abstention can mean incomplete arguments.

## Format limits

- One English request, 1–1,024 tokenizer tokens, up to 65,536 characters. A request file can contain up to 256 KiB. A catalog file can contain up to 2 MiB.
- 1–512 tools. The general reader packs up to 1,280 tokens per request–function pair, with possible truncation of descriptions. The learned catalog switch can instead select an older path with a 180-token request limit and a 256-token packed limit. Accepted inputs may still fail at inference.
- Object parameters with named properties, required lists, up to 20 leaves, up to four nested object levels. Scalars may be strings, integers, numbers or booleans. Arrays can contain strings, integers or numbers. Up to 64 string or numeric enum values are accepted. The older path has narrower schema limits.
- A subset of JSON Schema is implemented. Unsupported constraints such as minimum, pattern, format or minItems are rejected. Only declared keys can appear in the output, including when additionalProperties is true. Metadata and defaults do not guarantee a particular prediction.
- A single model instance serves one request at a time. The runtime changes process-wide import paths and hides accelerators. Use a dedicated interpreter for embedding in an application with other models.

## Reader and Boolean changes

The detailed response contains the build ID `v36.1_36101`, `switched`, `candidates` and `boolean` for a completed prediction. The learned switch looks at the request and catalog after the original reader selection. It can move a request from the specialized to the general reader when its score reaches 0.65. This override uses at most the top 16 functions from a frozen ranker. Its retrieval step reads the first 180 request tokens. Requests already routed to the general reader retain the original catalog. The count of candidates is the number of cards supplied to the downstream path.

The Boolean classifier is applied after the original call filter. It may revise an existing top-level Boolean when its decision is true or false with probability at least 0.90. A third class or a lower score retains the previous value. It cannot create a missing call or fill a missing field. The initial filter does not rescore the edited arguments. Its status indicates the base filter's decision. A schema check follows the edit. The Boolean counters refer to eligible fields, changes, uncertain decisions and skipped fields. A high score is not a real-world confidence guarantee.

## Run the checks

~~~sh
.venv/bin/python -I -B selftest.py
.venv/bin/python -I -B test_cli.py
.venv/bin/python -I -B test_catalog.py
.venv/bin/python -I -B test_reader.py
.venv/bin/python -I -B test_policy.py --fast
.venv/bin/python -I -B test_policy.py
.venv/bin/python -I -B test_policy.py --new
.venv/bin/python -I -B test_withdrawals.py
.venv/bin/python -I -B trace_v36.py
~~~

The first two scripts test integrity, 14 required predictions, schema rejection, filter fallback, streaming alignment, the Mac launcher and calculator dispatch. The other scripts measure performance. A zero exit code on a diagnostic allows missed requests. The trace uses function identity after shortlisting. The reader test reports whether the target survived ranking at 16, 32, 64 and 512. The policy test requires an exact whole call in both directions for a pair. With no flags it scores 96 scheduling requests, including reversals. The --new option covers 384 other requests. Add --original or --switch-only for an ablation. The --all option is a separate, slower 896-request development suite, including 512-card mixed menus. The diagnostic suites do not dispatch the calls they score. The CLI regression test checks the local calculator.


## Interpreting results

The [public replay](https://github.com/Arkazzae/KMINI/tree/main/models/kmini-40m/benchmark) measures the downloadable package. The [preprint](https://github.com/Arkazzae/KMINI/tree/main/models/kmini-40m/paper) documents earlier research runs. The research GPU path scored 974/2,061 calls in the project adaptation of BFCL v3. It used different input validation, batching and numeric settings. Do not mix the two results.

The included SHA256SUMS covers the release files other than the manifest itself. Check it against a trusted copy before running the code. A checksum stored beside a file only detects changes relative to that copy.
