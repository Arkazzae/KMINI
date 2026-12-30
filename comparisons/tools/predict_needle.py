"""Run one Needle 3 export on verified unlabeled inputs, without tool execution."""

import argparse
import importlib.metadata
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from with_time import suite, validate_inputs

# Count the checkpoint arrays selected by the publisher's rung(), before quantization.
# The untouched 20-layer reference uses the publisher’s total_parameters from config.json.
EXPORTS = {
    6: (33047733, "af96944fd356101a8b73d96203338093a2f55f6859e08bdc281f14387ad4ce68"),
    20: (121021910, "c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38"),
    7: (50287525, "f3ddfd721fd63e02b3f1d8b3c671fc09870ec82adc76c382ad0cd40a4432ebb3"),
}


def schema_types(tools):
    """Only alter type spellings, keeping the names, values, order and descriptions."""
    import copy

    def visit(node):
        if not isinstance(node, dict):
            return
        if isinstance(node.get("type"), str):
            t = node["type"].lower()
            node["type"] = {"dict": "object", "tuple": "array", "float": "number"}.get(t, t)
        for obj in node.get("properties", {}).values():
            visit(obj)
        visit(node.get("items"))

    result = copy.deepcopy(tools)
    for tool in result:
        visit(tool["parameters"])
    return result


def parse(response):
    if response.get("success") is not True or response.get("error"):
        return {"call": None, "error": "engine"}
    calls = response.get("function_calls")
    if not isinstance(calls, list):
        return {"call": None, "error": "format"}
    if not calls:
        return {"call": None, "error": ""}
    if len(calls) != 1:
        return {"call": None, "error": "multiple"}
    call = calls[0]
    if (
        not isinstance(call, dict)
        or not isinstance(call.get("name"), str)
        or not isinstance(call.get("arguments"), dict)
    ):
        return {"call": None, "error": "format"}
    return {"call": {"name": call["name"], "arguments": call["arguments"]}, "error": ""}


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layers", type=int, choices=EXPORTS, required=True)
    ap.add_argument("--normalize-types", action="store_true")
    ap.add_argument("--with-time", action="store_true")
    for name in ("weights", "input", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    assert not args.out.exists()
    if args.with_time and args.normalize_types:
        ap.error("Use the original tool schemas for the clock comparison")
    params, expected = EXPORTS[args.layers]
    assert suite.file_hash(args.weights) == expected
    cases = json.loads(args.input.read_bytes())
    validate_inputs(cases, args.with_time)

    os.environ.update(
        CACTUS_TELEMETRY="0", DO_NOT_TRACK="1", CACTUS_NEEDLE_WEIGHTS=str(args.weights.resolve())
    )
    import cactus
    from cactus.agent import fetch

    assert importlib.metadata.version("cactus-compute") == "4.4.2"
    assert Path(fetch.fetch_weights(3)).resolve() == args.weights.resolve()
    cactus.set_threads(3)
    obj = {
        "metadata": {
            "model": f"Cactus-Compute/needle3 ({args.layers} layers)",
            "params": params,
            "revision": fetch.MODEL_REVISIONS[3],
            "engine": fetch.ENGINE_REVISION,
            "python": platform.python_version(),
            "system": platform.system(),
            "arch": platform.machine(),
            "library": "cactus-compute==4.4.2",
            "layers": args.layers,
            "weights_sha256": expected,
            "precision": "CQ2/CQ4" if args.layers == 20 else "W4A8",
            "max_new_tokens": 512,
            "threads": 3,
        },
        "results": {},
    }
    if args.with_time:
        obj["metadata"]["clock"] = "dataset timestamp and weekday in user text"
    started = time.monotonic()
    for dataset, rows in cases.items():
        output, suppressed, errors = [], [], Counter()
        if args.normalize_types:
            obj["metadata"]["types"] = "normalized"
            adapted = [{**r, "tools": schema_types(r["tools"])} for r in rows]
            obj["metadata"][dataset + "_adapted_sha256"] = suite.digest(adapted)
        else:
            adapted = rows
        for i, row in enumerate(adapted):
            try:
                with cactus.Cactus(tools=row["tools"], auto_date=False, stateless=True) as model:
                    response = model.complete(row["text"], max_new_tokens=512)
                result = parse(response)
                hidden = bool(response.get("suppressed_calls"))
            except (RuntimeError, ValueError, UnicodeError) as exc:
                result, hidden = {"call": None, "error": type(exc).__name__}, False
            if result["error"]:
                errors[result["error"]] += 1
            output.append(result)
            suppressed.append("1" if hidden else "0")
            if (i + 1) % 100 == 0:
                print(
                    dataset, i + 1, round(time.monotonic() - started, 1), dict(errors), flush=True
                )
        obj["results"][dataset] = {
            "input": suite.digest(rows),
            "output": output,
            "suppressed": "".join(suppressed),
        }
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
