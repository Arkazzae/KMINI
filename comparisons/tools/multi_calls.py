"""Replay both Mobile Actions conditions on the 321 multi-call requests.

Unlike the single-call adapters, keep the complete list proposed in one response.
Only the request and its tools reach the model. Never execute a tool.
"""

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict_needle as n3
import predict_needle2 as n2
from with_time import suite, validate_inputs


def conditions(rows):
    validate_inputs({"mobile": rows}, True)
    plain = [dict(r, text=r["text"].split("\nUser: ", 1)[1]) for r in rows]
    assert suite.digest(plain) == suite.MANIFEST["mobile"]["input_sha256"]
    return {"without": plain, "with": rows}


def subset(inputs):
    index = json.loads((suite.DATA / "index.json").read_bytes())["mobile"]
    assert index["input"] == suite.MANIFEST["mobile"]["input_sha256"]
    items = [r for r, k in zip(inputs, index["categories"], strict=True) if k == "multi"]
    assert len(items) == 321
    return items


def native(response):
    if response.get("success") is not True or response.get("error"):
        return dict(calls=[], error="engine")
    calls = response.get("function_calls")
    if not isinstance(calls, list):
        return dict(calls=[], error="format")
    result = []
    for c in calls:
        one = n3.parse(dict(success=True, function_calls=[c]))
        if one["error"]:
            return dict(calls=[], error=one["error"])
        result.append(one["call"])
    return dict(calls=result, error="")


def one_n2(row):
    import needle

    try:
        with needle.Needle(tools=row["tools"]) as model:
            return native(model.complete(row["text"], max_new_tokens=512))
    except (RuntimeError, ValueError, UnicodeError) as exc:
        return dict(calls=[], error=type(exc).__name__)


def isolated(row):
    try:
        job = subprocess.run(
            [sys.executable, "-IB", str(Path(__file__).resolve()), "--one"],
            input=json.dumps(row).encode(),
            timeout=n2.TIME_LIMIT,
            capture_output=True,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return dict(calls=[], error="timeout")
    if job.returncode < 0:
        return dict(calls=[], error="native_crash")
    job.check_returncode()
    return json.loads(job.stdout)


def make_engine(args):
    if args.tag == "n2":
        assert suite.file_hash(args.model) == n2.WHEEL
        lib = args.model.resolve().with_name("libneedle.so")
        assert suite.file_hash(lib) == n2.ENGINE, "Run predict_needle2.py first"
        assert importlib.metadata.version("cactus-needle") == "2.0.15"
        os.environ.update(
            NEEDLE_TELEMETRY="0", DO_NOT_TRACK="1", NEEDLE_THREADS="1", NEEDLE2_LIB_PATH=str(lib)
        )
        return None
    if args.tag == "n3-20":
        assert suite.file_hash(args.model) == n3.EXPORTS[20][1]
        os.environ.update(
            CACTUS_TELEMETRY="0", DO_NOT_TRACK="1", CACTUS_NEEDLE_WEIGHTS=str(args.model.resolve())
        )
        import cactus
        from cactus.agent import fetch

        assert importlib.metadata.version("cactus-compute") == "4.4.2"
        assert Path(fetch.fetch_weights(3)).resolve() == args.model.resolve()
        cactus.set_threads(3)
        return cactus
    import peers

    ref = json.loads((suite.DATA / f"{args.tag}.json").read_bytes())
    return peers.Runner(args.tag, ref["metadata"], args.model, False)


def one_n3(engine, row):
    try:
        with engine.Cactus(tools=row["tools"], auto_date=False, stateless=True) as model:
            return native(model.complete(row["text"], max_new_tokens=512))
    except (RuntimeError, ValueError, UnicodeError) as exc:
        return dict(calls=[], error=type(exc).__name__)


def run(args, engine, rows):
    result = dict(input=suite.digest(rows), output=[])
    if args.tag in ("n2", "n3-20"):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            iterator = (
                pool.map(isolated, rows)
                if args.tag == "n2"
                else (one_n3(engine, row) for row in rows)
            )
            for i, pred in enumerate(iterator, 1):
                result["output"].append(pred)
                if i % 100 == 0:
                    print(args.tag, i, flush=True)
    else:
        import peers

        prompts = [engine.encode(r) for r in rows]
        result["prompt_sha256"] = suite.digest(prompts)
        samples = engine.generate(prompts)
        result["raw_generation_sha256"] = suite.digest(samples)
        for sample in samples:
            p, calls = peers.decode_response(args.tag, sample)
            # "multiple" is an error only in the single-call interface.
            error = "" if p[2] == "multiple" and calls else p[2]
            result["output"].append(dict(calls=calls or [], error=error))
    assert len(result["output"]) == 321
    return result


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag", choices=("n2", "n3-20", *suite.MODELS[2:]))
    ap.add_argument("--model", type=Path, help="N2 wheel, N3 weights or pinned model directory")
    ap.add_argument("--input", type=Path, required=True, help="Output of with_time.py")
    ap.add_argument("--workers", type=int, default=1, help="Needle 2 processes")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    assert not args.out.exists() and args.workers > 0
    if args.tag.startswith("n") and not args.model:
        ap.error("Needle requires --model")
    cases = json.loads(args.input.read_bytes())
    validate_inputs(cases, True)
    engine = make_engine(args)
    start = time.monotonic()
    results = {}
    for key, inputs in conditions(cases["mobile"]).items():
        results[key] = run(args, engine, subset(inputs))
        print(args.tag, key, round(time.monotonic() - start, 1), flush=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(tag=args.tag, workers=args.workers, results=results), f, allow_nan=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--one"]:
        print(json.dumps(one_n2(json.load(sys.stdin))))
    else:
        main()
