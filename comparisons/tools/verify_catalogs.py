"""Recheck KMINI after type spelling changes. Only rerun altered inference inputs."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict
from predict_needle import schema_types, suite


def canonical(runtime, tools):
    try:
        cleaned = runtime.normalize_catalog(tools)
    except ValueError:
        return "error", None
    return "catalog", json.dumps(cleaned, ensure_ascii=False, allow_nan=False)


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    predict.init(args.model.resolve(), 1)
    import kmini

    assert Path(kmini.__file__).resolve().parent == args.model.resolve()
    inputs = json.loads(args.input.read_bytes())
    original = json.loads(args.predictions.read_bytes())
    public = json.loads((suite.DATA / "kmini.json").read_bytes())
    new = {
        "metadata": {**public["metadata"], "types": "normalized", "rerun_workers": 1},
        "results": {},
    }
    for name in suite.MANIFEST:
        rows, raw = inputs[name], original["results"][name]
        assert suite.digest(rows) == raw["input"] == suite.MANIFEST[name]["input_sha256"]
        assert suite.digest(raw["output"]) == public["results"][name]["output_sha256"]
        paired = [{**r, "tools": schema_types(r["tools"])} for r in rows]
        new["metadata"][name + "_adapted_sha256"] = suite.digest(paired)
        counts, results = Counter(), []
        for a, b, old in zip(rows, paired, raw["output"], strict=True):
            left = canonical(kmini, a["tools"])
            right = canonical(kmini, b["tools"])
            if left == right:
                counts[left[0]] += 1
                results.append(old)
            else:
                counts["rerun"] += 1
                result = predict.predict(b)
                counts["different"] += int(suite.digest(old) != suite.digest(result))
                results.append(result)
        print(name, dict(counts), flush=True)
        new["results"][name] = {"input": raw["input"], "output": results}
        new["metadata"][name + "_counts"] = dict(counts)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(new, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
