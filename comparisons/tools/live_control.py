"""Replay the 1,311 BFCL Live calls on the stock Needle 3 with standardized type names."""

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from predict_needle import EXPORTS, parse, schema_types, suite


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    args = ap.parse_args()
    os.environ.update(CACTUS_TELEMETRY="0", DO_NOT_TRACK="1")
    assert not os.environ.get("CACTUS_NEEDLE_WEIGHTS")
    import cactus
    from cactus.agent import fetch

    assert cactus.__version__ == "4.4.2"
    assert suite.file_hash(Path(fetch.fetch_weights(3))) == EXPORTS[20][1]
    cactus.set_threads(3)

    key = "bfcl_v3"
    rows = json.loads(args.input.read_bytes())[key]
    assert suite.digest(rows) == suite.MANIFEST[key]["input_sha256"]
    index = json.loads((suite.DATA / "index.json").read_bytes())[key]["categories"]
    public = json.loads((HERE / "data/n3-20.json").read_bytes())["results"][key]
    original = json.loads(args.predictions.read_bytes())["results"][key]["output"]
    assert suite.digest(original) == public["output_sha256"]
    checked, changes = 0, []
    for i, (row, group) in enumerate(zip(rows, index, strict=True)):
        if group not in suite.SLICES[key]["live_call"]:
            continue
        try:
            with cactus.Cactus(
                tools=schema_types(row["tools"]), auto_date=False, stateless=True
            ) as model:
                result = parse(model.complete(row["text"], max_new_tokens=512))
        except (RuntimeError, ValueError, UnicodeError) as exc:
            result = {"call": None, "error": type(exc).__name__}
        if suite.digest(result) != suite.digest(original[i]):
            changes.append(i)
        checked += 1
        if checked % 200 == 0:
            print(checked, "checked,", len(changes), "changed", flush=True)
    print(checked, "checked,", len(changes), "changed")
    assert checked == 1311 and not changes, changes[:10]


if __name__ == "__main__":
    main()
