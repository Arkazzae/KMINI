"""Score one private prediction file or audit the public tables. Python 3.12."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "models/kmini-40m/benchmark"))
import suite

PEERS = ("n3-6", "n2", "n3-7", "n3-20")


def score(path, cache, out):
    obj = json.loads(path.read_bytes())
    labels, _, index = suite.prepare(cache)
    record = suite.score(labels, obj)
    for key, result in obj["results"].items():
        if "suppressed" in result:
            record["results"][key]["suppressed"] = result["suppressed"]
    suite.validate(record, index)
    with out.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    for row in suite.summary(out.stem, record, index):
        if not row[4].startswith("category_"):
            print(*row[3:])


def coverage(records, index):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "id",
            "dataset",
            "split",
            "n",
            "calls",
            "abstentions",
            "errors",
            "abstentions_with_suppressed_calls",
        ]
    )
    for model, record in records.items():
        suite.validate(record, index)
        for key, spec in suite.SLICES.items():
            r = record["results"][key]
            status, cats = r["status"], index[key]["categories"]
            bits = r.get("suppressed", "")
            assert len(status) == len(cats) == len(r["ok"])
            assert r["input"] == index[key]["input"] == suite.MANIFEST[key]["input_sha256"]
            assert set(r["ok"]) <= {"0", "1"}
            assert not bits or (set(bits) <= {"0", "1"} and len(bits) == len(status))
            for split, group in spec.items():
                ids = [i for i, c in enumerate(cats) if c in group]
                events = "".join(status[i] for i in ids)
                count = sum(status[i] == "A" and bits[i] == "1" for i in ids) if bits else ""
                writer.writerow(
                    [model, key, split, len(ids), *(events.count(k) for k in "CAE"), count]
                )
    return buf.getvalue()


def tables(folder, write):
    def read(path):
        return json.loads(path.read_bytes())

    index = read(suite.DATA / "index.json")
    records = {"kmini": read(suite.DATA / "kmini.json")}
    for name in PEERS:
        records[name] = read(folder / f"{name}.json")
    assert [r["metadata"]["params"] for r in records.values()] == [
        39996339,
        33047733,
        45000000,
        50287525,
        121021910,
    ]
    controls = {}
    for model in ("kmini", "n3-6", "n3-7"):
        normalized = read(folder / ("norm-" + model + ".json"))
        assert normalized["results"] == records[model]["results"]
        assert normalized["metadata"]["types"] == "normalized"
        controls[model] = normalized
    for dataset in suite.MANIFEST:
        assert len({c["metadata"][dataset + "_adapted_sha256"] for c in controls.values()}) == 1
    files = {
        "responses.csv": coverage(records, index),
        "scores.csv": suite.csv_text(records, index),
        "paired.csv": suite.pairs_csv(records, index),
    }
    for name, value in files.items():
        path = folder / name
        if write:
            with path.open("x", encoding="utf-8") as f:
                f.write(value)
        else:
            assert path.read_text() == value, name
    print("Checked all splits for", ", ".join(records))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--cache", type=Path, default=suite.HERE / "cache")
    ap.add_argument("--build", type=Path)
    args = ap.parse_args()
    if args.score and args.out and not args.build:
        score(args.score, args.cache, args.out)
    elif not args.score and not args.out:
        tables(args.build or HERE / "data", bool(args.build))
    else:
        ap.error("Use --score with --out, or --build, or no arguments.")
