"""Count distinct target function identifiers against frozen per-request outcomes."""

import argparse
import csv
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "models/kmini-40m/benchmark"))
import suite


def names(cache):
    labels, _, index = suite.prepare(cache)
    assert index == json.loads((suite.DATA / "index.json").read_bytes())
    ids = {}
    for dataset, rows in labels.items():
        seen = {}
        ids[dataset] = []
        for row in rows:
            if row["category"] == "live_simple":
                assert len(row["tools"]) == 1
            if row["category"] == "live_multiple":
                assert 2 <= len(row["tools"]) <= 37
            if row["category"] not in suite.SLICES[dataset]["call"]:
                ids[dataset].append(None)
                continue
            name = row["key"]["name"] if dataset == "bfcl_v3" else row["key"]["calls"][0]["name"]
            assert name in {tool["name"] for tool in row["tools"]}
            ids[dataset].append(seen.setdefault(name, len(seen)))
    return ids


def count(ids):
    index = json.loads((suite.DATA / "index.json").read_bytes())
    kmini = json.loads((suite.DATA / "kmini.json").read_bytes())
    suite.validate(kmini, index)
    buf = io.StringIO()
    table = csv.writer(buf, lineterminator="\n")
    table.writerow(
        [
            "dataset",
            "split",
            "correct",
            "requests",
            "distinct_names_with_a_hit",
            "distinct_target_names",
        ]
    )
    for dataset, groups in suite.SLICES.items():
        positions = ids[dataset]
        hits = kmini["results"][dataset]["ok"]
        categories = index[dataset]["categories"]
        rows = list(zip(positions, hits, categories, strict=True))
        assert all((n is not None) == (cat in groups["call"]) for n, _, cat in rows)
        for split in ("call", "live_call"):
            if split not in groups:
                continue
            subset = [(n, b) for n, b, cat in rows if cat in groups[split]]
            successes = [n for n, bit in subset if bit == "1"]
            table.writerow(
                [
                    dataset,
                    split,
                    len(successes),
                    len(subset),
                    len(set(successes)),
                    len({n for n, _ in subset}),
                ]
            )
    return buf.getvalue()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cache", type=Path, help="Reconstruct name groups from the pinned input files."
    )
    ap.add_argument("--out", type=Path, help="Write both outputs to a new location.")
    args = ap.parse_args()
    published = HERE / "data"
    if args.out and not args.cache:
        ap.error("A fresh run needs --cache.")
    ids = (
        names(args.cache) if args.cache else json.loads((published / "name_ids.json").read_bytes())
    )
    files = {
        "name_ids.json": json.dumps(ids, separators=(",", ":")) + "\n",
        "names.csv": count(ids),
    }
    for key, value in files.items():
        if args.out:
            args.out.mkdir(exist_ok=True, parents=True)
            with (args.out / key).open("x", encoding="utf-8") as f:
                f.write(value)
        else:
            assert (published / key).read_text() == value, key
    print(files["names.csv"])
