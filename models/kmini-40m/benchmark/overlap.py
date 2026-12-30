"""Aggregate text-overlap check. Requires access to the separate training archives."""

import argparse, sys, json, re, unicodedata, hashlib
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from suite import DATA, MANIFEST, SLICES, digest


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def keys(text):
    t = normalize(text)
    return (("verbatim", text), ("normalized", t), ("numbers_masked", re.sub(r"\d+", "#", t)))


def audit(requests, archives):
    index = json.loads((DATA / "index.json").read_bytes())
    match = defaultdict(list)
    for k in MANIFEST:
        assert digest(requests[k]) == MANIFEST[k]["input_sha256"]
        for i, r in enumerate(requests[k]):
            for x in keys(r["text"]):
                match[x].append((k, i))
    totals = {}
    hits = defaultdict(set)
    for path in archives:
        assert path.is_file()
        sha = hashlib.sha256()
        n = 0
        with path.open("rb") as f:
            for line in f:
                sha.update(line)
                if not line.strip():
                    continue
                q = json.loads(line)["text"]
                assert isinstance(q, str)
                n += 1
                for item in keys(q):
                    if item in match:
                        hits[item[0]].update(match[item])
        h = sha.hexdigest()
        if h in totals:
            assert totals[h] == n
        totals[h] = n
    summary = {}
    for key, splits in SLICES.items():
        categories = index[key]["categories"]
        for split, allowed in splits.items():
            items = {(key, i) for i, c in enumerate(categories) if c in allowed}
            info = {"requests": len(items)}
            for name, _ in keys(""):
                info[name] = len(hits[name].intersection(items))
            summary[f"{key}/{split}"] = info
    return dict(archives_by_sha256=totals, tests=summary, unicode=unicodedata.unidata_version)


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("archives", nargs="+", type=Path, help="Training JSONL files with a text field")
    args = ap.parse_args()
    obj = audit(json.loads(args.input.read_bytes()), args.archives)
    with args.out.open("x") as out:
        json.dump(obj, out, indent=2, sort_keys=True)
    print(len(obj["archives_by_sha256"]), sum(obj["archives_by_sha256"].values()), obj["tests"])


if __name__ == "__main__":
    main()
