"""Verify the BFCL tables for the ten primary systems from the published flags."""

import argparse
import csv
import io
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
from with_time import suite

SYSTEMS = {
    "kmini": "KMINI 40M",
    "n2": "Needle 2",
    "n3-20": "Needle 3",
    "lfm230": "LFM2.5 230M",
    "granite": "Granite 4.0",
    "lfm350": "LFM2.5 350M",
    "hammer": "Hammer 2.1",
    "qwen25": "Qwen2.5 0.5B",
    "qwen": "Qwen3 0.6B",
    "xlam": "xLAM-1b-fc-r",
}
INDEX = json.loads((suite.DATA / "index.json").read_bytes())


def original(tag):
    root = DATA if tag in ("n2", "n3-20") else suite.DATA
    obj = json.loads((root / f"{tag}.json").read_bytes())
    suite.validate(obj, INDEX)
    list(suite.summary(tag, obj, INDEX))
    return obj


def table(path, rows, write):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.getvalue().encode())
    else:
        assert path.read_bytes() == buf.getvalue().encode(), f"Mismatch in {path}"


def scores(tag, obj):
    r = obj["results"]["bfcl_v3"]
    counts = dict(id=tag, model=SYSTEMS[tag], fitted_values=obj["metadata"]["params"])
    cats = INDEX["bfcl_v3"]["categories"]

    def aggregate(condition, key):
        groups = suite.SLICES["bfcl_v3"][("live_" if key == "live" else "") + condition]
        picked = [
            (s, int(y)) for c, s, y in zip(cats, r["status"], r["ok"], strict=True) if c in groups
        ]
        return Counter(s for s, _ in picked), sum(y for _, y in picked)

    for key, n, k in [("live", 1311, 882), ("selected", 2061, 1122)]:
        p, good = aggregate("call", key)
        a, correct = aggregate("no_call", key)
        assert p.total() == n and a.total() == k and correct == a["A"]
        counts.update(
            {
                f"{key}_calls_{n}": good,
                f"{key}_wrong_calls": p["C"] - good,
                f"{key}_missed_calls": p["A"],
                f"{key}_positive_errors": p["E"],
                f"{key}_correct_abstentions_{k}": correct,
                f"{key}_false_calls": a["C"],
                f"{key}_negative_errors": a["E"],
                f"{key}_correct_{n + k}": good + correct,
                f"{key}_percent": f"{100 * (good + correct) / (n + k):.2f}",
            }
        )
    return counts


def paired(a, b):
    rows = []
    for scope in ("live_multiple", "live_simple", "live_irrelevance"):
        totals = Counter()
        for i, group in enumerate(INDEX["bfcl_v3"]["categories"]):
            if scope == group:
                mask = (a["status"][i] == "C", b["status"][i] == "C")
                totals[mask] += 1
                totals[mask, "a"] += int(a["ok"][i])
                totals[mask, "b"] += int(b["ok"][i])
        for mask, label in [
            ((True, True), "both"),
            ((True, False), "KMINI only"),
            ((False, True), "Needle only"),
            ((False, False), "neither"),
        ]:
            rows.append(
                dict(
                    category=scope,
                    proposed=label,
                    requests=totals[mask],
                    kmini_correct=totals[mask, "a"],
                    needle3_correct=totals[mask, "b"],
                )
            )
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    records = {key: original(key) for key in SYSTEMS}
    summary = [scores(k, v) for k, v in records.items()]
    joint = paired(*(records[k]["results"]["bfcl_v3"] for k in ("kmini", "n3-20")))
    assert sum(r["requests"] for r in joint) == 2193
    for i, col in [(0, "kmini_correct"), (2, "needle3_correct")]:
        assert sum(r[col] for r in joint) == summary[i]["live_correct_2193"]
    table(DATA / "bfcl.csv", summary, args.write)
    table(DATA / "live_proposals.csv", joint, args.write)
    print("Verified", len(summary), "systems and", len(joint), "paired groups.")
