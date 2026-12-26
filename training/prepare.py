"""Make a public example split from CLINC150 and optionally HWU64."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from model import norm_text


def clinc(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    for split in ("train", "val", "test"):
        for text, intent in data[split] + data["oos_" + split]:
            yield split, "clinc", text, intent if intent != "oos" else None


def hwu(path):
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            text = row["answer"].strip()
            if row["status"] not in ("null", "") or text == "null":
                continue
            # Keep duplicates together, independent of file order.
            digest = hashlib.sha256(norm_text(text).encode()).digest()
            split = "val" if int.from_bytes(digest[:4], "big") % 10 == 0 else "train"
            yield split, "hwu", text, row["scenario"] + "_" + row["intent"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinc", type=Path, required=True, help="CLINC150 data_full.json")
    parser.add_argument("--hwu", type=Path, help="HWU64 semicolon-separated annotations")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(clinc(args.clinc))
    if args.hwu:
        rows.extend(hwu(args.hwu))
    held = {norm_text(t) for split, _, t, _ in rows if split != "train"}
    groups, labels = defaultdict(list), defaultdict(dict)
    for split, pool, text, key in rows:
        if split != "train" or not norm_text(text) or norm_text(text) in held:
            continue
        groups[pool, key].append(text)
        if key:
            labels[pool][key] = key.replace("_", " ")
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as fh:
        for (pool, key), texts in groups.items():
            r = {"key": None, "utterances": texts}
            if key:
                r.update(key=f"{pool}/{key}", pool=pool, labels=[labels[pool][key]])
            print(json.dumps(r), file=fh)
    with (args.out / "exclude.jsonl").open("w", encoding="utf-8") as fh:
        for text in sorted(held):
            print(json.dumps({"text": text}), file=fh)

    rng = random.Random(1)
    n = 0
    with (args.out / "val.jsonl").open("w", encoding="utf-8") as fh:
        for split, pool, text, key in rows:
            if split != "val" or not norm_text(text) or (key and key not in labels[pool]):
                continue
            other = [v for k, v in labels[pool].items() if k != key]
            k = rng.randint(2, 6)
            options = rng.sample(other, k)
            print(json.dumps({"text": text, "options": options, "target": None}), file=fh)
            n += 1
            if key:
                target = rng.randrange(k)
                options[target] = labels[pool][key]
                print(json.dumps({"text": text, "options": options, "target": target}), file=fh)
                n += 1
    print(f"{sum(map(len, groups.values()))} training requests, {n} validation menus")


if __name__ == "__main__":
    main()
