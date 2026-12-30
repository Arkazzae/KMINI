"""Rebuild inputs, score raw predictions or check the published aggregates."""

from collections import Counter
import argparse, csv, hashlib, io, json, os, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from predict import digest
from scorer import load_bfcl, bfcl_problems, exec_problems, is_call

DATA = HERE / "data"
MANIFEST = json.loads((HERE / "datasets.json").read_bytes())
MODELS = ("kmini", "smol", "lfm230", "granite", "lfm350", "hammer", "qwen25", "qwen", "xlam")
SLICES = {
    "bfcl_v3": {
        "call": [
            "simple",
            "multiple",
            "exec_simple",
            "exec_multiple",
            "live_simple",
            "live_multiple",
        ],
        "no_call": ["irrelevance", "live_irrelevance"],
        "live_call": ["live_simple", "live_multiple"],
        "live_no_call": ["live_irrelevance"],
    },
    "mobile": {"call": ["single"]},
}


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(value):
    return json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    )


def fetch_raw(cache, fetch):
    for suite, spec in MANIFEST.items():
        for name, cfg in spec["files"].items():
            path = cache / suite / name
            if fetch and not path.exists():
                url = f"https://huggingface.co/datasets/{spec['dataset']}/resolve/{spec['revision']}/{name}"
                path.parent.mkdir(parents=True, exist_ok=True)
                for attempt in range(3):
                    try:
                        with urllib.request.urlopen(url, timeout=100) as stream:
                            blob = stream.read(80 * 1024**2)
                        if hashlib.sha256(blob).hexdigest() != cfg["sha256"]:
                            raise ValueError(f"Unexpected file content at {url}")
                        with path.open("xb") as f:
                            f.write(blob)
                        break
                    except OSError:
                        if attempt == 2:
                            raise
                        time.sleep(2**attempt)
            if not path.exists() or file_hash(path) != cfg["sha256"]:
                raise ValueError(
                    f"Missing or modified file {path}. Check the cache and run with --fetch."
                )


def load_mobile(raw):
    with (raw / "dataset.jsonl").open(encoding="utf-8") as f:
        for index, line in enumerate(f):
            r = json.loads(line)
            if r["metadata"] != "eval":
                continue
            users = [m["content"] for m in r["messages"] if m["role"] == "user"]
            assert len(users) == 1
            tools = [t["function"] for t in r["tools"]]
            calls = []
            for msg in r["messages"]:
                for item in msg.get("tool_calls") or []:
                    c = item["function"]
                    args = c.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args)
                    calls.append(
                        dict(
                            name=c["name"],
                            arguments={k: v for k, v in args.items() if v is not None},
                        )
                    )
            assert calls
            yield dict(
                text=users[0],
                tools=tools,
                id=f"mobile-actions:eval:{index}",
                rule="equal",
                key={"calls": calls},
                cannot=len(calls) > 1,
                category="single" if len(calls) == 1 else "multi",
            )


def prepare(cache, fetch=False):
    fetch_raw(cache, fetch)
    labels = {
        "bfcl_v3": list(load_bfcl(cache / "bfcl_v3")),
        "mobile": list(load_mobile(cache / "mobile")),
    }
    inputs, idx = {}, {}
    for key, rows in labels.items():
        inputs[key] = [dict(text=r["text"], tools=r["tools"]) for r in rows]
        sig = digest(inputs[key])
        assert sig == MANIFEST[key]["input_sha256"], (key, sig)
        idx[key] = dict(input=sig, categories=[r["category"] for r in rows])
        print(key, len(rows), sig, Counter(idx[key]["categories"]))
    return labels, inputs, idx


def correct(row, pred):
    if pred["error"] or row["cannot"]:
        return False
    call = pred["call"]
    if not is_call(row):
        return call is None
    if call is None:
        return False
    if row["rule"] == "equal":
        return canonical(call) == canonical(row["key"]["calls"][0])
    check = {"bfcl": bfcl_problems, "exec": exec_problems}[row["rule"]]
    return call["name"] == row["key"]["name"] and not check(call["arguments"], row["key"])


def score(labels, obj):
    out = {"metadata": obj["metadata"], "results": {}}
    for key, rows in labels.items():
        r = obj["results"][key]
        assert r["input"] == MANIFEST[key]["input_sha256"]
        answers = r["output"]
        ok = "".join("1" if correct(row, p) else "0" for row, p in zip(rows, answers, strict=True))
        out["results"][key] = dict(
            input=r["input"],
            ok=ok,
            output_sha256=digest(answers),
            errors=dict(Counter(p["error"] for p in answers if p["error"])),
            status="".join(
                "E" if p["error"] else "C" if p["call"] is not None else "A" for p in answers
            ),
        )
    return out


def summary(key, record, index):
    m = record["metadata"]
    for suite, spec in SLICES.items():
        result = record["results"][suite]
        assert result["input"] == index[suite]["input"] == MANIFEST[suite]["input_sha256"]
        bits = result["ok"]
        categories = index[suite]["categories"]
        assert len(bits) == len(categories) and set(bits) <= {"0", "1"}
        assert "1" not in [b for b, c in zip(bits, categories) if c == "multi"]
        groups = dict(spec)
        if suite == "bfcl_v3":
            groups.update({f"category_{c}": [c] for c in dict.fromkeys(categories)})
        for label, selection in groups.items():
            items = [b for b, c in zip(bits, categories) if c in selection]
            hits, n = items.count("1"), len(items)
            yield [key, m["model"], m["params"], suite, label, hits, n, f"{100 * hits / n:.2f}"]


def csv_text(records, index):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow("id model parameters dataset split correct total percent".split())
    for key, r in records.items():
        writer.writerows(summary(key, r, index))
    return buffer.getvalue()


def pairs_csv(records, index):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        ["peer", "dataset", "split", "n", "both_correct", "only_kmini", "only_peer", "both_missed"]
    )
    for peer, r in records.items():
        if peer == "kmini":
            continue
        for key, spec in SLICES.items():
            a = records["kmini"]["results"][key]["ok"]
            b = r["results"][key]["ok"]
            cat = index[key]["categories"]
            for name, group in spec.items():
                pairs = Counter(x + y for x, y, c in zip(a, b, cat, strict=True) if c in group)
                w.writerow(
                    [
                        peer,
                        key,
                        name,
                        sum(pairs.values()),
                        *(pairs[p] for p in ("11", "10", "01", "00")),
                    ]
                )
    return buf.getvalue()


def validate(record, index):
    for key in MANIFEST:
        result = record["results"][key]
        statuses = result["status"]
        assert Counter(statuses)["E"] == sum(result["errors"].values())
        for ok, status, group in zip(result["ok"], statuses, index[key]["categories"], strict=True):
            assert status in {"C", "A", "E"}
            if group in SLICES[key].get("no_call", []):
                assert (ok == "1") == (status == "A")
            elif ok == "1":
                assert status == "C" and group != "multi"
        if "generation_status" in result:
            assert sum(result["generation_status"].values()) == len(statuses)


def audit():
    index = json.loads((DATA / "index.json").read_bytes())
    records = {k: json.loads((DATA / (k + ".json")).read_bytes()) for k in MODELS}
    for key, r in records.items():
        validate(r, index)
        for row in summary(key, r, index):
            if row[4] in ("call", "no_call", "live_call", "live_no_call"):
                print(*row[1:])
    for name, build in [("scores.csv", csv_text), ("paired.csv", pairs_csv)]:
        assert build(records, index).encode() == (HERE / name).read_bytes(), (
            f"{name} disagrees with the published bits"
        )
    print("All CSV entries match the published per-example results.")


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", action="store_true", help="Offline check of published totals")
    ap.add_argument("--cache", type=Path, default=HERE / "cache")
    ap.add_argument(
        "--fetch", action="store_true", help="Download pinned public data into the cache"
    )
    ap.add_argument("--prepare", type=Path, help="Create input JSON for predict.py or peers.py")
    ap.add_argument("--score", type=Path, help="Score locally generated predictions")
    ap.add_argument(
        "--compare", choices=MODELS, help="Compare decisions with the specified published row"
    )
    ap.add_argument("--out", type=Path, help="Write replay flags without raw text")
    args = ap.parse_args()
    if args.audit:
        audit()
        return
    labels, inputs, index = prepare(args.cache, args.fetch)
    assert index == json.loads((DATA / "index.json").read_bytes())
    if args.prepare:
        with args.prepare.open("x", encoding="utf-8") as dst:
            json.dump(inputs, dst, ensure_ascii=False, allow_nan=False)
    if args.score:
        r = score(labels, json.loads(args.score.read_bytes()))
        validate(r, index)
        if args.compare:
            ref = json.loads((DATA / (args.compare + ".json")).read_bytes())
            assert r["metadata"]["model"] == ref["metadata"]["model"]
            assert r["metadata"]["revision"] == ref["metadata"]["revision"]
        print(csv_text({args.compare or "run": r}, index), end="")
        if args.out:
            with args.out.open("x", encoding="utf-8") as dst:
                json.dump(r, dst, indent=2)
        if args.compare:
            ref = json.loads((DATA / (args.compare + ".json")).read_bytes())
            errors = 0
            for key, item in r["results"].items():
                n = sum(a != b for a, b in zip(item["ok"], ref["results"][key]["ok"], strict=True))
                print(key, n, "differences in correctness")
                errors += n
                same = item["output_sha256"] == ref["results"][key]["output_sha256"]
                print(key, "parsed-output hash matches", same)
            if errors:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
