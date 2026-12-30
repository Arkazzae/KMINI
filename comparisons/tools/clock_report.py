"""Score local files or audit the paired Mobile Actions tables without weights."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_balance import DATA, INDEX, SYSTEMS, original, table
from multi_calls import conditions, subset
from with_time import CLOCK_HASH, suite, timed

OUT = DATA / "clock"
SPLITS = {"all": "COM", "single": "CO", "calendar": "C", "other_single": "O", "multi": "M"}
CONDITIONS = ("without", "with")


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def prepare(cache):
    labels, inputs, idx = suite.prepare(cache)
    assert idx == INDEX
    cases = conditions(timed(cache))
    assert cases["without"] == inputs["mobile"]
    rows = labels["mobile"]
    groups = "".join(
        "M"
        if r["cannot"]
        else "C"
        if r["key"]["calls"][0]["name"] == "create_calendar_event"
        else "O"
        for r in rows
    )
    multi = {k: suite.digest(subset(v)) for k, v in cases.items()}
    return rows, dict(groups=groups, multi_input=multi), cases["with"]


def pack(raw, answers):
    result = {
        k: raw[k]
        for k in ("input", "prompt_sha256", "raw_generation_sha256", "suppressed")
        if k in raw
    }
    return dict(
        result,
        output_sha256=suite.digest(answers),
        errors=dict(Counter(p["error"] for p in answers if p["error"])),
    )


def match_list(row, pred):
    if pred["error"]:
        return False, False
    expected = [suite.canonical(c) for c in row["key"]["calls"]]
    got = [suite.canonical(c) for c in pred["calls"]]
    return sorted(expected) == sorted(got), expected == got


def multi_flags(rows, raw):
    answers = raw["output"]
    pairs = [match_list(r, p) for r, p in zip(rows, answers, strict=True)]
    return dict(
        pack(raw, answers),
        ok="".join(str(int(y)) for y, _ in pairs),
        ordered="".join(str(int(y)) for _, y in pairs),
        status="".join("E" if p["error"] else "C" if p["calls"] else "A" for p in answers),
    )


def clock_collision(row, inp, answer):
    """Descriptive check for a timestamp matching the clock instead of the target."""
    if answer["error"] or not answer["call"] or answer["call"]["name"] != "create_calendar_event":
        return False
    now = inp["text"].split(" ", 2)[1]
    expected = row["key"]["calls"][0]["arguments"]["datetime"]
    return now != expected and answer["call"]["arguments"].get("datetime") == now


def space_only(row, answer):
    """Check a single differing separator without changing the model output or the score."""
    if answer["error"] or not answer["call"]:
        return False
    expected = row["key"]["calls"][0]
    stamp = expected["arguments"]["datetime"]
    if stamp[10:11] != "T":
        return False
    alt = dict(
        expected, arguments=dict(expected["arguments"], datetime=stamp[:10] + " " + stamp[11:])
    )
    return suite.canonical(alt) == suite.canonical(answer["call"])


def score(tag, folder, rows, index, inputs):
    replay = read(folder / f"{tag}-time.json")
    assert set(replay["results"]) == {"mobile"}
    raw = replay["results"]["mobile"]
    assert raw["input"] == CLOCK_HASH
    answers = raw["output"]
    flags = dict(
        pack(raw, answers),
        ok="".join(str(int(suite.correct(r, p))) for r, p in zip(rows, answers, strict=True)),
        status="".join(
            "E" if p["error"] else "C" if p["call"] is not None else "A" for p in answers
        ),
    )
    assert suite.digest(inputs) == CLOCK_HASH
    flags["calendar_collision"] = "".join(
        str(int(clock_collision(r, i, p)))
        for g, r, i, p in zip(index["groups"], rows, inputs, answers, strict=True)
        if g == "C"
    )
    flags["calendar_space_only"] = "".join(
        str(int(space_only(r, p)))
        for g, r, p in zip(index["groups"], rows, answers, strict=True)
        if g == "C"
    )
    obj = dict(metadata=replay["metadata"], single_adapter=flags)
    if tag != "kmini":
        full = read(folder / f"{tag}-multi.json")
        assert full["tag"] == tag and set(full["results"]) == set(CONDITIONS)
        obj["multi_workers"] = full["workers"]
        obj["multi"] = {}
        for k, result in full["results"].items():
            assert result["input"] == index["multi_input"][k]
            obj["multi"][k] = multi_flags(subset(rows), result)
    return obj


def check_record(r, digest, n, multi=False):
    assert r["input"] == digest
    for field in ("output_sha256", "prompt_sha256", "raw_generation_sha256"):
        if field in r:
            assert re.fullmatch("[0-9a-f]{64}", r[field])
    assert len(r["ok"]) == len(r["status"]) == n
    assert set(r["status"]) <= set("ACE") and set(r["ok"]) <= set("01")
    assert r["status"].count("E") == sum(r["errors"].values())
    assert all(y == "0" or s == "C" for y, s in zip(r["ok"], r["status"], strict=True))
    if multi:
        assert len(r["ordered"]) == n and set(r["ordered"]) <= set("01")
        assert all(y <= z for y, z in zip(r["ordered"], r["ok"], strict=True))


def combined(tag, obj, idx):
    base = original(tag)
    fields = ["model", "revision", "params"]
    if tag == "kmini":
        fields.append("config_sha256")
    elif tag in ("n2", "n3-20"):
        fields += [
            "engine",
            "max_new_tokens",
            "library",
            "precision",
            "weights_sha256" if tag == "n3-20" else "engine_sha256",
        ]
    else:
        fields += ["files", "limit", "batch", "budget", "context"]
    for field in fields:
        assert base["metadata"][field] == obj["metadata"][field], (tag, field)
    check_record(obj["single_adapter"], CLOCK_HASH, 961)
    assert ("multi" in obj) == (tag != "kmini")
    pairs = {}
    for key, single in zip(
        CONDITIONS, [base["results"]["mobile"], obj["single_adapter"]], strict=True
    ):
        # The release adapter reserves a zero for every multi-call row.
        # Replace those placeholders with the full-list audit, never the better of two runs.
        multi = obj.get("multi", {}).get(key)
        if multi:
            check_record(multi, idx["multi_input"][key], 321, True)
        values = []
        j = 0
        for g, y, status in zip(idx["groups"], single["ok"], single["status"], strict=True):
            ordered = y
            if g == "M":
                assert y == "0"
                if multi:
                    y, ordered, status = (multi[k][j] for k in ("ok", "ordered", "status"))
                j += 1
            values.append((int(y), int(ordered), int(status == "E")))
        assert j == 321
        pairs[key] = values
    return pairs


def summarize(tag, obj, idx):
    assert suite.digest(idx) == "01d8892237b14f0d11973a66e93afe2ba469cda66ff9355eb10736a27a3d990f"
    groups = idx["groups"]
    assert Counter(groups) == Counter(C=134, O=506, M=321)
    assert all(
        (g == "M") == (c == "multi")
        for g, c in zip(groups, INDEX["mobile"]["categories"], strict=True)
    )
    answers = combined(tag, obj, idx)
    flags = obj["single_adapter"]["calendar_collision"]
    spaces = obj["single_adapter"]["calendar_space_only"]
    for field in (flags, spaces):
        assert len(field) == 134 and set(field) <= set("01")
    calendar = [v for g, v in zip(groups, answers["with"], strict=True) if g == "C"]
    for field in (flags, spaces):
        assert all(
            f == "0" or (not v[0] and not v[2]) for f, v in zip(field, calendar, strict=True)
        )
    prior = [v for g, v in zip(groups, answers["without"], strict=True) if g == "C"]
    space_losses = sum(v[0] for f, v in zip(spaces, prior, strict=True) if f == "1")
    for name, mask in SPLITS.items():
        subset_rows = [
            (a, b)
            for g, a, b in zip(groups, answers["without"], answers["with"], strict=True)
            if g in mask
        ]
        n = len(subset_rows)
        mix = Counter((a[0], b[0]) for a, b in subset_rows)
        gains, losses = mix[0, 1], mix[1, 0]
        before, after = losses + mix[1, 1], gains + mix[1, 1]
        yield dict(
            id=tag,
            model=SYSTEMS[tag],
            split=name,
            requests=n,
            without=before,
            with_clock=after,
            without_pct=f"{100 * before / n:.2f}",
            with_pct=f"{100 * after / n:.2f}",
            change_pp=f"{100 * (after - before) / n:.2f}",
            both=mix[1, 1],
            improved=gains,
            regressed=losses,
            neither=mix[0, 0],
            errors_without=sum(a[2] for a, b in subset_rows),
            errors_with=sum(b[2] for a, b in subset_rows),
            ordered_without=sum(a[1] for a, b in subset_rows),
            ordered_with=sum(b[1] for a, b in subset_rows),
            calendar_clock_matches_in_error=flags.count("1") if name == "calendar" else "",
            calendar_space_only=spaces.count("1") if name == "calendar" else "",
            calendar_space_regressions=space_losses if name == "calendar" else "",
        )


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=suite.HERE / "cache")
    ap.add_argument("--score", type=Path, help="Local directory with prediction files")
    ap.add_argument("--out", type=Path, help="New directory for rebuilt flags and table")
    args = ap.parse_args()
    if bool(args.out) != bool(args.score):
        ap.error("Use --score with --out, or no arguments to audit published flags")
    folder = args.out or OUT
    if args.score:
        folder.mkdir(parents=True)
        rows, idx, inputs = prepare(args.cache)
        save(folder / "index.json", idx)
        for tag in SYSTEMS:
            save(folder / f"{tag}.json", score(tag, args.score, rows, idx, inputs))
    idx = read(folder / "index.json")
    records = []
    for tag in SYSTEMS:
        obj = read(folder / f"{tag}.json")
        records.extend(summarize(tag, obj, idx))
    table(folder / "mobile.csv", records, bool(args.score))
    print(
        "Verified", len(SYSTEMS), "systems on 640 single and 321 multi-call requests per condition."
    )


if __name__ == "__main__":
    main()
