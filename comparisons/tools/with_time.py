"""Add Mobile Actions' supplied timestamp and weekday to the user request."""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "models/kmini-40m/benchmark"))
import suite

CLOCK = re.compile(
    r"^Current date and time given in YYYY-MM-DDTHH:MM:SS format: "
    r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\nDay of week is (\w+)\b"
)
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


CLOCK_HASH = "3caadd437d1af2d083d2b8c9d30975e7bd345d1646e0d7e9d5457b8af3d6a838"


def validate_inputs(cases, clock):
    expected = (
        {"mobile": CLOCK_HASH}
        if clock
        else {k: v["input_sha256"] for k, v in suite.MANIFEST.items()}
    )
    assert set(cases) == set(expected)
    for dataset, rows in cases.items():
        assert suite.digest(rows) == expected[dataset]
        assert all(set(r) == {"text", "tools"} for r in rows)


def timed(cache):
    suite.fetch_raw(cache, fetch=False)
    rows = []
    with (cache / "mobile/dataset.jsonl").open(encoding="utf-8") as f:
        for record in map(json.loads, f):
            if record["metadata"] != "eval":
                continue
            messages = record["messages"]
            (user,) = [m["content"] for m in messages if m["role"] == "user"]
            (dev,) = [m["content"] for m in messages if m["role"] == "developer"]
            stamp, weekday = CLOCK.match(dev).groups()
            assert DAYS[datetime.fromisoformat(stamp).weekday()] == weekday
            rows.append(
                dict(
                    text=f"Now: {stamp} {weekday}\nUser: {user}",
                    tools=[t["function"] for t in record["tools"]],
                )
            )
    assert len(rows) == 961 and suite.digest(rows) == CLOCK_HASH
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=suite.HERE / "cache")
    args = ap.parse_args()
    rows = timed(args.cache)
    print(suite.digest(rows))
    with args.out.open("x", encoding="utf-8") as f:
        json.dump({"mobile": rows}, f, ensure_ascii=False)
