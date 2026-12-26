"""Recompute the descriptive statistics in the KMINI 27.5M checkpoint snapshot using only the CSVs."""
import csv
from decimal import Decimal as D, ROUND_HALF_UP, getcontext
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = (1, 2)


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as src:
        return [{k: v if k == "field" else D(v) for k, v in row.items()}
                for row in csv.DictReader(src)]


def score(rows, name, seeds=SEEDS):
    return mean(row[f"{name}_{s}"] for row in rows for s in seeds)


def verify(rows, fields):
    if [r["step"] for r in rows] != list(range(20_000, 260_001, 20_000)):
        raise ValueError("Expected the 13 checkpoints in the December snapshot")
    if any(a["tokens"] >= b["tokens"] for a, b in zip(rows, rows[1:])):
        raise ValueError("Token counts must increase")
    if len(fields) != 25 or len(set(r["field"] for r in fields)) != 25 or sum(
            r["gold"] for r in fields) != 1237:
        raise ValueError("Expected 1,237 gold values across 25 fields")
    for r in rows:
        if not (0 <= r["val_mlm_acc"] <= 1 and r["val_mlm"] > 0):
            raise ValueError("Invalid validation metrics")
        for s in SEEDS:
            for k in ("new_em", "em", "precision", "recall", "f1"):
                x = r[f"{k}_{s}"]
                if not 0 <= x <= 100:
                    raise ValueError(k)
                if k.endswith("em") and round(round(x * 7) / D(7), 1) != x:
                    raise ValueError("EM inconsistent with 700 sentences")
    for r in fields:
        for s in SEEDS:
            if not (0 <= r[f"seen_{s}"] <= r["gold"] and 0 <= r[f"f1_{s}"] <= 100):
                raise ValueError(r["field"])


def main():
    getcontext().rounding = ROUND_HALF_UP
    rows, fields = read("checkpoints.csv"), read("fields.csv")
    verify(rows, fields)
    print("step    tokens(B)   MLM loss   EM before    EM 1    EM 2   EM mean   span F1")
    for r in rows:
        print(f'{r["step"]:6} {r["tokens"]/10**9:10.2f} {r["val_mlm"]:10.5f}'
              f' {score([r], "new_em"):11.2f} {r["em_1"]:7.1f} {r["em_2"]:7.1f}'
              f' {score([r], "em"):9.2f} {score([r], "f1"):9.2f}')
    print("\nMetric              20-80k    200-260k     Change")
    for label, fn in [
        ("MLM loss", lambda g: mean(r["val_mlm"] for r in g)),
        ("Mask accuracy %", lambda g: 100 * mean(r["val_mlm_acc"] for r in g)),
        ("EM before", lambda g: score(g, "new_em")),
        ("EM after", lambda g: score(g, "em")),
        ("EM seed 1", lambda g: score(g, "em", (1,))),
        ("EM seed 2", lambda g: score(g, "em", (2,))),
        ("EM absolute gap", lambda g: mean(abs(r["em_1"]-r["em_2"]) for r in g)),
        ("Precision", lambda g: score(g, "precision")),
        ("Recall", lambda g: score(g, "recall")),
        ("Span F1", lambda g: score(g, "f1")),
    ]:
        a, b = fn(rows[:4]), fn(rows[-4:])
        print(f"{label:17} {a:8.4f} {b:11.4f} {b-a:+10.4f}")
    print("\nField at 260k           Gold     Train 1/2   Seen 1/2   F1 mean")
    for r in fields:
        print(f'{r["field"]:23} {r["gold"]:4} {r["train_1"]:7}/{r["train_2"]:<4}'
              f' {r["seen_1"]:5}/{r["seen_2"]:<4} {score([r], "f1"):9.2f}')


if __name__ == "__main__":
    main()
