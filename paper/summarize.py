"""Recompute the sealed desktop results for the released KMINI 2.4M selector."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COUNTS = ("present", "absent", "correct_pick", "wrong_pick", "missed", "false_accept")


def read(name, key):
    rows = {}
    with (ROOT / name).open(encoding="utf-8", newline="") as src:
        for record in csv.DictReader(src):
            label = record[key]
            row = {k: int(record[k]) for k in COUNTS}
            if label in rows or min(row.values()) < 0:
                raise ValueError(f"{name}: invalid counts or repeated key {label}")
            p, n = row["present"], row["absent"]
            if not p or not n or row["false_accept"] > n:
                raise ValueError(f"{name}: invalid support for {label}")
            if row["correct_pick"] + row["wrong_pick"] + row["missed"] != p:
                raise ValueError(f"{name}: positive counts do not sum to support for {label}")
            rows[label] = row
    return rows


def metrics(row):
    p, n, correct, wrong, missed, false = (row[k] for k in COUNTS)
    return (correct / p, wrong / p, missed / p, false / n, (wrong + false) / (p + n),
            (correct + n - false) / (p + n))


def main():
    domains = read("domains.csv", "domain")
    policies = read("thresholds.csv", "threshold")
    default = policies["0.3938"]
    if {k: sum(row[k] for row in domains.values()) for k in COUNTS} != default:
        raise ValueError("Domain counts do not sum to the release at the default threshold")
    if any((row["present"], row["absent"]) != (8228, 7990) for row in policies.values()):
        raise ValueError("The three policies must share the sealed core rows")
    print("Group          Correct    Wrong     Miss False accept Wrong action Accuracy (%)")
    for group in (domains, policies):
        for label, row in group.items():
            c, w, m, f, a, d = (100 * value for value in metrics(row))
            print(f"{label:13} {c:8.2f} {w:8.2f} {m:8.2f} {f:12.2f} {a:12.2f} {d:8.2f}")
    errors = default["missed"] + default["wrong_pick"] + default["false_accept"]
    print(f"Errors at the default threshold: {errors}")
    print(f"Share due to false accepts: {default['false_accept']/errors:.2%}")
    print(f"Banking share of false accepts: {domains['banking']['false_accept']/default['false_accept']:.2%}")


if __name__ == "__main__":
    main()
