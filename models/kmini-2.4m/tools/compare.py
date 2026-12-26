#!/usr/bin/env python3
"""Compares outputs of the C runtime (host program or board log) with the Python reference.

  python3 tools/compare.py reference.jsonl output.jsonl [--threshold 0.39]

reference.jsonl: one object per line with "line" (the input), "probs" and "choice".
output.jsonl:    the runtime's answers to those lines, in the same order.
"""
import json
import sys


def main(argv):
    ref = [json.loads(x) for x in open(argv[1], encoding="utf-8")]
    out = [json.loads(x) for x in open(argv[2], encoding="utf-8") if x.startswith("{") and '"trace"' not in x]
    threshold = float(argv[argv.index("--threshold") + 1]) if "--threshold" in argv else None
    if len(out) != len(ref):
        print(f"rows differ: reference {len(ref)}, output {len(out)}")
    n = min(len(ref), len(out))
    errors = worst = 0
    worst_row = None
    picks = decisions = clear = clear_same = 0
    total = 0.0
    for r, o in zip(ref[:n], out[:n]):
        if "error" in o:
            errors += 1
            continue
        d = max(abs(a - b) for a, b in zip(r["probs"], o["probs"]))
        total += d
        if d > worst:
            worst, worst_row = d, r["line"]
        best = max(range(len(r["probs"])), key=lambda i: r["probs"][i])
        top = sorted(r["probs"], reverse=True)
        if len(top) == 1 or top[0] - top[1] > 0.01:        # ignore ties between near-equal options
            clear += 1
            clear_same += o["best"] == best
        picks += o["best"] == best
        if threshold is not None:
            decisions += (max(o["probs"]) >= threshold) == (max(r["probs"]) >= threshold)
    done = n - errors
    print(f"rows {n}, errors {errors}")
    print(f"largest probability difference {worst:.5f} (mean {total / max(done, 1):.6f})")
    if worst_row:
        print(f"  at: {worst_row[:120]}")
    print(f"same best option {picks}/{done}; where the reference's lead is over 0.01: {clear_same}/{clear}")
    if threshold is not None:
        print(f"same act/none decision at {threshold}: {decisions}/{done}")


if __name__ == "__main__":
    main(sys.argv)
