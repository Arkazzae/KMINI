"""A paired comparison. Never treat a partial run as a finished experiment."""
from collections import defaultdict
from statistics import mean
import csv
import io
import json
import os


def atomic(path, content):
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def exact(result, phase='after'):
    return 100 * result[phase]['correct'] / result[phase]['rows']


def report(out, seeds):
    groups = defaultdict(dict)
    correct = {}
    for path in sorted(out.glob('*/*/s*/score.json')):
        x = json.loads(path.read_text())
        cp, arm, seed = x['checkpoint'], x['arm']['name'], x['seed']
        groups[(cp, arm)][seed] = x
        with (path.parent/'predictions.jsonl').open() as f:
            matched = {r['index'] for r in map(json.loads,f) if r['ok']}
        if len(matched) != x['after']['correct']:
            raise ValueError(f"Prediction count mismatch for {path}")
        correct[cp, arm, seed] = matched
    lines = ["# KMINI 27.5M development results", "",
             "Before and after refer to adaptation on SNIPS. Exact match requires every selected field to be correct. "
             "Changes are in percentage points relative to base on the same examples and seed. "
             "The more arm uses 1,400 examples and all other arms use 350.", "",
             "| Checkpoint | Arm | Runs | Before | After | F1 after | Change | Change by seed |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    fields = io.StringIO()
    changes = io.StringIO()
    pairs = csv.writer(changes)
    pairs.writerow(['checkpoint','arm','seed','gained_rows','lost_rows','net_rows','delta_pp'])
    table = csv.writer(fields)
    table.writerow(['checkpoint','arm','seed','slot','f1','tp','fp','fn','missing','spurious','boundary','other'])
    for (cp, arm), by in sorted(groups.items()):
        for s, r in sorted(by.items()):
            for k, vals in sorted(r['after']['fields'].items()):
                table.writerow([cp,arm,s,k,r['after']['slots'][k]] +
                               [vals.get(b, 0) for b in ('tp','fp','fn','missing','spurious','boundary','other')])
        base = groups.get((cp, 'base'), {})
        if set(by) != set(seeds) or set(base) != set(seeds):
            lines.append(f"| {cp} | {arm} | {len(by)}/{len(seeds)} | — | — | — | — | incomplete |")
            continue
        for s in seeds:
            if (by[s]['dev_id'], by[s]['streams'], by[s]['source_id'], by[s]['encoder_id']) != (
                    base[s]['dev_id'], base[s]['streams'], base[s]['source_id'], base[s]['encoder_id']):
                raise ValueError("Incompatible runs")
            if arm != 'more' and by[s]['subset_id'] != base[s]['subset_id']:
                raise ValueError("Wrong few-shot subset")
        delta = [exact(by[s]) - exact(base[s]) for s in seeds]
        for s, d in zip(seeds, delta):
            now, before = correct[cp, arm, s], correct[cp, 'base', s]
            pairs.writerow([cp,arm,s,len(now-before),len(before-now),len(now)-len(before),round(d,4)])
        lines.append(f"| {cp} | {arm} | {len(by)}/{len(seeds)} | " +
                     f"{mean(exact(r,'before') for r in by.values()):.2f}% | " +
                     f"{mean(exact(r) for r in by.values()):.2f}% | " +
                     f"{mean(r['after']['f1'] for r in by.values()):.2f} | {mean(delta):+.2f} | " +
                     ", ".join(f"{z:+.2f}" for z in delta) + " |")
    lines += ["", "See paired.csv for gains and losses on individual sentences and fields.csv for slot errors. "
              "Each predictions.jsonl lists gold and predicted word spans. End offsets are exclusive."]
    atomic(out / 'fields.csv', fields.getvalue())
    atomic(out / 'paired.csv', changes.getvalue())
    atomic(out / 'report.md', '\n'.join(lines)+'\n')
    return '\n'.join(lines)
