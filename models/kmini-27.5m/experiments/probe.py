"""One controlled diagnostic on an in-memory copy of an encoder."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import random

import torch

import reference as ref
from data import Few, fingerprint


@dataclass(frozen=True)
class Arm:
    name: str
    n: int = 350
    lr: float = 2e-4
    frozen: bool = False


BASE = Arm('base')
ARMS = (BASE, Arm('more', n=1400), Arm('slow', lr=5e-5), Arm('frozen', frozen=True))
MARKS = Arm('marks')


def evaluate(model, rows, asks):
    """Use the original exact match. Also retain offsets to inspect individual errors."""
    records = [dict(index=i, intent=r['intent'], gold={}, predicted={}) for i, r in enumerate(rows)]
    errors = defaultdict(Counter)

    def save(i, slot, gold, pred):
        row = records[i]
        row["gold"][slot] = sorted(gold)
        row["predicted"][slot] = sorted(pred)
        c = errors[slot]
        c["tp"] += len(gold & pred)
        c["fp"] += len(pred - gold)
        c["fn"] += len(gold - pred)
        if gold == pred:
            return
        if not gold:
            c["spurious"] += 1
        elif not pred:
            c["missing"] += 1
        elif any(a < d and c_ < b for a, b in gold - pred for c_, d in pred - gold):
            c["boundary"] += 1
        else:
            c["other"] += 1

    score = ref.read(model, asks, collect=save)
    groups = defaultdict(Counter)
    for r in records:
        if set(r['gold']) != set(ref.SNIPS[r['intent']]):
            raise RuntimeError("Incomplete evaluation")
        r['ok'] = r['gold'] == r['predicted']
        groups[r["intent"]]["correct"] += int(r['ok'])
        groups[r["intent"]]["rows"] += 1
    score.update(correct=sum(r['ok'] for r in records), fields=dict(errors), intents=dict(groups))
    if round(100 * score['correct'] / len(rows), 1) != score['whole_json']:
        raise RuntimeError("Exact-match cross-check failed")
    return score, records


def trial(folder, arm, seed, data, device, *, marks=None, steps=(1500, 375), n=64):
    # Independent streams for model init, few-shot subset, base order and tuning order.
    # All arms for a given seed and checkpoint use the same stream identifiers.
    streams = dict(init=1000+seed, subset=seed, base=2000+seed, tune=3000+seed)
    torch.manual_seed(streams['init'])
    model = ref.Extractor(str(folder), device).to(device)
    model.lr = arm.lr
    if arm.frozen:
        model.enc.requires_grad_(False)
    first = data.base
    if arm == MARKS:
        if marks is None:
            raise ValueError("Missing reviewed marks")
        # Replace half the pairs instead of spending more optimizer steps.
        first = [(s, w / 2) for s, w in data.base] + [(marks, .5)]
    a = ref.train(model, first, steps[0], random.Random(streams['base']), n=n)
    before, initial = evaluate(model, data.dev, data.dev_questions)
    subset = data.subset(seed, arm.n)
    mix = [(Few(subset), .7)] + [(s, .3*w) for s, w in data.base]
    b = ref.train(model, mix, steps[1], random.Random(streams['tune']), n=n, scale=.5)
    after, final = evaluate(model, data.dev, data.dev_questions)
    result = dict(streams=streams, subset_id=fingerprint(subset), before=before, after=after,
                  last_batch_loss=[a, b], trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    # No utterance contents in logs. Recover words from the deterministic dev split by index.
    for r, old in zip(final, initial):
        r["before"] = old["predicted"]
    return result, final
