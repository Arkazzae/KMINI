"""Reproduce the two-seed Stage A extraction protocol on one saved checkpoint."""
import argparse
from collections import defaultdict
from pathlib import Path
import random

import torch

from data import Few, questions, spans
import reference as ref
from report import atomic, encode


def datasets(root):
    def describe(k, intent, rng):
        return rng.choice(ref.ALIAS.get(k, []) + [ref.pretty(k)])
    mas = list(ref.rows_of("massive_en", root))
    m = ref.Source([r for r in mas if r["split"] == "train"], describe)
    p = ref.Source([r for r in ref.rows_of("presto_en", root) if r["split"] == "train"], describe)
    known = [(n,r["words"],ref.pretty(k),spans(r,k),k)
             for n,r in enumerate(r for r in mas if r["split"] == "test")
             for k in sorted(set(m.schema.get(r["intent"], [])) | {s for s,_,_ in r["spans"]})]
    groups, val = defaultdict(list), []
    for r in ref.rows_of("snips", root):
        r["spans"] = [s for s in r["spans"] if s[0] in ref.SNIPS[r["intent"]]]
        if r["split"] == "validate":
            val.append(r)
        elif r["split"] == "train_full":
            groups[r["intent"]].append(r)
    if not known or len(val) != 700 or len(groups) != 7:
        raise ValueError("Check MASSIVE test and SNIPS train_full and validate splits")
    return [(m,.5),(p,.5)], known, questions(val), groups


def measure(checkpoint, sources, known, new, groups, seed, device):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = ref.Extractor(str(checkpoint), device).to(device)
    ref.train(model, sources, 1500, rng)
    result = dict(seed=seed, known=ref.read(model,known), new=ref.read(model,new))
    # Restart the sampler per intent to match the original evaluation.
    subset = [r for rows in groups.values() for r in random.Random(seed).sample(rows, 50)]
    mix = [(Few(subset), .7)] + [(s, w*.3) for s,w in sources]
    ref.train(model, mix, 375, rng, scale=.5)
    result["tuned350"] = ref.read(model,new)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    a = p.parse_args()
    if a.checkpoint.resolve() in a.out.resolve().parents:
        p.error("Use a separate output directory")
    splits = datasets(a.sources)
    a.out.mkdir(parents=True, exist_ok=False)
    results = []
    for seed in (1,2):
        result = measure(a.checkpoint, *splits, seed, a.device)
        atomic(a.out/f"probe-s{seed}.json",encode(result)+"\n")
        results.append(result)
    print({k: sum(row[k]["whole_json"] for row in results)/2 for k in ("known","new","tuned350")})
