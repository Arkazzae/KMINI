"""Compare four extraction recipes on copies of a completed encoder."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json
import time

import torch

from data import Dataset, Marks, digest, fingerprint
from probe import ARMS, MARKS, trial
from report import atomic, encode, report

HERE = Path(__file__).resolve().parent
SEEDS = (1, 2, 3)


def load(path):
    return json.loads(path.read_text())


def identify(run, cp):
    d = run / cp
    about = load(d/'about.json')
    expected = load(run/'about.json')['steps'] if cp == 'final' else int(cp.split('-')[1])
    if about['step'] != expected:
        raise ValueError(f"Step mismatch for {cp}")
    if digest(d/'tokenizer.json') != about['stream_meta']['tokenizer_sha256']:
        raise ValueError(f"Tokenizer mismatch for {cp}")
    return {f: digest(d/f) for f in ('encoder.safetensors', 'config.json', 'about.json')}


def source_id(root):
    files = sorted(HERE.glob('*.py')) + [HERE.parent/'training/model.py']
    files += [root/s/'data.jsonl' for s in ('snips','massive_en','presto_en')]
    return fingerprint([digest(p) for p in files])


def run_jobs(cps, data, marks, out, run, src, device):
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('No GPU available. For CPU use --device cpu.')
    out.mkdir(exist_ok=True, parents=True)
    if (out/'source.txt').exists() and (out/'source.txt').read_text().strip() != src:
        raise RuntimeError('Inputs changed. Keep these results and use a new versioned output folder.')
    atomic(out/'source.txt', src+'\n')
    arms = ARMS + ((MARKS,) if marks else ())
    for cp in cps:
        encoder_id = identify(run, cp)
        for seed in SEEDS:
            for arm in arms:
                path = out/cp/arm.name/f's{seed}'
                path.mkdir(parents=True, exist_ok=True)
                score, pred = path/'score.json', path/'predictions.jsonl'
                cfg = dict(device=device, arm=asdict(arm), checkpoint=cp, seed=seed, dev_id=data.dev_id,
                           source_id=src, encoder_id=encoder_id,
                           marks_id=marks.sha if arm == MARKS else None)
                if score.is_file():
                    old = load(score)
                    if any(old[k] != v for k,v in cfg.items()) or digest(pred) != old['predictions_sha256']:
                        raise RuntimeError(f"Refusing to overwrite incompatible result {path}")
                    print('Already complete:', path, flush=True)
                    continue
                print('Starting', cp, seed, arm.name, flush=True)
                start = time.monotonic()
                result, rows = trial(run/cp, arm, seed, data, device, marks=marks)
                atomic(pred, ''.join(encode(r)+'\n' for r in rows))
                result.update(cfg, seconds=round(time.monotonic()-start, 1), predictions_sha256=digest(pred))
                atomic(score, encode(result)+'\n')
                report(out, SEEDS)
                print('Finished', cp, seed, arm.name, result['after']['whole_json'], '%', flush=True)
                if device == "cuda":
                    torch.cuda.empty_cache()
    print(report(out, SEEDS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "run"])
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--full", action="store_true", help="add checkpoints 20000 and 240000")
    parser.add_argument("--marks", type=Path, help="reviewed text and span pairs")
    a = parser.parse_args()
    if not (a.run/"DONE").is_file():
        parser.error("Use a completed pretraining run")
    if a.action == "run" and not a.out:
        parser.error("Supply --out for run")
    if a.out and (a.out.resolve() == a.run.resolve() or a.run.resolve() in a.out.resolve().parents):
        parser.error("Keep the results outside the pretraining run")
    cps = ("final","step-0020000","step-0240000") if a.full else ("final",)
    ds = Dataset(a.sources)
    print(ds.check(SEEDS))
    m = Marks(a.marks, ds.protected) if a.marks else None
    if m:
        print(dict(m.counts))
    for cp in cps:
        print(cp, identify(a.run, cp)["encoder.safetensors"][:12])
    if a.action == "run":
        run_jobs(cps, ds, m, a.out, a.run, source_id(a.sources), a.device)


if __name__ == "__main__":
    main()
