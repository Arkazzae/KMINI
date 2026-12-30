"""Replay the released generative baselines with the Mobile Actions clock."""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "models/kmini-40m/benchmark"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import peers
import torch
import transformers

from with_time import suite, validate_inputs


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag", choices=suite.MODELS[2:])
    ap.add_argument("--model", type=Path, help="Local copy of pinned model files")
    ap.add_argument("--input", type=Path, required=True)
    opt = ap.add_mutually_exclusive_group(required=True)
    opt.add_argument("--out", type=Path)
    opt.add_argument("--prompts-only", action="store_true")
    args = ap.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    peers.checks()
    peers.lfm_checks()
    cases = json.loads(args.input.read_bytes())
    validate_inputs(cases, True)
    rows = cases["mobile"]
    original = [dict(r, text=r["text"].split("\nUser: ", 1)[1]) for r in rows]
    ref = json.loads((suite.DATA / f"{args.tag}.json").read_bytes())
    baseline = ref["results"]["mobile"]
    assert suite.digest(original) == baseline["input"]
    meta = ref["metadata"]
    engine = peers.Runner(args.tag, meta, args.model, args.prompts_only)
    assert suite.digest([engine.encode(r) for r in original]) == baseline["prompt_sha256"]
    prompts = [engine.encode(r) for r in rows]
    ph = suite.digest(prompts)
    print(args.tag, len(prompts), ph, flush=True)
    if args.prompts_only:
        return
    samples = engine.generate(prompts)
    output = []
    for triple in samples:
        parsed, _ = peers.decode_response(args.tag, triple)
        output.append(dict(call=parsed[1], error=parsed[2]))
    result = dict(
        input=suite.digest(rows),
        output=output,
        prompt_sha256=ph,
        raw_generation_sha256=suite.digest(samples),
    )
    actual = dict(
        meta,
        torch=torch.__version__,
        transformers=transformers.__version__,
        device=torch.cuda.get_device_name(),
        clock="dataset timestamp and weekday in user text",
    )
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(dict(results={"mobile": result}, metadata=actual), f, allow_nan=False)


if __name__ == "__main__":
    main()
