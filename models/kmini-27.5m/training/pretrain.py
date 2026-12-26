"""KMINI 27.5M masked language modeling on segmented text batches."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from model import Config, Pretrainer, param_groups, save_folder


def pad(rows, value, T=None):
    T = T or -(-max(map(len, rows)) // 8) * 8          # a multiple of 8: fewer distinct shapes, better matrix kernels
    out = np.full((len(rows), T), value, dtype=np.int64)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r[:T]
    return torch.from_numpy(out)


class Stream(torch.utils.data.Dataset):
    """Batch i of a stream, tokenized and masked; the masks depend only on (seed, i)."""

    def __init__(self, folder, a):
        self.folder, self.a = folder, a
        self.batches = np.load(folder / "batches.npy")
        self.ready = False
        self.late_from = float("inf")

    def __len__(self):
        return len(self.batches)

    def _open(self):
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(str(self.a.tokenizer))
        self.tk.enable_truncation(self.a.max_len)
        self.tk.no_padding()
        self.ready = True

    def texts(self, i):
        a, b, _, n = self.batches[i]
        with open(f"{self.folder}/text.txt", "rb") as fh:
            fh.seek(a)
            out = fh.read(b - a).decode("utf-8").split("\n")[:-1]
        assert len(out) == n, (i, len(out), n)
        return out

    def __getitem__(self, i):
        if not self.ready:
            self._open()
        texts = self.texts(i)
        enc = self.tk.encode_batch(texts)
        ids = pad([e.ids for e in enc], 0)
        attn = ids != 0
        rng = np.random.default_rng([self.a.seed, int(i), 17])
        rate = self.a.mask_late if getattr(self.a, "mask_late", 0) and i >= self.late_from else self.a.mask_rate
        m = torch.from_numpy(rng.random(ids.shape) < rate) & (ids >= Config.n_special) & attn
        out = {"ids": ids.masked_fill(m, Config.mask), "labels": ids.masked_fill(~m, -100), "attn": attn,
               "tokens": int(attn.sum())}
        if not m.any():
            raise ValueError(f"No masked targets in batch {i}. Increase the batch token limit.")
        return out


class SegStream(Stream):
    """Access each batch by its global index, including on resume."""
    def __init__(self, folder, a, per, n):
        self.folder, self.a = folder, a
        self.per, self.n, self.ready, self.cache = per, n, False, {}
        self.late_from = float("inf")

    def __len__(self):
        return self.n

    def segment(self, s):
        if s not in self.cache:
            d = self.folder / f"seg-{s:04d}"
            self.cache = {s: (d, np.load(d / "batches.npy"))}
        return self.cache[s]

    def texts(self, i):
        d, batches = self.segment(int(i) // self.per)
        a, b, _, n = batches[int(i) % self.per]
        with open(f"{d}/text.txt", "rb") as fh:
            fh.seek(a)
            out = fh.read(b - a).decode("utf-8").split("\n")[:-1]
        assert len(out) == n, (i, len(out), n)
        return out


def to(b, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in b.items()}


def lr_at(step, total, a):
    warm = max(1, int(a.warmup * total))
    if step < warm:
        return a.lr * (step + 1) / warm
    start = int((1 - a.decay) * total)
    if step < start:
        return a.lr
    return a.lr * max(0.0, (total - step) / max(1, total - start))


def losses(model, b, device):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        h = model.enc(b["ids"], b["attn"])
        sel = b["labels"] != -100
        logits = model.mlm_logits(h[sel]).float()
        gold = b["labels"][sel]
        return F.cross_entropy(logits, gold), (logits.argmax(-1) == gold).float().mean()


@torch.no_grad()
def measure(model, val, device):
    model.eval()
    pairs = [losses(model, to(val[i], device), device) for i in range(len(val))]
    model.train()
    return {k: round(torch.stack(items).mean().item(), 5)
            for k, items in zip(("val_mlm", "val_mlm_acc"), zip(*pairs))}


def train(a, config=None):
    if min(a.tokens, a.accum, a.log_every, a.save_every, a.measure_every, a.keep_every) < 1:
        raise ValueError("Budgets and intervals must be positive")
    smeta = json.loads((a.stream / "segments.json").read_text())
    complete = json.loads((a.stream / "DONE").read_text())
    if smeta["tokenizer_sha256"] != hashlib.sha256(a.tokenizer.read_bytes()).hexdigest():
        raise ValueError("Stream and tokenizer differ")
    a.max_len = smeta["max_len"]
    first = np.load(a.stream / "seg-0000/batches.npy")
    total = math.ceil(a.tokens / (a.accum * float(first[:, 2].mean())))
    if total * a.accum > complete["batches"]:
        raise ValueError("Prepare more batches or lower --tokens")
    trainset = SegStream(a.stream, a, smeta["per_segment"], total*a.accum)
    trainset.late_from = int((1 - a.decay)*total) * a.accum
    val = Stream(a.stream / "val", a)
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No compatible GPU. Use --device cpu for the example.")
    torch.manual_seed(a.seed)
    model = Pretrainer(config or Config()).to(a.device)
    opt = torch.optim.AdamW(param_groups(model, .01), lr=a.lr, betas=(.9, .98), eps=1e-6)
    about = dict(arm="mlm", config=asdict(model.c), steps=total, stream_meta=smeta, seed=a.seed,
                 accum=a.accum, lr=a.lr, warmup=a.warmup, decay=a.decay, mask_rate=a.mask_rate,
                 mask_late=a.mask_late, mask_late_from_batch=trainset.late_from, tokens_planned=a.tokens,
                 parameters=sum(p.numel() for p in model.enc.parameters()))
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    state, step, seen = out/"state.pt", 0, 0
    if (out/"DONE").exists():
        raise ValueError("This run has already finished")
    if state.exists():
        saved = torch.load(state, weights_only=True, map_location="cpu")
        if saved["about"] != about:
            raise ValueError("Run settings changed. Use a fresh output directory.")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        step, seen = saved["step"], saved["seen"]
        del saved
        # A crash can leave log records newer than the durable state.
        log = out/"log.jsonl"
        if log.exists():
            with log.open() as src, (out/"log.part").open("w") as dst:
                for line in src:
                    if line.endswith("\n") and json.loads(line)["step"] <= step:
                        dst.write(line)
            os.replace(out/"log.part", log)
    elif any(out.iterdir()):
        raise ValueError("Output directory is nonempty and has no recovery state")
    (out/"about.json").write_text(json.dumps(about, indent=2))
    loader = torch.utils.data.DataLoader(trainset, batch_size=None, sampler=range(step*a.accum, total*a.accum),
                                          num_workers=a.workers, pin_memory=a.device == "cuda")
    model.train()
    opt.zero_grad(set_to_none=True)
    t0, tok0 = time.monotonic(), seen
    sums = [0., 0., 0., 0]
    with (out/"log.jsonl").open("a") as log:
        def record(**values):
            line = json.dumps(dict(step=step, tokens=seen, **values), allow_nan=False)
            print(line, file=log, flush=True)
            print(line, flush=True)

        for micro, batch in enumerate(loader, start=step*a.accum+1):
            b = to(batch, a.device)
            loss, acc = losses(model, b, a.device)
            (loss / a.accum).backward()
            seen += b["tokens"]
            sums[0] += loss.item()
            sums[1] += acc.item()
            sums[3] += 1
            if micro % a.accum:
                continue
            lr = lr_at(step, total, a)
            for group in opt.param_groups:
                group["lr"] = lr
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            sums[2] += norm.item()*a.accum
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == total:
                mlm, accuracy, gn = [round(x/sums[3], 5) for x in sums[:3]]
                record(of=total, lr=lr, mlm=mlm, loss=mlm, mlm_acc=accuracy, gnorm=gn,
                       tok_s=round((seen-tok0)/(time.monotonic()-t0)))
                t0, tok0, sums = time.monotonic(), seen, [0., 0., 0., 0]
            if step % a.measure_every == 0 or step == total:
                record(**measure(model, val, a.device))
            if step % a.keep_every == 0:
                save_folder(model, str(out/f"step-{step:07d}"), a.tokenizer, dict(about, step=step, tokens_seen=seen))
            if step % a.save_every == 0 or step == total or step == a.stop_at:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, seen=seen, about=about),
                           out/"state.pt.part")
                os.replace(out/"state.pt.part", state)
            if step == a.stop_at and step < total:
                return
    save_folder(model, str(out/"final"), a.tokenizer, dict(about, step=step, tokens_seen=seen))
    (out/"DONE").write_text(f"{step} steps, {seen} tokens\n")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stream", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--tokens", default=50_000_000_000, type=int)
    p.add_argument("--workers", default=4, type=int)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--warmup", type=float, default=.01)
    p.add_argument("--decay", type=float, default=.2)
    p.add_argument("--mask-rate", type=float, default=.30)
    p.add_argument("--mask-late", type=float, default=.15)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--measure-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--keep-every", type=int, default=20000)
    p.add_argument("--stop-at", type=int, help="save and exit at this step, leaving the full schedule intact")
    return p.parse_args(argv)


if __name__ == "__main__":
    train(arguments())
