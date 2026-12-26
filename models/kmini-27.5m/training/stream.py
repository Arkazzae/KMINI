"""Length-bucketed token batches in numbered segments. Text, byte offsets and batch sizes stay on disk."""
import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import random
import time
from tokenizers import Tokenizer
from passages import SENT, norm_key, exclusions, guard_id

READ_BUF = 16 << 20

class Source:
    """Endless passages of one source: files in a seeded order, lines through a seeded shuffle buffer, a new order each epoch.
    part="val" reads only the reserved lines, part="train" everything else; `skip` holds norm_keys that never go in.
    `guard` (the protected keys) is checked again at passage preparation: the whole passage and every piece SENT splits it into. The cut
    checks the sentences of the document, but a paragraph that ends without a full stop runs into the next one in the joined passage,
    and that joined piece was never checked; `dropped` counts what this catches, as lines are read, so it includes the lines
    waiting in the shuffle buffer (`buffer` lines ahead of what has been taken)."""

    def __init__(self, folder, reserved, name, seed, part="train", skip=frozenset(), buffer=200_000, guard=None):
        self.reserved = reserved
        self.files = sorted(glob.glob(f"{folder}/{name}-[0-9][0-9][0-9].txt"))
        assert self.files, f"no passages for {name}"
        self.name, self.seed, self.part, self.skip, self.guard = name, seed, part, skip, guard
        self.buffer = min(buffer, self.reserved) if part == "val" else buffer
        self.dropped = 0
        self.it = self._lines()

    def _file(self, f):
        first = f == self.files[0]
        with open(f, encoding="utf-8", buffering=READ_BUF) as fh:
            for i, line in enumerate(fh):
                if self.part == "val" and (not first or i >= self.reserved):
                    return
                if self.part == "train" and first and i < self.reserved:
                    continue
                t = line.rstrip("\n")
                k = norm_key(t) if self.skip or self.guard else None
                if self.skip and k in self.skip:
                    continue
                if self.guard and (k in self.guard or any(norm_key(s) in self.guard for s in SENT.split(t))):
                    self.dropped += 1
                    continue
                yield t

    def _lines(self):
        epoch = 0
        while True:
            rng = random.Random(f"{self.seed}:{self.name}:{self.part}:{epoch}")
            files = self.files[:] if self.part == "train" else self.files[:1]
            rng.shuffle(files)
            buf = []
            for f in files:
                for t in self._file(f):
                    buf.append(t)
                    if len(buf) >= self.buffer:
                        j = rng.randrange(len(buf))
                        buf[j], buf[-1] = buf[-1], buf[j]
                        yield buf.pop()
            rng.shuffle(buf)
            if not buf:
                raise ValueError(f"No usable rows for {self.name} ({self.part})")
            yield from buf
            epoch += 1

    def take(self, n):
        return [next(self.it) for _ in range(n)]


class Writer:
    def __init__(self, d, keys=True):
        os.makedirs(d, exist_ok=True)
        self.d, self.fh, self.rows, self.at = d, open(f"{d}/text.txt.part", "wb"), [], 0
        self.keys, self.want_keys = set(), keys
        self.n_rows = self.n_tok = 0

    def batch(self, texts, tokens):
        if self.want_keys:
            self.keys.update(norm_key(t) for t in texts)
        data = ("\n".join(texts) + "\n").encode("utf-8")
        self.fh.write(data)
        self.rows.append((self.at, self.at + len(data), tokens, len(texts)))
        self.at += len(data)
        self.n_rows += 1
        self.n_tok += tokens

    def close(self, meta):
        import numpy as np
        self.fh.close()
        os.replace(f"{self.d}/text.txt.part", f"{self.d}/text.txt")
        np.save(f"{self.d}/batches.npy", np.array(self.rows, dtype=np.int64).reshape(-1, 4))
        with open(f"{self.d}/meta.json", "w") as fh:
            json.dump(dict(meta, batches=len(self.rows), tokens=int(sum(r[2] for r in self.rows))), fh, indent=1)


def fill(writer, src, mix, tk, cap, rng, stop):
    """Batches into `writer` until stop(writer) holds. Each chunk of about 64 batches keeps every source at its share of tokens,
    is sorted by length so that rows of one batch are alike, and goes out in a seeded random order."""
    taken, carry, t0 = {k: 0 for k in mix}, [], time.time()
    writer.taken = taken            # read by SegSink: tokens taken by source so far, written into each segment's meta
    while True:
        chunk, ctoks = carry, sum(n for _, n in carry)
        while ctoks < 64 * cap:
            total = sum(taken.values()) or 1
            k = max(mix, key=lambda s: mix[s] * total - taken[s])
            texts = src[k].take(512)
            lens = [len(e.ids) for e in tk.encode_batch(texts)]
            taken[k] += sum(lens)
            chunk += list(zip(texts, lens))
            ctoks += sum(lens)
        chunk.sort(key=lambda x: x[1])
        batches, cur = [], []
        for t, n in chunk:
            if cur and (len(cur) + 1) * n > cap:
                batches.append(cur)
                cur = []
            cur.append((t, n))
        carry = cur
        rng.shuffle(batches)
        for b in batches:
            writer.batch([t for t, _ in b], sum(n for _, n in b))
            if stop(writer):
                return taken
        if writer.n_rows % 2000 < len(batches):
            print(f"{writer.d}: {writer.n_tok / 1e6:.0f}M tokens, {writer.n_rows} batches, {time.time() - t0:.0f}s", flush=True)



class SegSink:
    """Segments of exactly `per` batches, NAME/seg-0000/ and on, each written whole (seg-XXXX.part, then renamed), so that training
    can start on the first while the builder goes on. A segment that exists is regenerated without being written: a builder that
    was stopped is started again with the same arguments and continues where it was."""

    def __init__(self, out, per, meta):
        self.out, self.per, self.meta, self.d = out, per, meta, out
        self.n_rows = self.n_tok = 0
        self.seg = 0
        self._open()

    def _dir(self):
        return f"{self.out}/seg-{self.seg:04d}"

    def _open(self):
        self.in_seg, self.w = 0, None
        if not os.path.exists(f"{self._dir()}/meta.json"):
            if os.path.exists(self._dir() + ".part"):
                raise FileExistsError(self._dir() + ".part")
            self.w = Writer(self._dir() + ".part", keys=False)

    def batch(self, texts, tokens):
        if self.w:
            self.w.batch(texts, tokens)
        self.in_seg += 1
        self.n_rows += 1
        self.n_tok += tokens
        if self.in_seg == self.per:
            self._close()
            self.seg += 1
            self._open()

    def _close(self):
        if self.w:
            # cumulative since the start, counted as texts are taken into a chunk (so up to one chunk ahead of the written batches);
            # the difference between two segments' values is the mix of the batches between them
            self.w.close(dict(self.meta, segment=self.seg, tokens_taken_by_source_so_far=dict(getattr(self, "taken", {})),
                              protected_dropped_so_far={k: s.dropped for k, s in getattr(self, "srcs", {}).items()}))
            os.replace(self._dir() + ".part", self._dir())
            dropped = {k: s.dropped for k, s in self.srcs.items()} if getattr(self, "srcs", None) else {}
            print(f"{time.strftime('%H:%M:%S')} {self._dir()} written: {self.w.n_rows} batches, {self.w.n_tok / 1e6:.0f}M tokens; "
                  f"{self.n_tok / 1e9:.2f}B in all; protected passages dropped so far {dropped}", flush=True)

    def finish(self):
        if self.in_seg:
            self._close()                                   # the last segment may be shorter
        elif self.w:
            import shutil
            self.w.fh.close()
            shutil.rmtree(self._dir() + ".part", ignore_errors=True)


def build(folder, tok, out, keys, budget=51_500_000_000, cap=32768, max_len=256,
          per=20000, n_val=24, reserved=20000, seed=1):
    if min(budget, cap, max_len, per, n_val, reserved) < 1 or cap < max_len:
        raise ValueError("Invalid batch or stream limits")
    mix = {"fwedu": .5, "fw": .495, "short": .005}
    totals = json.loads((folder/"totals.json").read_text())
    if guard_id(keys) != totals["guard"]:
        raise ValueError("Use the same exclusions for passages and stream")
    out.mkdir(parents=True, exist_ok=True)
    tk = Tokenizer.from_file(str(tok))
    tk.enable_truncation(max_len)
    tk.no_padding()
    spec = dict(budget=budget, mix=mix, batch=cap, max_len=max_len, seed=seed, per_segment=per,
                passages=str(folder.resolve()), tokenizer_sha256=hashlib.sha256(tok.read_bytes()).hexdigest(),
                guard=guard_id(keys), val_lines_per_source=reserved, val_batches=n_val)
    manifest = out / "segments.json"
    if manifest.exists() and json.loads(manifest.read_text()) != spec:
        raise ValueError("Output directory belongs to another configuration")
    manifest.write_text(json.dumps(spec, indent=2))
    if (out/'DONE').is_file():
        return
    if not (out/'val/meta.json').exists():
        val = Writer(str(out/'val'))
        vsrc = {k: Source(folder, reserved, k, seed, "val", guard=keys) for k in mix}
        fill(val, vsrc, mix, tk, cap, random.Random(f"{seed}:val"), lambda w: w.n_rows >= n_val)
        val.close(dict(spec, part="val"))
    held = frozenset(norm_key(t) for t in (out/'val/text.txt').read_text(encoding="utf-8").splitlines())
    sink = SegSink(str(out), per, dict(spec, val_texts_kept_out_of_train=len(held)))
    tsrc = {k: Source(folder, reserved, k, seed, "train", held, guard=keys) for k in mix}
    sink.srcs = tsrc
    fill(sink, tsrc, mix, tk, cap, random.Random(f"{seed}:batches"), lambda s: s.n_tok >= budget)
    sink.finish()
    (out/'DONE').write_text(json.dumps(dict(batches=sink.n_rows, tokens=sink.n_tok)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--passages", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exclude", type=Path, action="append", required=True)
    p.add_argument("--budget", type=int, default=51_500_000_000)
    a = p.parse_args()
    build(a.passages, a.tokenizer, a.out, exclusions(a.exclude), a.budget)
