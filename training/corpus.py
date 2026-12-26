"""Build the English corpus from GooAQ and C4 or embed a local corpus."""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from data import jsonl
from model import norm_text

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
_SENT = re.compile(r"(?<=[.!?])\s+")


def norm_key(text):
    return hashlib.sha1(norm_text(text).encode()).digest()[:8]


def keep(text):
    if not text.isascii() or not text.isprintable():
        return False
    n = len(text.split())
    return 2 <= n <= 24 and len(text.encode("utf-8")) <= 128


def rank(text):
    return hashlib.sha1(("distill|" + text).encode("utf-8")).hexdigest()


def gooaq(raw):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    repo = "sentence-transformers/gooaq"
    for name in sorted(f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")):
        path = hf_hub_download(repo, name, repo_type="dataset", local_dir=f"{raw}/gooaq")
        table = pq.read_table(path, columns=["question"])
        for q in table.column("question").to_pylist():
            yield q.strip()


def c4(raw, shards):
    from huggingface_hub import hf_hub_download
    for i in range(shards):
        name = f"en/c4-train.{i:05d}-of-01024.json.gz"
        path = hf_hub_download("allenai/c4", name, repo_type="dataset", local_dir=f"{raw}/c4")
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                for para in json.loads(line)["text"].split("\n"):
                    for sent in _SENT.split(para):
                        yield sent.strip()


def build(args):
    protected = {norm_key(r["text"]) for path in args.exclude for r in jsonl(path)}
    raw = args.out / "raw"
    seen, texts = set(), []
    for name, stream, limit in (("gooaq", gooaq(raw), args.gooaq), ("c4", c4(raw, args.shards), args.c4)):
        if not limit:
            continue
        part = []
        for t in stream:
            if not keep(t):
                continue
            k = norm_key(t)
            if k in seen or k in protected:
                continue
            seen.add(k)
            part.append(t)
        part.sort(key=rank)
        texts.extend(part[:limit])
        print(name, min(limit, len(part)), flush=True)
    if not texts:
        raise ValueError("no English corpus lines survived filtering")
    spans = []
    for t in sorted(texts, key=lambda t: rank("span|" + t))[:args.spans * 2]:
        words = t.split()
        h = int(rank("cut|" + t)[:8], 16)
        n = 1 + h % 4
        if len(words) <= n:
            continue
        start = (h >> 8) % (len(words) - n + 1)
        s = " ".join(words[start:start + n]).strip(".,;:!?\"'()")
        k = norm_key(s)
        if s and k not in seen and k not in protected and any(c.isalpha() for c in s):
            seen.add(k)
            spans.append(s)
        if len(spans) >= args.spans:
            break
    with (args.out / "corpus.txt").open("w", encoding="utf-8") as fh:
        for t in texts + spans:
            print(t, file=fh)
    print(f"{len(texts)} texts and {len(spans)} short spans")


def embed(name, texts, device):
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(name, device=str(device))
    vec = encoder.encode(texts, batch_size=512, show_progress_bar=False, convert_to_numpy=True,
                         normalize_embeddings=True)
    return torch.from_numpy(vec).float().to(device)


def encode(folder):
    from sentence_transformers import SentenceTransformer
    with (folder / "corpus.txt").open(encoding="utf-8") as fh:
        texts = [line.rstrip() for line in fh]
    if not texts or not all(texts):
        raise ValueError("provide a non-empty corpus with one text per line")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer(EMBEDDER, device=device)
    if device == "cuda":
        encoder.half()
    out = np.lib.format.open_memmap(folder / "vectors.npy", mode="w+", dtype=np.float16, shape=(len(texts), 384))
    chunk = 200000
    for i in range(0, len(texts), chunk):
        part = sorted(range(i, min(i + chunk, len(texts))), key=lambda j: len(texts[j]))
        vec = encoder.encode([texts[j] for j in part], batch_size=1024, show_progress_bar=False,
                             convert_to_numpy=True, normalize_embeddings=True)
        out[part] = vec.astype(np.float16)
        print(f"{min(i + chunk, len(texts))} of {len(texts)}", flush=True)
    out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("build")
    p.add_argument("--exclude", type=Path, action="append", required=True,
                   help="JSONL with held-out text fields, repeat for each split")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gooaq", type=int, default=2000000)
    p.add_argument("--c4", type=int, default=1500000)
    p.add_argument("--shards", type=int, default=2)
    p.add_argument("--spans", type=int, default=1000000)
    commands.add_parser("embed").add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        if min(args.gooaq, args.c4, args.spans, args.shards) < 0:
            parser.error("corpus sizes must be nonnegative")
        args.out.mkdir(parents=True, exist_ok=True)
        build(args)
    else:
        encode(args.corpus)


if __name__ == "__main__":
    main()
