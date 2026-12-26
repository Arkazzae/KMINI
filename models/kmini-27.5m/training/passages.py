"""Cut local FineWeb Parquet files and short English lines into passage shards."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

MIN_W, MAX_W = 8, 192
FOLD = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": " - ", "\u2026": "...",
                      "\u00a0": " ", "\u2009": " ", "\u202f": " "})
SENT = re.compile(r"(?<=[.!?])\s+")
_TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def norm_key(s):
    s = unicodedata.normalize("NFKC", s).replace("\u2019", "'").lower()
    return hashlib.sha1(" ".join(_TOK.findall(s)).encode("utf-8")).hexdigest()[:16]

def guard_id(keys):
    """Which guard a file was made with: its size and a digest of its keys, so that a stale file shows at a glance."""
    return {"keys": len(keys), "sha256": hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()[:16]}


# ---------------------------------------------------------------- passages

EXTRA = frozenset([chr(c) for c in range(0xC0, 0x180) if c not in (0xD7, 0xF7)] + list("°€£¥¢×÷±µ§©®™½¼¾²³·¿¡"))


def good(s):
    """English text: ASCII plus Latin letters with accents ("café", "José") and the symbols of prices and units ("72°F", "€20")."""
    if not any(c.isalpha() for c in s) or not all(c.isascii() or c in EXTRA for c in s):
        return False
    return sum(c.isalnum() or c == " " for c in s) >= 0.8 * len(s)


def target(rng):
    return rng.randint(MIN_W, 24) if rng.random() < 0.3 else rng.randint(25, MAX_W)


def cut(doc, rng):
    """Consecutive good sentences of one document, joined up to a drawn length of 8 to 192 words. A bad sentence ends a passage."""
    out, cur, n, want = [], [], 0, target(rng)
    for para in doc.translate(FOLD).split("\n"):
        for s in SENT.split(para.strip()):
            s = " ".join(s.split())
            if not s:
                continue
            k = len(s.split())
            if k > MAX_W or not good(s):
                if n >= MIN_W:
                    out.append(cur)
                cur, n, want = [], 0, target(rng)
                continue
            if n and n + k > want:
                if n >= MIN_W:
                    out.append(cur)
                cur, n, want = [], 0, target(rng)
            cur.append(s)
            n += k
    if n >= MIN_W:
        out.append(cur)
    return out


def blocked(text, keys):
    return norm_key(text) in keys or any(norm_key(s) in keys for s in SENT.split(text))


def exclusions(files):
    keys = set()
    for path in files:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    text = json.loads(line)["text"] if path.suffix == ".jsonl" else line.strip()
                    if not text.strip():
                        raise ValueError(f"Empty exclusion in {path}")
                    keys.add(norm_key(text))
    return keys


def documents(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(2000, columns=["text"]):
            yield from batch.column(0).to_pylist()
    else:
        with path.open(encoding="utf-8") as src:
            yield from src


def prepare(inputs, out, keys):
    out.mkdir(parents=True, exist_ok=False)
    totals = {"guard": guard_id(keys), "max_words": MAX_W}
    for name, files in inputs.items():
        if not files or len(files) > 1000:
            raise ValueError(f"Expected 1 to 1000 shards for {name}")
        count = 0
        for i, path in enumerate(files):
            dst = out / f"{name}-{i:03d}.txt"
            rng = random.Random(dst.name)
            with dst.open("w", encoding="utf-8") as f:
                for doc in documents(path):
                    if name == "short":
                        t = " ".join((doc or "").translate(FOLD).split())
                        parts = [[t]] if 3 <= len(t.split()) <= MAX_W and good(t) else []
                    else:
                        parts = cut(doc or "", rng)
                    for group in parts:
                        text = " ".join(group)
                        if not blocked(text, keys) and not any(norm_key(s) in keys for s in group):
                            f.write(text + "\n")
                            count += 1
        if not count:
            raise ValueError(f"Empty source after filtering: {name}")
        totals[name] = count
    (out / "totals.json").write_text(json.dumps(totals, indent=2))
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fwedu", "fw", "short"):
        p.add_argument("--" + name, type=Path, nargs="+", required=True)
    p.add_argument("--exclude", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    prepare(dict(fwedu=a.fwedu, fw=a.fw, short=a.short), a.out, exclusions(a.exclude))
