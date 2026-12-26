"""WordPiece tokenizer with fixed markers, individual digits and normalized punctuation."""
from pathlib import Path
import argparse
import glob
import hashlib
import json
import os
import random
import string
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"[X{i}]" for i in range(11)]
VOCAB = 16384
SHARE = {"fwedu": 0.45, "fw": 0.35, "short": 0.20}   # of the lines it is learned from


# Typed text that the training text never holds, because passages.py folds it: phones and spreadsheets type ’ and “ by default.
# Folded inside the tokenizer, so that training, later stages and the device read the same; offsets still point into the
# original text. NFC first, so that "e" + combining accent reads as "é".
FOLD = [("\u2018", "'"), ("\u2019", "'"), ("\u201b", "'"), ("\u2032", "'"), ("\u2039", "'"), ("\u203a", "'"),
        ("\u201c", '"'), ("\u201d", '"'), ("\u201e", '"'), ("\u201f", '"'), ("\u2033", '"'), ("\u00ab", '"'), ("\u00bb", '"'),
        ("\u2010", "-"), ("\u2011", "-"), ("\u2012", "-"), ("\u2013", "-"), ("\u2014", "-"), ("\u2015", "-"), ("\u2212", "-"),
        ("\u2026", "..."), ("\u00a0", " "), ("\u2009", " "), ("\u202f", " "), ("\u2007", " ")]


def build():
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]", max_input_chars_per_word=64))
    tok.normalizer = normalizers.Sequence([normalizers.NFC()] + [normalizers.Replace(a, b) for a, b in FOLD] + [normalizers.Lowercase()])
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Whitespace(), pre_tokenizers.Punctuation(),
                                                 pre_tokenizers.Digits(individual_digits=True)])
    tok.decoder = decoders.WordPiece()
    return tok


def post(tok):
    from tokenizers import processors
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return tok


def sample(folder, n, skip=0, seed=7):
    """n lines spread over the passage files by SHARE; `skip` lines of each file are passed over first."""
    rng, out = random.Random(seed), []
    for src, share in SHARE.items():
        files = sorted(glob.glob(f"{folder}/{src}-*.txt"))
        if not files:
            raise ValueError(f"No {src} passages under {folder}")
        want = int(n * share)
        per = want // len(files) + 1
        for f in files:
            got = []
            with open(f, encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    if i < skip:
                        continue
                    got.append(line.rstrip("\n"))
                    if len(got) >= per * 4:
                        break
            out += rng.sample(got, min(per, len(got)))
    rng.shuffle(out)
    return out[:n]


def train(folder, out, lines=3_000_000, skip=50_000, example=False):
    from tokenizers import trainers
    from passages import EXTRA
    os.makedirs(out, exist_ok=True)
    data = sample(folder, lines, skip=skip)
    if not data:
        raise ValueError("No passages left after skipping the held-out lines")
    tok = build()
    printable = sorted(set(string.ascii_lowercase + string.digits + string.punctuation) | {c.lower() for c in EXTRA})
    tok.train_from_iterator(iter(data), trainers.WordPieceTrainer(
        vocab_size=VOCAB, special_tokens=SPECIALS, initial_alphabet=printable, limit_alphabet=1000, show_progress=False))
    post(tok)
    for i, s in enumerate(SPECIALS):
        assert tok.token_to_id(s) == i, (s, tok.token_to_id(s))
    if not example and tok.get_vocab_size() != VOCAB:
        raise ValueError("Too little text for the full vocabulary")
    tok.save(f"{out}/tokenizer.json")
    with open(f"{out}/tokenizer.json", "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    meta = {"vocab": tok.get_vocab_size(), "lines": len(data), "share": SHARE, "specials": SPECIALS, "sha256": sha,
            "pad": 0, "unk": 1, "cls": 2, "sep": 3, "mask": 4, "markers": list(range(5, 16))}
    with open(f"{out}/meta.json", "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--passages", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--lines", default=3_000_000, type=int)
    args = p.parse_args()
    train(args.passages, args.out, args.lines)
