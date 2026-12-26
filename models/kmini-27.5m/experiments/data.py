"""Fixed training-only development split. No checkpoint or GPU access."""
from collections import defaultdict, Counter
from hashlib import file_digest
from hashlib import sha256
from pathlib import Path
import json
import random
import re
import unicodedata

import reference as ref


def digest(path):
    with open(path, 'rb') as f:
        return file_digest(f, "sha256").hexdigest()


def key(row):
    return " ".join(row["words"])


def fingerprint(rows):
    return sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Few:
    """Same within-intent sampling as the original probe."""
    def __init__(self, rows):
        self.rows = rows

    def sample(self, rng, n, per):
        out = []
        for _ in range(n):
            x = rng.choice(self.rows)
            schema = ref.SNIPS[x["intent"]]
            for k in rng.sample(list(schema), min(per, len(schema))):
                out.append((x["words"], schema[k], spans(x, k)))
        return out


def spans(r, slot):
    return [(i, j) for name, i, j in r["spans"] if name == slot]


def questions(rows):
    return [(n, r["words"], desc, spans(r, k), k)
            for n, r in enumerate(rows) for k, desc in ref.SNIPS[r["intent"]].items()]


class Dataset:
    def __init__(self, root):
        # Exclude normalized copies of legacy validation/test sentences, even when
        # a source supplies a slightly different segmentation of the annotations.
        sn = list(ref.rows_of("snips", root))
        other = [list(ref.rows_of(src, root)) for src in ("massive_en", "presto_en")]
        held = {key(r) for r in sn if r["split"] in ("validate", "validation", "test", "dev")}
        held.update(key(r) for source in other for r in source if r["split"] != "train")
        self.protected = held | {key(r) for r in sn}
        for source in other:
            self.protected.update(key(r) for r in source)
        by_intent = defaultdict(list)
        unique = set()
        for r in sn:
            if r["split"] != "train_full" or key(r) in held or key(r) in unique:
                continue
            unique.add(key(r))
            r["spans"] = [s for s in r["spans"] if s[0] in ref.SNIPS[r["intent"]]]
            by_intent[r["intent"]].append(r)
        self.dev, self.pool = [], {}
        for intent in sorted(ref.SNIPS):
            rows = by_intent[intent]
            random.Random("after-A-dev-v1/" + intent).shuffle(rows)
            if len(rows) < 300:
                raise ValueError(f"{intent} needs 100+200 distinct rows, got {len(rows)}")
            self.dev.extend(rows[:100])
            self.pool[intent] = rows[100:]
        self.dev_questions = questions(self.dev)
        self.dev_id = fingerprint(self.dev)
        excluded = held | unique
        def name(k, intent, rng):
            return rng.choice(ref.ALIAS.get(k, []) + [ref.pretty(k)])
        sources = [[r for r in src if r["split"] == "train" and key(r) not in excluded] for src in other]
        self.base = [(ref.Source(rows, name), .5) for rows in sources]
        self.held = held

    def subset(self, seed, n):
        if n not in (350, 1400):
            raise ValueError(n)
        selected = []
        for intent, pool in self.pool.items():
            rng = random.Random(f"after-A-subset/{seed}/{intent}")
            selected.extend(rng.sample(pool, 200)[:n // 7])
        return selected

    def check(self, seeds):
        dev = {key(x) for x in self.dev}
        training = {key(x) for src, _ in self.base for x in src.rows}
        if len(dev) != 700 or len(self.dev_questions) != 3300 or (dev | self.held) & training or dev & self.held:
            raise RuntimeError("Bad development split")
        for seed in seeds:
            small, large = ({key(x) for x in self.subset(seed, n)} for n in (350, 1400))
            if len(small) != 350 or len(large) != 1400 or not small < large or large & (training | dev | self.held):
                raise RuntimeError(f"Bad training split for seed {seed}")
        return dict(dev=len(self.dev), questions=len(self.dev_questions), dev_id=self.dev_id,
                    sources=[len(s.rows) for s, _ in self.base], draws=list(seeds))


def marked_pair(r):
    """Character intervals [start,end) to word BIO. Reject partial normalized tokens."""
    text, label, ranges = r["text"], r["label"], r["spans"]
    if not isinstance(text, str) or not isinstance(label, str) or not isinstance(ranges, list):
        raise ValueError("invalid mark types")
    words, desc = ref.norm_text(text).split(), ref.norm_text(label)
    if not 1 <= len(words) <= 24 or not 1 <= len(desc.split()) <= 24:
        return None
    # Match kd.norm_text exactly, including its normalization of curly apostrophes.
    canonical = unicodedata.normalize("NFKC", text).replace("’", "'").lower()
    if len(canonical) != len(text):
        return None
    pieces = list(re.finditer(r"[a-z0-9]+(?:'[a-z]+)?", canonical))
    if [m.group() for m in pieces] != words:
        return None
    spans_ = []
    for a, b in sorted(ranges):
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(text):
            raise ValueError("invalid span")
        inside = [i for i, m in enumerate(pieces) if a < m.end() and m.start() < b]
        if not inside or pieces[inside[0]].start() < a or pieces[inside[-1]].end() > b:
            return None
        if spans_ and spans_[-1][1] > inside[0]:
            raise ValueError("overlapping marks")
        spans_.append((inside[0], inside[-1] + 1))
    return words, desc, spans_


class Marks:
    """Optional diagnostic on reviewed training pairs."""
    def __init__(self, path, protected):
        self.sha = digest(path)
        self.rows, seen, self.counts = [], {}, Counter()
        with Path(path).open() as f:
            for line in f:
                pair = marked_pair(json.loads(line))
                if not pair:
                    self.counts['unusable'] += 1
                    continue
                words, desc, ranges = pair
                t = ' '.join(words)
                if t in protected:
                    self.counts['excluded'] += 1
                    continue
                ident = t, desc
                if ident in seen:
                    if seen[ident] != ranges:
                        raise ValueError("Conflicting marks for the same text and label")
                    self.counts['duplicate'] += 1
                    continue
                seen[ident] = ranges
                self.counts['present' if ranges else 'empty'] += 1
                self.rows.append(pair)
        if min(self.counts['present'], self.counts['empty']) == 0:
            raise ValueError("The marks pilot needs both positive and negative pairs")

    def sample(self, rng, n, per):
        return [rng.choice(self.rows) for _ in range(n * per)]
