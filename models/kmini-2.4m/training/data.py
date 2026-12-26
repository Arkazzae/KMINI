"""Read intents for training and held-out menus for calibration."""
import json

import numpy as np
from model import norm_text


def jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def valid_text(s):
    return isinstance(s, str) and bool(norm_text(s))


def validation(path):
    rows = []
    for i, row in enumerate(jsonl(path), 1):
        meta = row.get("meta", {})
        row["core"] = meta.get("certified", True) and meta.get("cell", "seen") in {"seen", "unit", "source"}
        options, target = row["options"], row["target"]
        if not (valid_text(row["text"]) and isinstance(options, list) and 2 <= len(options) <= 32
                and all(map(valid_text, options))):
            raise ValueError(f"{path}: invalid request or options at row {i}")
        if target is not None and (type(target) is not int or not 0 <= target < len(options)):
            raise ValueError(f"{path}: invalid target at row {i}")
        rows.append(row)
    if not any(r["core"] for r in rows):
        raise ValueError(f"{path}: no validation menus")
    return rows


class TrainSet:
    """One row per intent in the input, one row per request during training."""

    def __init__(self, path, rng):
        self.rng = rng
        self.labels, self.rows = {}, []
        units, areas, pools = {}, {}, {}
        for i, r in enumerate(jsonl(path), 1):
            key, texts = r["key"], r["utterances"]
            if not isinstance(texts, list) or not texts or not all(map(valid_text, texts)):
                raise ValueError(f"{path}: invalid utterances at row {i}")
            self.rows.extend((t.strip(), key) for t in texts)
            if key is None:  # no option can match
                continue
            if not isinstance(key, str) or not key or key in self.labels:
                raise ValueError(f"{path}: bad or duplicate key at row {i}")
            labels = r["labels"]
            if not isinstance(labels, list) or not labels or not all(map(valid_text, labels)):
                raise ValueError(f"{path}: invalid labels for {key}")
            self.labels[key] = labels
            pools[key] = r.get("pool", "default")
            areas[key] = r.get("area", pools[key])
            units[key] = r.get("unit", key)
        self.keys = sorted(self.labels)
        if len(self.keys) < 3:
            raise ValueError("provide at least three intents")
        self.index = {k: i for i, k in enumerate(self.keys)}
        ids = np.arange(len(self.keys))
        u, a, p = (np.array([d[k] for k in self.keys]) for d in (units, areas, pools))
        self.pools = [ids[p == v] for v in np.unique(p)]
        self.written = p == "written"
        self.siblings = [ids[(u == u[i]) & (a == a[i]) & (ids != i)] for i in ids]
        self.same_area = [ids[(a == a[i]) & (u != u[i])] for i in ids]
        self.far_pool = [ids[(p == p[i]) & (u != u[i])] for i in ids]
        self.far_all = [ids[u != u[i]] for i in ids]
        self.ids = ids

    def menu(self, key):
        """Draw two to six labels. The target is -1 when the answer is none."""
        rng = self.rng
        k = int(rng.integers(2, 7))
        chosen = []
        if key is None:
            act, me = False, -1
            pool = self.pools[int(rng.integers(len(self.pools)))]
        else:
            me = self.index[key]
            act = rng.random() < 0.5
            sib = self.siblings[me]
            if len(sib) and rng.random() < 0.35:
                n = int(rng.integers(1, min(len(sib), k - 1) + 1))
                chosen = list(rng.choice(sib, n, replace=False))
            if self.written[me] and len(self.same_area[me]) >= 5 and rng.random() < 0.35:
                pool = self.same_area[me]
            elif rng.random() < 0.15:
                pool = self.far_all[me]
            else:
                pool = self.far_pool[me]
        need = k - len(chosen) - int(act)
        if need and len(pool):
            taken = set(chosen)
            cand = rng.choice(pool, min(len(pool), need + len(chosen)), replace=False)
            chosen.extend([int(o) for o in cand if o not in taken][:need])
        # A custom pool may be too small to draw even two options.
        missing = 2 - len(chosen) - int(act)
        if missing > 0:
            rest = np.setdiff1d(self.ids, [me, *chosen])
            chosen.extend(rng.choice(rest, missing, replace=False))
        if act:
            chosen.append(me)
        intents = [int(i) for i in rng.permutation(chosen)]
        texts = []
        for i in intents:
            labels = self.labels[self.keys[i]]
            texts.append(labels[int(rng.integers(len(labels)))])
        return texts, (intents.index(me) if act else -1)

    def batches(self, batch):
        order = self.rng.permutation(len(self.rows))
        for start in range(0, len(order) - batch + 1, batch):
            texts, menus, targets = [], [], []
            for i in order[start:start + batch]:
                text, key = self.rows[i]
                labels, target = self.menu(key)
                texts.append(text)
                menus.append(labels)
                targets.append(target)
            yield texts, menus, targets


def check_split(data, val):
    held = {norm_text(r["text"]) for r in validation(val)}
    if any(norm_text(t) in held for t, _ in data.rows):
        raise ValueError("a training request also occurs in validation")
