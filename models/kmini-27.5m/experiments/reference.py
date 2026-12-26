"""KMINI 27.5M parameter extraction with BIO tags and exact span scoring."""
import unicodedata
import collections
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))


def norm_text(s):
    text = unicodedata.normalize("NFKC", s).replace("’", "'").lower()
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text))


BR = re.compile(r"\[\s*([\w ]+?)\s*:\s*([^\]]+?)\s*\]")
SNIPS = {  # fixed before any result was seen; generic nouns ("this", "my", "nearest") are left out
    "AddToPlaylist": {"playlist": "playlist name", "artist": "artist name", "entity_name": "song or album title"},
    "BookRestaurant": {"party_size_number": "number of people", "state": "state", "country": "country",
                       "city": "city", "cuisine": "cuisine", "served_dish": "dish", "timeRange": "date or time",
                       "restaurant_name": "restaurant name", "restaurant_type": "kind of place"},
    "GetWeather": {"condition_description": "weather condition", "city": "city", "timeRange": "date or time",
                   "state": "state", "country": "country", "condition_temperature": "hot or cold"},
    "PlayMusic": {"album": "album title", "artist": "artist name", "service": "music service", "year": "year",
                  "playlist": "playlist name", "track": "song title", "genre": "music genre"},
    "RateBook": {"rating_value": "rating given", "best_rating": "highest possible rating",
                 "rating_unit": "rating unit", "object_name": "book title"},
    "SearchCreativeWork": {"object_name": "title"},
    "SearchScreeningEvent": {"movie_name": "movie title", "timeRange": "date or time", "location_name": "cinema name"},
}
ALIAS = {
    "date": ["day", "date", "which day"], "time": ["time", "clock time", "what time"], "place_name": ["place", "city or country", "location"],
    "event_name": ["event", "event title", "name of the event"], "person": ["person", "name of a person", "who"],
    "media_type": ["media source", "kind of media"], "business_name": ["business name", "company", "name of the shop or service"],
    "currency_name": ["currency", "money unit"], "weather_descriptor": ["weather", "weather condition"], "timeofday": ["part of the day"],
    "food_type": ["food", "dish or cuisine"], "device_type": ["device", "which device"], "definition_word": ["word to define", "term"],
    "artist_name": ["artist", "singer or band"], "list_name": ["list", "name of the list"], "house_place": ["room", "room in the house"],
    "music_genre": ["genre", "style of music"], "song_name": ["song", "title of the song"], "playlist_name": ["playlist", "name of the playlist"],
    "transport_type": ["means of transport", "vehicle"], "color_type": ["color", "light color"], "change_amount": ["amount of change", "by how much"],
    "player_setting": ["player setting", "playback option"], "news_topic": ["topic", "news subject"], "relation": ["relative", "family relation"],
}


def pretty(name):
    return re.sub(r"([a-z])([A-Z])", r"\1 \2", name).replace("_", " ").lower()


def bracketed(s):
    words, spans, at = [], [], 0
    for m in BR.finditer(s):
        words += norm_text(s[at:m.start()]).split()
        v = norm_text(m.group(2)).split()
        if v:
            spans.append((m.group(1).strip(), len(words), len(words) + len(v)))
        words += v
        at = m.end()
    return words + norm_text(s[at:]).split(), spans


def rows_of(source, root):
    with open(f"{root}/{source}/data.jsonl", encoding="utf-8") as file:
        for line in file:
            r = json.loads(line)
            m = r["meta"]
            if source == "presto_en":
                words = norm_text(r["text"]).split()
                spans, bad = [], False
                for k, v in re.findall(r"(\w+)\s*«\s*([^«»]+?)\s*»", m["parse"] or ""):
                    v = norm_text(v).split()
                    hit = [i for i in range(len(words) - len(v) + 1) if v and words[i:i + len(v)] == v]
                    bad |= len(hit) != 1
                    if hit:
                        spans.append((k, hit[0], hit[0] + len(v)))
                if bad:
                    continue
                intent = m["top_level"]
            else:
                words, spans = bracketed(m["annot_utt" if source == "massive_en" else "annotated"])
                intent = r["intent"]
            if 0 < len(words) <= 24:
                yield {"split": r["split"], "intent": str(intent), "words": words, "spans": spans}


class Source:
    """Rows with, for every intent, the parameters seen with it (the wrong ones to ask about)."""

    def __init__(self, rows, describe):
        self.rows, self.describe = rows, describe
        c = collections.defaultdict(collections.Counter)
        for r in rows:
            for k, _, _ in r["spans"]:
                c[r["intent"]][k] += 1
        self.schema = {i: [k for k, n in v.items() if n >= 3] for i, v in c.items()}
        self.all = sorted({k for v in self.schema.values() for k in v})
        if not rows or len(self.all) < 2:
            raise ValueError("Provide at least two slot types with three examples each")

    def sample(self, rng, n, per):
        out = []
        while len(out) < n * per:
            r = rng.choice(self.rows)
            have = sorted({k for k, _, _ in r["spans"]})
            rng.shuffle(have)
            ask = have[:per - 1]
            near = [k for k in self.schema.get(r["intent"], []) if k not in have]
            while len(ask) < per:
                pool = near if near and rng.random() < 0.6 else self.all
                k = rng.choice(pool)
                if k in have:
                    if len(have) >= len(self.all):
                        break
                    continue
                ask.append(k)
            for k in ask:
                out.append((r["words"], self.describe(k, r["intent"], rng), [(a, b) for s, a, b in r["spans"] if s == k]))
        return out


class Extractor(nn.Module):
    """Read the first subtoken of each word in [CLS] description [SEP] words [SEP]."""

    def __init__(self, folder, device):
        super().__init__()
        from model import load_encoder
        self.enc, self.tk = load_encoder(folder)
        n = sum(p.numel() for p in self.enc.parameters())
        self.lr = 3e-4 if n < 20e6 else 2e-4 if n < 60e6 else 5e-5
        self.out = nn.Linear(self.enc.c.dim, 3)
        self.cls, self.sep, self.unk = 2, 3, 1
        self.ids, self.device = {}, device

    def word(self, w):
        if w not in self.ids:
            self.ids[w] = self.tk.encode(w, add_special_tokens=False).ids[:8] or [self.unk]
        return self.ids[w]

    def batch(self, items):
        seqs, firsts = [], []
        for words, d in items:
            s = [self.cls] + [i for w in d.split() for i in self.word(w)] + [self.sep]
            f = []
            for w in words:
                f.append(len(s))
                s = s + self.word(w)
            s.append(self.sep)
            seqs.append(s); firsts.append(f)
        T = max(map(len, seqs))
        pad = lambda xs, v, n: torch.tensor([x + [v] * (n - len(x)) for x in xs])
        ids = pad(seqs, 0, T)
        return (ids.to(self.device), (ids != 0).to(self.device)), pad(firsts, 0, 24).to(self.device)

    def forward(self, b):
        (ids, attn), first = b
        h = self.enc(ids, attn)
        return self.out(h.gather(1, first[..., None].expand(-1, -1, h.shape[-1])))


def train(model, sources, steps, rng, n=64, per=3, scale=1.0):
    enc = list(model.enc.parameters())
    own = {id(p) for p in enc}
    head = [p for p in model.parameters() if id(p) not in own]
    lrs = [model.lr * scale, 1e-3 * scale]
    opt = torch.optim.AdamW([{"params": enc, "lr": lrs[0]}, {"params": head, "lr": lrs[1]}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lrs, total_steps=steps, pct_start=0.1)
    model.train()
    for _ in range(steps):
        items = [x for s, share in sources for x in s.sample(rng, max(1, int(n * share)), per)]
        y = torch.full((len(items), 24), -100)
        for i, (w, _, spans) in enumerate(items):
            y[i, :len(w)] = 0
            for a, b in spans:
                y[i, a:b] = 2
                y[i, a] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=model.device == "cuda"):
            logits = model(model.batch([(w, d) for w, d, _ in items]))
        loss = F.cross_entropy(logits.float().reshape(-1, 3), y.to(logits.device).reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step(); sched.step()
    return loss.item()


@torch.no_grad()
def read(model, asks, collect=None):
    """asks: (row number, words, description, gold spans, slot). Exact spans only."""
    model.eval()
    tp = fp = fn = 0
    ok, per = collections.defaultdict(lambda: True), collections.defaultdict(lambda: [0, 0, 0])
    for i in range(0, len(asks), 512):
        part = asks[i:i + 512]
        tags = model(model.batch([(a[1], a[2]) for a in part])).float().argmax(-1).tolist()
        for (row, words, _, gold, slot), t in zip(part, tags):
            spans, start = set(), None
            for j in range(len(words) + 1):
                v = t[j] if j < len(words) else 0
                if start is not None and v != 2:
                    spans.add((start, j)); start = None
                if v == 1 or (v == 2 and start is None):
                    start = j
            g = set(gold)
            for k, x in enumerate((len(spans & g), len(spans - g), len(g - spans))):
                per[slot][k] += x
            tp += len(spans & g); fp += len(spans - g); fn += len(g - spans)
            ok[row] &= spans == g
            if collect is not None:
                collect(row, slot, g, spans)
    f1 = lambda a, b, c: round(100 * 2 * a / max(1, 2 * a + b + c), 1)
    return {"f1": f1(tp, fp, fn), "precision": round(100 * tp / max(1, tp + fp), 1), "recall": round(100 * tp / max(1, tp + fn), 1),
            "whole_json": round(100 * sum(ok.values()) / len(ok), 1), "rows": len(ok),
            "slots": {k: f1(*v) for k, v in sorted(per.items())}}
