"""Fit the MiniLM pair model or score candidate labels for distillation."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from corpus import EMBEDDER, embed
from data import TrainSet, check_split, validation
from model import norm_text, task_loss
from student import schedule, update

MAX_OWN = 12
# Words that belong to a held-out subject whatever the product is.
HELD_OUT_WORDS = {
    "bank", "banks", "banking", "atm", "atms", "debit", "credit", "refund",
    "refunds", "refunded", "payment", "payments", "paid", "pay", "paying", "payroll",
    "paycheck", "salary", "wage", "wages", "invoice", "invoices", "fee", "fees",
    "money", "cash", "currency", "currencies", "dollar", "dollars", "euro", "euros",
    "wallet", "loan", "loans", "mortgage", "tax", "taxes", "deposit", "deposits",
    "withdrawal", "withdraw", "billing", "bill", "bills", "price", "prices", "cost",
    "costs", "pin", "passcode", "music", "song", "songs", "playlist", "playlists",
    "podcast", "podcasts", "radio", "audiobook", "audiobooks", "movie", "movies", "film",
    "films", "showtime", "showtimes", "album", "albums", "spotify", "netflix", "youtube",
    "news", "headline", "headlines", "taxi", "taxis", "uber", "lyft", "flight",
    "flights", "airline", "airlines", "hotel", "hotels", "traffic", "directions", "bus",
    "buses", "subway", "tram", "joke", "jokes", "tweet", "twitter", "facebook",
    "instagram", "tiktok",
}
HELD_OUT_PHRASES = ("exchange rate", "top up", "top-up", "credit card", "interest rate", "fun fact",
                    "where am i", "my location", "current location", "share location", "car rental", "rental car",
                    "social media", "train ticket", "plane ticket", "video game", "tv show", "tv series")
_WORD = re.compile(r"[a-z0-9']+")


def held_out_hit(text):
    words = _WORD.findall(text.lower())
    low = " " + " ".join(words) + " "
    return not HELD_OUT_WORDS.isdisjoint(words) or any(f" {p} " in low for p in HELD_OUT_PHRASES)


class Pairs:
    """Scores (utterance, label) pairs with one sequence-classification model."""

    def __init__(self, name, device, max_len=64):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        # Some checkpoints are stored in half precision; training needs full precision.
        self.model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=1).float().to(device)
        self.device, self.max_len = device, max_len

    def logits(self, utterances, labels):
        enc = self.tok(utterances, labels, padding=True, truncation=True, max_length=self.max_len,
                       return_tensors="pt").to(self.device)
        return self.model(**enc).logits.squeeze(-1).float()

    def menus(self, utterances, menus):
        """-> logits [B, K] and mask [B, K]."""
        K = max(len(m) for m in menus)
        flat_u = [u for u, m in zip(utterances, menus) for _ in m]
        flat_l = [x for m in menus for x in m]
        flat = self.logits(flat_u, flat_l)
        mask = torch.tensor([[i < len(m) for i in range(K)] for m in menus], device=self.device)
        out = torch.full(mask.shape, -1e4, device=self.device)
        out[mask] = flat
        return out, mask


def train(args, data, rng, device):
    pairs = Pairs(args.model, device)
    steps = len(data.rows) // args.batch
    if not steps:
        raise ValueError("reduce --batch to fit at least one full batch")
    opt = torch.optim.AdamW(pairs.model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = schedule(opt, args.epochs * steps, args.lr, 0.1, anneal="linear")
    for epoch in range(1, args.epochs + 1):
        pairs.model.train()
        loss_sum = 0.0
        for utterances, menus, targets in data.batches(args.batch):
            logits, mask = pairs.menus(utterances, menus)
            loss = task_loss(logits, torch.tensor(targets, device=device), mask)
            update(loss, pairs.model, opt, sched)
            loss_sum += loss.item()
        print(f"epoch {epoch}  loss {loss_sum / steps:.4f}", flush=True)
    pairs.model.save_pretrained(args.out)
    pairs.tok.save_pretrained(args.out)


def nearest(u, lab, k, banned=None, batch=4096):
    """For every row of u the k nearest rows of lab; banned[i] holds label ids to skip."""
    out = np.empty((len(u), k), dtype=np.int32)
    for i in range(0, len(u), batch):
        sim = u[i:i + batch].float() @ lab.T
        if banned is not None:
            for j, ids in enumerate(banned[i:i + batch]):
                if len(ids):
                    sim[j, ids] = -2.0
        out[i:i + batch] = sim.topk(k, dim=1).indices.cpu().numpy()
    return out


def candidates(args, data, rng, device):
    """Own labels first, followed by neighbours, sampled alternatives and random labels."""
    labels = sorted({x for v in data.labels.values() for x in v})
    at = {x: i for i, x in enumerate(labels)}
    rows = sorted({(t, k) for t, k in data.rows if k is not None})
    no_intent = sorted({t for t, k in data.rows if k is None})
    lab_vec = embed(EMBEDDER, labels, device)
    u_vec = embed(EMBEDDER, [t for t, _ in rows] + no_intent, device)
    width = MAX_OWN + args.k_near + args.k_menu + args.k_random
    own_ids = []
    for _, key in rows:
        ids = [at[x] for x in data.labels[key]]
        if len(ids) > MAX_OWN:
            ids = list(rng.choice(ids, MAX_OWN, replace=False))
        own_ids.append(ids)
    own_ids += [[] for _ in no_intent]
    # Labels with the same text as an own label belong to the row too, whoever else uses them.
    near = nearest(u_vec, lab_vec, min(len(labels), args.k_near), [[at[x] for x in data.labels[k]] for _, k in rows]
                   + [[] for _ in no_intent])
    texts = [t for t, _ in rows] + no_intent
    keys = [k for _, k in rows] + [None] * len(no_intent)
    cand = np.full((len(texts), width), -1, dtype=np.int32)
    own = np.zeros(len(texts), dtype=np.int16)
    for i, key in enumerate(keys):
        mine = {at[x] for x in data.labels[key]} if key else set()
        got = list(own_ids[i])
        own[i] = len(got)
        others = [int(j) for j in near[i]]
        for _ in range(4):                       # the way training menus are drawn
            if len(others) >= args.k_near + args.k_menu:
                break
            menu, target = data.menu(key)
            others += [at[x] for n, x in enumerate(menu) if n != target]
        others += [int(j) for j in rng.integers(0, len(labels), args.k_random)]
        seen = set()
        for j in others:
            if j not in mine and j not in seen:
                seen.add(j)
                got.append(j)
        cand[i, :min(len(got), width)] = got[:width]
    n_train = len(texts)
    if args.general:
        with (args.corpus / "corpus.txt").open(encoding="utf-8") as fh:
            corpus = [line.rstrip() for line in fh]
        vec = np.load(args.corpus / "vectors.npy", mmap_mode="r")
        if len(vec) != len(corpus):
            raise ValueError("the corpus and vectors must have the same number of rows")
        protected = {norm_text(r["text"]) for r in validation(args.val)}
        known = set(texts)
        picked = []
        for i in rng.permutation(min(len(corpus), 2500000)):
            text = corpus[i]
            if not 2 <= len(text.split()) <= 20 or text in known or held_out_hit(text):
                continue
            if norm_text(text) not in protected:
                picked.append(int(i))
            if len(picked) == args.general:
                break
        picked.sort()
        general = torch.from_numpy(np.asarray(vec[picked], dtype=np.float32)).to(device)
        count = min(args.k_near, len(labels))
        extra = np.full((len(picked), width), -1, dtype=np.int32)
        extra[:, :count] = nearest(general, lab_vec, count)
        extra[:, count:count + args.k_random] = rng.integers(0, len(labels), (len(picked), args.k_random))
        texts += [corpus[i] for i in picked]
        cand = np.concatenate([cand, extra])
        own = np.concatenate([own, np.zeros(len(picked), dtype=np.int16)])
    return texts, labels, n_train, cand, own


@torch.no_grad()
def score(args, data, rng, device):
    utts, labels, n_train, cand, own = candidates(args, data, rng, device)
    pairs = Pairs(args.model, device)
    pairs.model.eval()
    rows, cols = np.nonzero(cand >= 0)
    order = np.argsort([len(utts[i]) for i in rows], kind="stable")
    out = np.full(cand.shape, np.nan, dtype=np.float16)
    for n, i in enumerate(range(0, len(order), args.batch)):
        part = order[i:i + args.batch]
        r, c = rows[part], cols[part]
        got = pairs.logits([utts[j] for j in r], [labels[cand[j, k]] for j, k in zip(r, c)])
        out[r, c] = got.cpu().numpy().astype(np.float16)
        if n % 500 == 0:
            print(f"{i}/{len(order)} pairs", flush=True)
    texts = {"utterances": utts, "labels": labels, "training_utterances": n_train}
    (args.out / "texts.json").write_text(json.dumps(texts), encoding="utf-8")
    np.save(args.out / "cand.npy", cand)
    np.save(args.out / "own.npy", own)
    np.save(args.out / "scores.npy", out)
    print(f"{len(order)} pairs, {len(utts) - n_train} general sentences", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--model", default="sentence-transformers/all-MiniLM-L12-v2")
    fit.add_argument("--epochs", type=int, default=4)
    fit.add_argument("--lr", type=float, default=5e-5)
    read = commands.add_parser("score")
    read.add_argument("--model", type=Path, required=True, help="directory with the fitted pair model")
    read.add_argument("--corpus", type=Path)
    read.add_argument("--general", type=int, default=0, help="how many general sentences to score")
    read.add_argument("--k-near", type=int, default=10)
    read.add_argument("--k-menu", type=int, default=8)
    read.add_argument("--k-random", type=int, default=4)
    for p in (fit, read):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--train", type=Path, required=True)
        p.add_argument("--val", type=Path, required=True)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--batch", type=int, default=32 if p is fit else 256)
    args = parser.parse_args()
    if args.command == "score" and args.general and not args.corpus:
        parser.error("--general requires --corpus")
    if args.command == "score" and (min(args.general, args.k_menu, args.k_random) < 0 or args.k_near < 1):
        parser.error("use positive --k-near and nonnegative candidate counts")
    if args.batch < 1 or getattr(args, "epochs", 1) < 1:
        parser.error("batch size and epochs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    data = TrainSet(args.train, rng)
    check_split(data, args.val)
    run = train if args.command == "train" else score
    run(args, data, rng, device)
    (args.out / "args.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
