"""Pretrain the shared encoder or train KMINI 2.4M on sampled menus."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from corpus import EMBEDDER, embed
from data import TrainSet, check_split
from model import T_OPT, T_UTT, Student, Vocab, pack, task_loss, teacher_loss


class Corpus:
    """Aligned texts and MiniLM vectors, sampled with replacement."""

    def __init__(self, folder, vocab):
        self.vec = np.load(folder / "vectors.npy", mmap_mode="r")
        if self.vec.ndim != 2 or self.vec.shape[1] != 384 or not len(self.vec):
            raise ValueError("expected a non-empty matrix of 384-dimensional vectors")
        self.ids = np.empty((len(self.vec), T_UTT), dtype=np.int32)
        with (folder / "corpus.txt").open(encoding="utf-8") as fh:
            n = 0
            for n, line in enumerate(fh, 1):
                if n > len(self.vec):
                    raise ValueError("more corpus lines than vectors")
                self.ids[n - 1] = vocab.encode(line.rstrip(), T_UTT)
                if n % 50000 == 0:
                    vocab.cache.clear()
            if n != len(self.vec):
                raise ValueError("fewer corpus lines than vectors")
        vocab.cache.clear()

    def batch(self, rng, n, device):
        idx = np.sort(rng.integers(0, len(self.ids), n))
        return (torch.from_numpy(self.ids[idx]).long().to(device),
                torch.from_numpy(np.asarray(self.vec[idx], dtype=np.float32)).to(device))


class Scored:
    """Candidate labels with the fine-tuned pair model's logits."""

    def __init__(self, folder, vocab, data):
        texts = json.loads((folder / "texts.json").read_text(encoding="utf-8"))
        utts, labels = texts["utterances"], texts["labels"]
        self.n_train = texts["training_utterances"]
        if set(labels) != {l for v in data.labels.values() for l in v} or (
                set(utts[:self.n_train]) != {t for t, _ in data.rows}):
            raise ValueError("rebuild the scored pairs for this training set")
        self.cand = np.load(folder / "cand.npy")
        self.own = np.load(folder / "own.npy")
        self.score = np.load(folder / "scores.npy").astype(np.float32)
        if self.score.shape != self.cand.shape or len(utts) != len(self.cand):
            raise ValueError("candidate and score shapes disagree")
        if not np.isfinite(self.score[self.cand >= 0]).all():
            raise ValueError("missing or non-finite teacher scores")
        self.valid = (self.cand >= 0).sum(1)
        self.train = np.arange(self.n_train)
        self.general = np.arange(self.n_train, len(utts))
        self.u = np.array([vocab.encode(t, T_UTT) for t in utts], dtype=np.int32)
        self.l = np.array([vocab.encode(t, T_OPT) for t in labels], dtype=np.int32)
        vocab.cache.clear()

    def batch(self, rng, n, device, general_share):
        n_general = int(n * general_share) if len(self.general) else 0
        rows = np.concatenate([self.train[rng.integers(0, len(self.train), n - n_general)],
                               self.general[rng.integers(0, len(self.general), n_general)]]).astype(np.int64)
        K = 6
        opt = np.zeros((n, K, T_OPT), dtype=np.int64)
        mask = np.zeros((n, K), dtype=bool)
        target = np.zeros((n, K), dtype=np.float32)
        for b, i in enumerate(rows):
            k, own, valid = int(rng.integers(2, K + 1)), int(self.own[i]), int(self.valid[i])
            chosen = [int(rng.integers(0, own))] if own and rng.random() < 0.5 else []
            others = min(k - len(chosen), valid - own)
            if others > 0:
                chosen += [own + int(j) for j in rng.choice(valid - own, others, replace=False)]
            if not chosen:
                chosen = [0]
            chosen = [chosen[j] for j in rng.permutation(len(chosen))]
            ids = self.cand[i, chosen]
            opt[b, :len(ids)] = self.l[ids]
            mask[b, :len(ids)] = True
            target[b, :len(ids)] = self.score[i, chosen]
        return (torch.from_numpy(self.u[rows]).long().to(device), torch.from_numpy(opt).to(device),
                torch.from_numpy(mask).to(device), torch.from_numpy(target).to(device))


def soft_loss(logits, teacher, mask):
    """The student's answer over [none, options] should match the reference model's."""
    zero = torch.zeros(logits.shape[0], 1, device=logits.device)
    t = torch.cat([zero, teacher.masked_fill(~mask, -1e4)], 1)
    s = torch.cat([zero, logits], 1)
    kl = (torch.softmax(t, 1) * (torch.log_softmax(t, 1) - torch.log_softmax(s, 1))).sum(1).mean()
    bce = F.binary_cross_entropy_with_logits(logits, torch.sigmoid(teacher), reduction="none")
    return kl + 0.5 * (bce * mask).sum() / mask.sum()


def schedule(opt, steps, lr, warmup, anneal="cos"):
    if steps < 1:
        raise ValueError("at least one full batch is required, reduce --batch")
    # OneCycleLR needs a nonzero first phase even in a short smoke test.
    if steps * warmup <= 1:
        return torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=steps)
    return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=warmup,
                                                anneal_strategy=anneal)


def update(loss, model, opt, sched):
    if not torch.isfinite(loss):
        raise ValueError("non-finite loss")
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()


def pretrain(args, model, vocab, device, rng):
    corpus = Corpus(args.corpus, vocab)
    model.set_tables(vocab.tables(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = schedule(opt, args.steps, args.lr, 0.05)
    for step in range(1, args.steps + 1):
        ids, target = corpus.batch(rng, args.batch, device)
        loss = teacher_loss(model.embed(ids), target)
        update(loss, model, opt, sched)
        if step % 500 == 0 or step == args.steps:
            print(f"step {step}  cosine loss {loss.item():.4f}", flush=True)
        if step % 5000 == 0:
            torch.save(model.state_dict(), args.out / "model.pt")


def task(args, model, vocab, device, rng):
    data = TrainSet(args.train, rng)
    check_split(data, args.val)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=True))
    corpus = Corpus(args.corpus, vocab) if args.corpus else None
    scored = Scored(args.scored, vocab, data) if args.scored else None
    own = sorted({t for t, _ in data.rows} | {x for v in data.labels.values() for x in v})
    own_at = {t: i for i, t in enumerate(own)}
    own_vec = embed(EMBEDDER, own, device) if corpus else None
    for t, _ in data.rows:
        vocab.encode(t, T_UTT)
    for v in data.labels.values():
        for x in v:
            vocab.encode(x, T_OPT)
    model.set_tables(vocab.tables(device))
    steps = len(data.rows) // args.batch
    opt = torch.optim.AdamW([{"params": model.encoder_parameters(), "lr": args.lr * args.enc_lr},
                             {"params": model.head_parameters(), "lr": args.lr}], weight_decay=0.01)
    sched = schedule(opt, args.epochs * steps, [args.lr * args.enc_lr, args.lr], 0.1)
    print(f"{len(data.rows)} requests, {len(data.keys)} intents, {steps} steps per epoch", flush=True)
    for epoch in range(1, args.epochs + 1):
        total = aux = soft = 0.0
        for utterances, menus, targets in data.batches(args.batch):
            utt, optn, mask = pack(vocab, utterances, menus, device)
            target = torch.tensor(targets, device=device)
            if own_vec is not None:
                logits, tu, to = model(utt, optn, mask, with_teacher=True)
                K = optn.shape[1]
                u_t = own_vec[[own_at[t] for t in utterances]]
                o_idx = torch.tensor([[own_at[m[i]] if i < len(m) else 0 for i in range(K)] for m in menus],
                                     device=device)
                a = teacher_loss(tu, u_t) + (1.0 - F.cosine_similarity(to, own_vec[o_idx], dim=-1))[mask].mean()
                ids, tv = corpus.batch(rng, args.corpus_batch, device)
                a = a + teacher_loss(model.embed(ids), tv)
                loss = task_loss(logits, target, mask) + a
                aux += a.item()
            else:
                loss = task_loss(model(utt, optn, mask), target, mask)
            if scored is not None:
                u2, o2, m2, t2 = scored.batch(rng, args.scored_batch, device, 0.5)
                soft_term = soft_loss(model(u2, o2, m2), t2, m2)
                loss = loss + soft_term
                soft += soft_term.item()
            update(loss, model, opt, sched)
            total += loss.item()
        print(f"epoch {epoch}  loss {total / steps:.4f}  embedding {aux / steps:.4f}  "
              f"scored {soft / steps:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pre = commands.add_parser("pre", help="distil the English text encoder")
    pre.add_argument("--steps", type=int, default=20000)
    train = commands.add_parser("task", help="learn to choose an option or none")
    train.add_argument("--train", type=Path, required=True)
    train.add_argument("--val", type=Path, required=True)
    train.add_argument("--init", type=Path, help="pretrained model.pt")
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--enc-lr", type=float, default=0.3, help="fraction of peak learning rate")
    train.add_argument("--scored", type=Path, help="folder of pairs scored by teacher.py")
    train.add_argument("--scored-batch", type=int, default=256)
    train.add_argument("--corpus-batch", type=int, default=256)
    for p in (pre, train):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--lr", type=float, default=0.002)
        p.add_argument("--batch", type=int, default=256)
        p.add_argument("--corpus", type=Path, required=p is pre, help="folder with corpus.txt and vectors.npy")
    args = parser.parse_args()
    if min(args.batch, getattr(args, "epochs", 1), getattr(args, "corpus_batch", 1),
           getattr(args, "scored_batch", 1)) < 1:
        parser.error("batch size and epochs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    model = Student().to(device)
    run = pretrain if args.command == "pre" else task
    run(args, model, Vocab(), device, rng)
    torch.save(model.state_dict(), args.out / "model.pt")
    (args.out / "args.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
