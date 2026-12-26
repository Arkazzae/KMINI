"""KMINI 2.4M, the 2,399,011-parameter student.

Each word gets two hash lookups and the mean of its character 3–5-gram
vectors. A convolution and one self-attention layer mix the words. Both
sides of a request/label pair use the same encoder. The scorer compares
pooled vectors, token matches in four subspaces and matching word stems.
A small final network adjusts each logit relative to the other options.
The fixed logit for none is zero.
"""
import hashlib
import re
import unicodedata

import torch
import torch.nn.functional as F
from torch import nn

_TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def norm_text(s):
    """Lowercase, fold curly apostrophes, keep words and contractions only."""
    s = unicodedata.normalize("NFKC", s).replace("\u2019", "'").lower()
    return " ".join(_TOK.findall(s))


def stem(w):
    """Crude suffix stripping, enough to match 'alarms' with 'alarm'."""
    for suffix in ("ing", "ed", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[:-len(suffix)]
    return w


N_WORD, N_CHAR, N_GRAMS = 20480, 12288, 16
T_UTT, T_OPT = 24, 8
PAD = 0


def bucket(kind, s, n):
    return 1 + int(hashlib.blake2b((kind + s).encode(), digest_size=8).hexdigest(), 16) % (n - 1)


class Vocab:
    """Every distinct word gets an id and its hashed features, computed once."""

    def __init__(self, n_word=N_WORD, n_char=N_CHAR, n_grams=N_GRAMS):
        self.n_word, self.n_char, self.n_grams = n_word, n_char, n_grams
        self.ids = {"": 0}
        self.w1, self.w2, self.grams, self.stems = [0], [0], [[0] * n_grams], [0]
        self.stem_ids = {"": 0}
        self.cache = {}

    def word(self, tok):
        i = self.ids.get(tok)
        if i is None:
            i = self.ids[tok] = len(self.w1)
            self.w1.append(bucket("w", tok, self.n_word))
            self.w2.append(bucket("v", tok, self.n_word))
            marked = "<" + tok + ">"
            found = [marked[j:j + n] for n in (3, 4, 5) for j in range(len(marked) - n + 1)][:self.n_grams]
            g = [self.n_word + bucket("c", x, self.n_char) for x in found]
            self.grams.append(g + [0] * (self.n_grams - len(g)))
            self.stems.append(self.stem_ids.setdefault(stem(tok), len(self.stem_ids)))
        return i

    def encode(self, text, max_tokens):
        key = (text, max_tokens)
        out = self.cache.get(key)
        if out is None:
            toks = norm_text(text).split()[:max_tokens]
            out = self.cache[key] = [self.word(t) for t in toks] + [0] * (max_tokens - len(toks))
        return out

    def tables(self, device):
        return (torch.tensor(self.w1, device=device), torch.tensor(self.w2, device=device),
                torch.tensor(self.grams, device=device), torch.tensor(self.stems, device=device))


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        dim, hidden, match, heads, teacher_dim = 64, 128, 64, 4, 384
        self.word_drop, self.match_heads = 0.1, 4
        self.table = nn.Embedding(N_WORD + N_CHAR, dim, padding_idx=PAD)
        self.up = nn.Linear(dim, hidden)
        self.conv = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.norm1 = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden))
        self.norm3 = nn.LayerNorm(hidden)
        self.attend = nn.Linear(hidden, 1)
        self.match = nn.Linear(hidden, match)
        self.to_teacher = nn.Linear(hidden, teacher_dim)
        n_in = 2 * hidden + 6 * self.match_heads + 4 + 3
        self.scorer = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(0.1),
                                    nn.Linear(hidden, hidden), nn.ReLU())
        self.fit = nn.Linear(hidden, 1)
        self.menu = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))
        nn.init.normal_(self.table.weight, std=0.1)
        nn.init.zeros_(self.menu[-1].weight)
        nn.init.zeros_(self.menu[-1].bias)
        with torch.no_grad():
            self.table.weight[PAD].zero_()
        self.feat = None

    def encoder_parameters(self):
        names = ("table", "up", "conv", "norm1", "attn", "norm2", "ffn", "norm3", "attend")
        return [p for n, p in self.named_parameters() if n.split(".")[0] in names]

    def head_parameters(self):
        enc = {id(p) for p in self.encoder_parameters()}
        return [p for p in self.parameters() if id(p) not in enc]

    def set_tables(self, tables):
        self.feat = tables

    def encode(self, ids):
        """word ids [N, T] -> token vectors [N, T, H], pooled [N, H], pooling weights [N, T], mask."""
        w1, w2, grams, _ = self.feat
        mask = ids != PAD
        g = grams[ids]
        gv = self.table(g)
        count = (g != PAD).sum(-1, keepdim=True).clamp(min=1)
        word = self.table(w1[ids]) + self.table(w2[ids])
        if self.training and self.word_drop > 0:
            keep = (torch.rand(ids.shape, device=ids.device) >= self.word_drop).unsqueeze(-1)
            word = word * keep
        x = self.up(word + gv.sum(-2) / count)
        x = self.norm1(x + F.relu(self.conv(x.transpose(1, 2)).transpose(1, 2)))
        x = x * mask.unsqueeze(-1)
        empty = ~mask.any(1, keepdim=True)
        a, _ = self.attn(x, x, x, key_padding_mask=~(mask | empty), need_weights=False)
        x = self.norm2(x + a)
        x = self.norm3(x + self.ffn(x))
        x = x * mask.unsqueeze(-1)
        weight = torch.softmax(self.attend(x).squeeze(-1).masked_fill(~mask, -1e4), -1) * mask
        pooled = (weight.unsqueeze(-1) * x).sum(1)
        return x, pooled, weight, mask

    def embed(self, ids):
        return self.to_teacher(self.encode(ids)[1])

    def forward(self, utt, opt, opt_mask, with_teacher=False):
        """utt [B, Tu], opt [B, K, To] word ids, opt_mask [B, K] -> logits [B, K]."""
        stems = self.feat[3]
        B, K, To = opt.shape
        Tu, Hm = utt.shape[1], self.match_heads
        ux, u, ua, um = self.encode(utt)
        ox, o, oa, om = self.encode(opt.reshape(B * K, To))
        ox, o, oa, om = ox.reshape(B, K, To, -1), o.reshape(B, K, -1), oa.reshape(B, K, To), om.reshape(B, K, To)
        # Word against word, in a few subspaces: [B, K, Hm, To, Tu].
        mu = F.normalize(self.match(ux).reshape(B, Tu, Hm, -1), dim=-1)
        mo = F.normalize(self.match(ox).reshape(B, K, To, Hm, -1), dim=-1)
        sim = torch.einsum("bkthm,bshm->bkhts", mo, mu)
        sim = sim.masked_fill(~um[:, None, None, None, :], -1.0)
        lab_max = sim.max(-1).values                                            # [B, K, Hm, To]
        utt_max = sim.masked_fill(~om[:, :, None, :, None], -1.0).max(-2).values  # [B, K, Hm, Tu]
        n_o, n_u = om.sum(-1).clamp(min=1), um.sum(-1, keepdim=True).clamp(min=1)
        omh, umh = om[:, :, None, :], um[:, None, None, :]
        cover = torch.cat([
            (oa[:, :, None, :] * lab_max).sum(-1), (lab_max * omh).sum(-1) / n_o[..., None],
            lab_max.masked_fill(~omh, 1.0).min(-1).values,
            (ua[:, None, None, :] * utt_max).sum(-1), (utt_max * umh).sum(-1) / n_u[..., None],
            utt_max.masked_fill(~umh, -1.0).max(-1).values,
        ], -1)                                                                  # [B, K, 6 * Hm]
        same = (stems[opt][..., None] == stems[utt][:, None, None, :]) & om[..., None] & um[:, None, None, :]
        ex_lab, ex_utt = same.any(-1).float(), same.any(-2).float()
        exact = torch.stack([(oa * ex_lab).sum(-1), ex_lab.sum(-1) / n_o,
                             (ua[:, None, :] * ex_utt).sum(-1), ex_utt.sum(-1) / n_u], -1)
        ue = u[:, None, :].expand(-1, K, -1)
        tu, to = self.to_teacher(u), self.to_teacher(o)
        extra = torch.stack([F.cosine_similarity(ue, o, dim=-1),
                             F.cosine_similarity(tu[:, None, :], to, dim=-1), n_o.float() / T_OPT], -1)
        pooled = torch.cat([ue * o, (ue - o).abs()], -1)
        h = self.scorer(torch.cat([pooled, cover, exact, extra], -1))
        f = self.fit(h).squeeze(-1)
        neg = f.masked_fill(~opt_mask, -1e4)
        top2 = neg.topk(min(2, K), dim=1).values
        second = top2[:, -1:] if K > 1 else top2[:, :1]
        best_other = torch.where(neg == top2[:, :1], second, top2[:, :1])
        mean = (f * opt_mask).sum(1, keepdim=True) / opt_mask.sum(1, keepdim=True).clamp(min=1)
        size = opt_mask.sum(1, keepdim=True).float().expand_as(f) / 6.0
        rel = torch.stack([f, f - best_other, f - mean, size], -1).clamp(-20.0, 20.0)
        logits = (f + self.menu(rel).squeeze(-1)).masked_fill(~opt_mask, -1e4)
        if with_teacher:
            return logits, tu, to
        return logits


def teacher_loss(pred, target):
    return (1.0 - F.cosine_similarity(pred, target, dim=-1)).mean()


def task_loss(logits, target, opt_mask):
    B = logits.shape[0]
    full = torch.cat([torch.zeros(B, 1, device=logits.device), logits], 1)
    ce = F.cross_entropy(full, target + 1)
    fit = torch.zeros_like(logits)
    rows = torch.nonzero(target >= 0).squeeze(-1)
    fit[rows, target[rows]] = 1.0
    bce = F.binary_cross_entropy_with_logits(logits, fit, reduction="none")
    return ce + 0.5 * (bce * opt_mask).sum() / opt_mask.sum()


def pack(vocab, utterances, menus, device):
    K = max(len(m) for m in menus)
    utt = torch.tensor([vocab.encode(t, T_UTT) for t in utterances], device=device)
    opt = torch.tensor([[vocab.encode(m[i], T_OPT) if i < len(m) else [0] * T_OPT for i in range(K)]
                        for m in menus], device=device)
    mask = torch.tensor([[i < len(m) for i in range(K)] for m in menus], device=device)
    return utt, opt, mask


def probabilities(logits):
    """Add the fixed logit for none. Return just the option probabilities."""
    return torch.softmax(F.pad(logits, (1, 0)), 1)[:, 1:]
