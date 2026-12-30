"""The KMINI-2 encoder (PLAN.md section 3) and its pretraining heads (section 4).

12 layers, width 384, 6 heads, SwiGLU feed-forward of 1024, RMSNorm before each sublayer and after the last, rotary positions,
no biases, no dropout. With the 16,384-entry embedding table 27,534,720 parameters.

Later stages need only `load_encoder(folder)`: it gives the encoder (one vector per token) and the tokenizer. A folder holds
config.json, encoder.safetensors, heads.safetensors (pretraining heads, not needed later) and tokenizer.json.
"""
import json
import math
import os
import shutil
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

KIND = "kmini2-encoder"


@dataclass
class Config:
    vocab: int = 16384
    dim: int = 384
    layers: int = 12
    heads: int = 6
    ff: int = 1024
    rope_theta: float = 10000.0
    eps: float = 1e-6
    teacher_word: int = 1024
    teacher_sent: int = 1024
    pad: int = 0
    mask: int = 4
    n_special: int = 16


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def rotary(T, hd, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    f = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv)
    return f.cos(), f.sin()


def apply_rotary(x, cos, sin):
    """x: [B, H, T, hd]; the two halves of each head are rotated as pairs. Computed in x's own type: in float32 the backward
    pass would keep several float32 copies of q and k per layer (several GB at 32k tokens)."""
    a, b = x.chunk(2, -1)
    c, s = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    return torch.cat([a * c - b * s, a * s + b * c], -1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.hd = c.heads, c.dim // c.heads
        self.n1, self.n2 = RMSNorm(c.dim, c.eps), RMSNorm(c.dim, c.eps)
        self.qkv = nn.Linear(c.dim, 3 * c.dim, bias=False)
        self.o = nn.Linear(c.dim, c.dim, bias=False)
        self.w12 = nn.Linear(c.dim, 2 * c.ff, bias=False)
        self.w3 = nn.Linear(c.ff, c.dim, bias=False)

    def forward(self, x, mask, cos, sin):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        g, u = self.w12(self.n2(x)).chunk(2, -1)
        return x + self.w3(F.silu(g) * u)


class Encoder(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.dim, c.eps)

    def forward(self, ids, attn):
        """ids [B, T] int64, attn [B, T] bool (True for a real token). Returns [B, T, dim]."""
        T = ids.shape[1]
        cos, sin = rotary(T, self.c.dim // self.c.heads, self.c.rope_theta, ids.device)
        mask = attn[:, None, None, :]
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x, mask, cos, sin)
        return self.norm(x)


class Heads(nn.Module):
    """Masked words (tied to the embedding table), a map to the word teacher and a map to the sentence teacher."""

    def __init__(self, c: Config):
        super().__init__()
        self.mlm_dense = nn.Linear(c.dim, c.dim, bias=False)
        self.mlm_norm = RMSNorm(c.dim, c.eps)
        self.word_map = nn.Linear(c.dim, c.teacher_word, bias=False)
        self.sent_map = nn.Linear(c.dim, c.teacher_sent, bias=False)


class Pretrainer(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.enc = Encoder(c)
        self.heads = Heads(c)
        self.apply(self._init)
        for b in self.enc.blocks:                       # residual outputs scaled down with depth
            for w in (b.o.weight, b.w3.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * c.layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def mlm_logits(self, h):
        h = self.heads.mlm_norm(F.gelu(self.heads.mlm_dense(h)))
        return h @ self.enc.emb.weight.t()


def param_groups(model, wd):
    """Weight decay on the matrices of the blocks and heads; none on norms and the embedding table."""
    decay, rest = [], []
    for n, p in model.named_parameters():
        (decay if p.ndim == 2 and not n.startswith("enc.emb") else rest).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}]


def save_folder(model: Pretrainer, folder, tokenizer_path, about):
    from safetensors.torch import save_file
    os.makedirs(folder + ".part", exist_ok=True)
    enc = {k: v.detach().float().cpu().contiguous() for k, v in model.enc.state_dict().items()}
    heads = {k: v.detach().float().cpu().contiguous() for k, v in model.heads.state_dict().items()}
    save_file(enc, f"{folder}.part/encoder.safetensors")
    save_file(heads, f"{folder}.part/heads.safetensors")
    shutil.copyfile(tokenizer_path, f"{folder}.part/tokenizer.json")
    with open(f"{folder}.part/config.json", "w") as fh:
        json.dump({"kind": KIND, **asdict(model.c)}, fh, indent=1)
    with open(f"{folder}.part/about.json", "w") as fh:
        json.dump(about, fh, indent=1)
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.replace(folder + ".part", folder)


def load_encoder(folder, device="cpu"):
    """The encoder of a saved folder and its tokenizer (tokenizers.Tokenizer, with [CLS]/[SEP] added by its post-processor)."""
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    with open(f"{folder}/config.json") as fh:
        cfg = json.load(fh)
    assert cfg.pop("kind") == KIND, folder
    enc = Encoder(Config(**cfg))
    enc.load_state_dict(load_file(f"{folder}/encoder.safetensors"))
    return enc.to(device), Tokenizer.from_file(f"{folder}/tokenizer.json")
