"""Writes a trained student as one file of 8-bit weights for the C runtime.

Every matrix row is stored as a 32-bit scale and 8-bit integers (weight =
scale * integer). Biases, layer norms and the three smallest layers stay
32-bit floats. The same 8-bit weights are loaded back into the Python model
and scored on validation, so that the file's threshold and the reference
outputs for the C code come from exactly the weights that are shipped.
Reads validation only. See README.md for the input format.

File layout (little-endian):
   0  "KMN1"            4  version (1)        8  file size      12  CRC-32 of bytes 64..end
  16  n_word  n_char  n_grams  dim  hidden  match  heads  match_heads  teacher_dim  t_utt  t_opt
  60  threshold (float)
  64  number of sections, then per section: kind, offset, rows, cols
      kind 0: rows * cols floats
      kind 1: per row a float scale and cols int8, padded to a multiple of 4 bytes
"""
import argparse
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
from data import validation
from model import (
    N_CHAR,
    N_GRAMS,
    N_WORD,
    T_OPT,
    T_UTT,
    Student,
    Vocab,
    pack,
    probabilities,
)

MATCH_HEADS = 4
# name, source tensor, kind. Order is the section index used by the C code.
SECTIONS = [
    ("table", "table.weight", 1),
    ("up_w", "up.weight", 1), ("up_b", "up.bias", 0),
    ("conv_w", "conv.weight", 1), ("conv_b", "conv.bias", 0),
    ("norm1_w", "norm1.weight", 0), ("norm1_b", "norm1.bias", 0),
    ("att_in_w", "attn.in_proj_weight", 1), ("att_in_b", "attn.in_proj_bias", 0),
    ("att_out_w", "attn.out_proj.weight", 1), ("att_out_b", "attn.out_proj.bias", 0),
    ("norm2_w", "norm2.weight", 0), ("norm2_b", "norm2.bias", 0),
    ("ffn0_w", "ffn.0.weight", 1), ("ffn0_b", "ffn.0.bias", 0),
    ("ffn2_w", "ffn.2.weight", 1), ("ffn2_b", "ffn.2.bias", 0),
    ("norm3_w", "norm3.weight", 0), ("norm3_b", "norm3.bias", 0),
    ("attend_w", "attend.weight", 0), ("attend_b", "attend.bias", 0),
    ("match_w", "match.weight", 1), ("match_b", "match.bias", 0),
    ("teach_w", "to_teacher.weight", 1), ("teach_b", "to_teacher.bias", 0),
    ("sc0_w", "scorer.0.weight", 1), ("sc0_b", "scorer.0.bias", 0),
    ("sc3_w", "scorer.3.weight", 1), ("sc3_b", "scorer.3.bias", 0),
    ("fit_w", "fit.weight", 0), ("fit_b", "fit.bias", 0),
    ("menu0_w", "menu.0.weight", 0), ("menu0_b", "menu.0.bias", 0),
    ("menu2_w", "menu.2.weight", 0), ("menu2_b", "menu.2.bias", 0),
]


def as_rows(name, t):
    """A tensor as a 2-D float32 array in the order the C code reads it."""
    a = t.detach().cpu().numpy().astype(np.float32)
    if name == "conv.weight":            # [out, in, tap] -> [out, tap * in]: one tap after another
        a = a.transpose(0, 2, 1).reshape(a.shape[0], -1)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    return np.ascontiguousarray(a)


def quantise(a):
    top = np.abs(a).max(1)
    scale = (top / 127.0).astype(np.float32)
    safe = np.where(scale > 0, scale, 1.0).astype(np.float32)
    q = np.clip(np.rint(a / safe[:, None]), -127, 127).astype(np.int8)
    return scale, q


def restore(name, scale, q, shape):
    a = q.astype(np.float32) * scale[:, None]
    if name == "conv.weight":
        out, cin, k = shape
        a = a.reshape(out, k, cin).transpose(0, 2, 1)
    return torch.from_numpy(np.ascontiguousarray(a).reshape(shape))


def pack_file(state, threshold):
    """Returns the file's bytes and the state dict with the 8-bit weights put back as floats."""
    shipped, bodies, entries = dict(state), [], []
    for _, src, kind in SECTIONS:
        a = as_rows(src, state[src])
        if kind == 0:
            bodies.append(a.tobytes())
            entries.append((0, a.shape[0], a.shape[1]))
            continue
        scale, q = quantise(a)
        shipped[src] = restore(src, scale, q, tuple(state[src].shape))
        pad = (-a.shape[1]) % 4
        rec = np.zeros((a.shape[0], 4 + a.shape[1] + pad), dtype=np.uint8)
        rec[:, :4] = scale.view(np.uint8).reshape(-1, 4)
        rec[:, 4:4 + a.shape[1]] = q.view(np.uint8)
        bodies.append(rec.tobytes())
        entries.append((1, a.shape[0], a.shape[1]))
    # The table goes last: everything the C code reads for each word of each layer stays together in front.
    order = list(range(1, len(SECTIONS))) + [0]
    head_size = 64 + 4 + 16 * len(SECTIONS)
    offsets, at = {}, head_size
    for i in order:
        offsets[i] = at
        at += len(bodies[i])
    table = b"".join(struct.pack("<4I", entries[i][0], offsets[i], entries[i][1], entries[i][2])
                     for i in range(len(SECTIONS)))
    tail = struct.pack("<I", len(SECTIONS)) + table + b"".join(bodies[i] for i in order)
    head = struct.pack("<4sII", b"KMN1", 1, 64 + len(tail)) + struct.pack("<I", zlib.crc32(tail) & 0xFFFFFFFF)
    head += struct.pack("<11I", N_WORD, N_CHAR, N_GRAMS, 64, 128, 64, 4, MATCH_HEADS, 384, T_UTT, T_OPT)
    head += struct.pack("<f", threshold)
    assert len(head) == 64
    return head + tail, shipped


@torch.no_grad()
def predict(model, rows, batch=1024):
    model.eval()
    vocab = Vocab()
    device = next(model.parameters()).device
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        fields = pack(vocab, [r["text"] for r in chunk], [r["options"] for r in chunk], device)
        model.set_tables(vocab.tables(device))
        prob = probabilities(model(*fields)).cpu()
        for j, r in enumerate(chunk):
            yield {"id": r.get("id", i + j), "line": "|".join([r["text"], *r["options"]]),
                   "choice": int(prob[j].argmax()), "score": float(prob[j].max()), "core": r["core"],
                   "probs": prob[j, :len(r["options"])].tolist(), "target": r["target"]}


def calibrate(preds):
    """Sweep equal scores together because the runtime acts at or above the threshold."""
    ranked = sorted((p for p in preds if p["core"]), key=lambda p: -p["score"])
    correct = best = sum(r["target"] is None for r in ranked)
    threshold = 1.0
    i = 0
    while i < len(ranked):
        score = ranked[i]["score"]
        if not np.isfinite(score):
            raise ValueError("non-finite probability during calibration")
        while i < len(ranked) and ranked[i]["score"] == score:
            r = ranked[i]
            correct += int(r["choice"] == r["target"]) - int(r["target"] is None)
            i += 1
        if correct > best or score == 1.0:
            best, threshold = correct, score
    return {"accuracy": best / len(ranked), "threshold": threshold}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path, help="trained model.pt")
    ap.add_argument("--val", required=True, type=Path, help="validation menus in JSONL")
    ap.add_argument("--threshold", type=float, help="override calibration with a previously chosen threshold")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        ap.error("threshold must be between zero and one")
    if sys.byteorder != "little":
        ap.error("export requires a little-endian host")
    rows = validation(args.val)
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    model = Student()
    model.load_state_dict(state)
    if set(state) != {src for _, src, _ in SECTIONS}:
        raise ValueError("unexpected KMINI 2.4M checkpoint layout")
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("non-finite weights")
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    before = calibrate(list(predict(model, rows)))
    _, shipped = pack_file(state, 0.0)
    model.load_state_dict(shipped)
    preds = list(predict(model, rows))
    after = calibrate(preds)
    if args.threshold is not None:
        # Evaluate the same float32 value that will go into the file header.
        threshold = float(np.float32(args.threshold))
        core = [p for p in preds if p["core"]]
        correct = sum((p["choice"] if p["score"] >= threshold else None) == p["target"] for p in core)
        after = {"accuracy": correct / len(core), "threshold": threshold}
    blob, _ = pack_file(state, after["threshold"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "kmini1.bin").write_bytes(blob)
    with (args.out / "reference.jsonl").open("w", encoding="utf-8") as fh:
        for r in preds:
            if r["line"].isascii() and r["line"].isprintable() and r["line"].count("|") == len(r["probs"]):
                print(json.dumps(r), file=fh)
    stats = {"rows": len(rows), "calibration_rows": sum(p["core"] for p in preds),
             "float": before, "int8": after, "bytes": len(blob)}
    (args.out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
