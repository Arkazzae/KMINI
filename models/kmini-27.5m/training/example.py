"""Small offline run with a reduced model. From the model directory: python training/example.py"""
from pathlib import Path
import argparse
import torch

from model import Config
from passages import prepare
from pretrain import arguments, train
from stream import build
from tokenizer import train as fit_tokenizer


def example(root, stop=None):
    torch.set_num_threads(1)
    root.mkdir(exist_ok=False, parents=True)
    inputs = {}
    for name, phrase in [("fwedu","the reading room"), ("fw","a small gallery"), ("short","our local park")]:
        p = root / (name + ".txt")
        p.write_text("".join(f"Please book a visit to {phrase} for group number {i}.\n" for i in range(120)))
        inputs[name] = [p]
    prepare(inputs, root/"passages", set())
    fit_tokenizer(root/"passages", root/"tok", lines=100, skip=20, example=True)
    tokenizer = root/"tok/tokenizer.json"
    build(root/"passages", tokenizer, root/"stream", set(), budget=5500, cap=256,
          max_len=64, per=4, n_val=2, reserved=20)
    a = arguments(["--tokenizer", str(tokenizer), "--stream", str(root/"stream"),
                   "--out", str(root/"run"), "--device", "cpu", "--workers", "0",
                   "--tokens", "2400", "--accum", "2", "--measure-every", "2",
                   "--save-every", "2", "--keep-every", "3", "--log-every", "1"])
    a.stop_at = stop
    small = Config(dim=32, layers=2, heads=2, ff=64)
    train(a, small)
    return a, small


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("build/example"))
    example(p.parse_args().out)
