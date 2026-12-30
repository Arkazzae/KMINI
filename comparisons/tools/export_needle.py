"""Build the two nearest Needle 3 sizes to KMINI from the publisher's checkpoint."""

import argparse
import importlib.metadata
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_needle import EXPORTS, suite


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    folder = ap.parse_args().folder.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    os.environ.update(CACTUS_TELEMETRY="0", DO_NOT_TRACK="1")
    assert not os.environ.get("CACTUS_NEEDLE_WEIGHTS")
    assert importlib.metadata.version("cactus-compute") == "4.4.2"

    import jax
    from cactus.agent import fetch
    from cactus.model.export import read_layers
    from cactus.model.finetune import rung
    from cactus.model.run import load_checkpoint
    from huggingface_hub import hf_hub_download

    revision = "d6c7d6a2e9655505e0f8e23339356dd1705900eb"
    assert fetch.MODEL_REVISIONS[3] == revision
    path = Path(
        hf_hub_download(
            "Cactus-Compute/needle3",
            "checkpoints/needle3.safetensors",
            revision=revision,
            token=False,
        )
    )
    assert (
        suite.file_hash(path) == "c234c70dccc7a9115e7c41ac2e41d3655fea3b85c245dd898b46179fb90c6c0c"
    )
    params, cfg, _ = load_checkpoint(str(path), return_run=True)
    target = 39996339
    sizes = {}
    for n in range(2, cfg.num_layers + 1):
        tree, _ = rung(params, cfg, n)
        sizes[n] = sum(v.size for v in jax.tree.leaves(tree))
        print(n, sizes[n], flush=True)

    lo = max((i for i in sizes if sizes[i] <= target), key=sizes.get)
    hi = min((i for i in sizes if sizes[i] >= target), key=sizes.get)
    assert (lo, hi) == (6, 7)
    for n in (lo, hi, 20):
        out = folder / f"needle3-{n}.cact"
        assert not out.exists()
        if n == 20:
            shutil.copyfile(fetch.fetch_weights(3), out)
        else:
            assert sizes[n] == EXPORTS[n][0]
            cmd = Path(sys.executable).with_name("cactus")
            subprocess.run([cmd, "build", path, "--layers", str(n), "--out", out], check=True)
        assert read_layers(str(out)) == n
        assert suite.file_hash(out) == EXPORTS[n][1]


if __name__ == "__main__":
    main()
