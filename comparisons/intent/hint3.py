"""Reproduce forced label ranking on HINT3 v2, including the shipped INT8 weights."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

import numpy as np
from huggingface_hub import hf_hub_download, snapshot_download
from model2vec import StaticModel
from sentence_transformers import SentenceTransformer
import torch

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / "models/kmini-2.4m/runtime"
HINT = "99965c892ea9a6801a87083d3861b0b04c91a4e7"
SETS = {
    "CureKart": (459, 20, "47bf651cafa8b8f476ca4bea3052ee9a29c5bc6a4d841f2162f12ad16064f5a0"),
    "PowerPlay11": (309, 55, "a2d5d03202e8ca116444162560647d0a7633c622fa782c09fe5cb7e196d462a9"),
    "SOFMattress": (253, 20, "9c4746f7cf445b5db276260e1c05b9e7b102fa2bca0ce1ace20f51df0ba53aae"),
}
REVISIONS = {
    "Arkazzae/KMINI-2.4M": "1232e3bdfbb9ce63494f1d32eef5b746a41e74fc",
    "minishlab/potion-base-2M": "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da",
    "minishlab/potion-base-8M": "bf8b056651a2c21b8d2565580b8569da283cab23",
    "sentence-transformers/static-retrieval-mrl-en-v1": "f60985c706f192d45d218078e49e5a8b6f15283a",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}


def words(name):
    bare = re.sub(r"^IN:", "", name)
    split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", bare)
    return " ".join(split.replace("_", " ").lower().split())


def examples(bot):
    n, width, expected = SETS[bot]
    url = f"https://raw.githubusercontent.com/hellohaptik/HINT3/{HINT}/dataset/v2/test/{bot.lower()}_test.csv"
    with urlopen(url, timeout=60) as response:
        raw = response.read()
    assert sha256(raw).hexdigest() == expected
    rows = [(r["sentence"].strip(), r["label"].strip())
            for r in csv.DictReader(io.StringIO(raw.decode("utf8"), newline=""))]
    rows = [(q, y) for q, y in rows if q and y and y != "NO_NODES_DETECTED"]
    names = sorted({y for _, y in rows}, key=words)
    options = list(map(words, names))
    assert len(rows) == n and len(names) == len(set(options)) == width
    return [q for q, _ in rows], options, np.array([names.index(y) for _, y in rows])


def desktop(work, data, weights, limit):
    for name in ("host.c", "kmini.c", "kmini.h"):
        shutil.copyfile(RUNTIME / name, work / name)
    if limit > 32:
        # Only the temporary desktop build gets larger arrays for PowerPlay11.
        header = work / "kmini.h"
        key = "#define KM_MAX_OPTIONS 32"
        assert header.read_text().count(key) == 1
        header.write_text(header.read_text().replace(key, f"#define KM_MAX_OPTIONS {limit}"))
    exe = work / "kmini"
    subprocess.run(["cc", "-O2", "-o", str(exe), "host.c", "kmini.c", "-lm"], check=True, cwd=work)
    predictions = {}
    for bot, (queries, labels, _) in data.items():
        if len(labels) > limit:
            continue
        lines = []
        for q in queries:
            # The host accepts one request per line. Newlines already separate words.
            fields = [q.replace("\n", " ").replace("\r", " "), *labels]
            assert all("|" not in t and "\0" not in t for t in fields)
            line = "|".join(fields) + "\n"
            assert len(line.encode()) < 8192
            lines.append(line)
        result = subprocess.run([exe, weights], input="".join(lines), text=True, check=True,
                                stdout=subprocess.PIPE)
        rows = [json.loads(s) for s in result.stdout.splitlines()]
        assert len(rows) == len(queries)
        assert all("error" in r or len(r["probs"]) == len(labels) for r in rows)
        predictions[bot] = np.array([r.get("best", -1) for r in rows])
    return predictions


def matches(encoded, data, at):
    vectors = np.asarray(encoded, dtype=np.float32)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-9)
    return {bot: np.array([np.argmax(vectors[[at[label] for label in labels]] @ vectors[at[q]])
                           for q in queries]) for bot, (queries, labels, _) in data.items()}


def evaluate():
    torch.set_num_threads(2)
    data = {bot: examples(bot) for bot in SETS}
    texts = sorted({text for queries, options, _ in data.values() for text in queries + options})
    at = {t: i for i, t in enumerate(texts)}
    for model, revision in REVISIONS.items():
        if model.startswith("Arkazzae/"):
            path = Path(hf_hub_download(model, "kmini1.bin", revision=revision, token=False))
            assert sha256(path.read_bytes()).hexdigest() == (
                "bfa6720c6f5c29d0b5eed6df822804adea481303a696822587ade4bbe53e4c1c")
            with tempfile.TemporaryDirectory() as work:
                standard = desktop(Path(work), data, path, 32)
                expanded = desktop(Path(work), data, path, 55)
                assert all(np.array_equal(standard[bot], expanded[bot]) for bot in standard)
                yield model, 2399011, 2399011, expanded, data
            continue
        path = Path(snapshot_download(model, revision=revision, token=False,
                                     allow_patterns=["*.json", "*.safetensors", "vocab.txt"]))
        if model.startswith("minishlab/"):
            st = StaticModel.from_pretrained(path)
            vec = st.encode(texts)
            count = int(st.embedding.shape[0] * st.embedding.shape[1])
            yield model, count, count, matches(vec, data, at), data
            continue
        st = SentenceTransformer(str(path), device="cpu", trust_remote_code=False)
        count = sum(p.numel() for p in st.parameters())
        vec = st.encode(texts, batch_size=64, show_progress_bar=False, convert_to_numpy=True)
        if "static-retrieval" in model:
            # This model consists of one mean-pooled table. Keeping its first d
            # columns is equivalent to truncating to d before L2 normalization.
            assert count == 30522 * 1024 and len(st) == 1
            for d in (64, 128, 1024):
                yield f"{model} ({d}d)", count, 30522 * d, matches(vec[:, :d], data, at), data
        else:
            yield model, count, count, matches(vec, data, at), data


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, help="Empty directory for a new run. Omit to verify the published run.")
    args = ap.parse_args()
    buf, flags = io.StringIO(), {}
    csvout = csv.writer(buf, lineterminator="\n")
    csvout.writerow("model parameters retained_parameters bot hits total errors top1_percent".split())
    for name, count, kept, predictions, data in evaluate():
        flags[name] = {}
        for bot, pred in predictions.items():
            gold = data[bot][-1]
            assert pred.shape == gold.shape
            hits = int(np.sum(pred == gold))
            flags[name][bot] = "".join("E" if p < 0 else str(int(p == y))
                                       for p, y in zip(pred, gold, strict=True))
            csvout.writerow([name, count, kept, bot, hits, len(gold), int(np.sum(pred < 0)),
                             f"{100 * hits / len(gold):.2f}"])
    files = {"hint3.csv": buf.getvalue(), "hint3.json": json.dumps(flags, indent=2) + "\n"}
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for key, value in files.items():
            with (args.out / key).open("x", encoding="utf-8") as f:
                f.write(value)
    else:
        for key, value in files.items():
            assert (HERE / key).read_text() == value, key
    print(buf.getvalue())


if __name__ == "__main__":
    main()
