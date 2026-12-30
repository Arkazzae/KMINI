"""Replay the released Needle 2 engine on the same inputs as Needle 3. Linux x86-64."""

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_needle import parse, suite

REVISION = "32e9e3a93b205f786929697446ae669cf0a84579"
WHEEL = "13a84e6c73095fd175b11d46a30a984b62123d94421b769c107074aff7f65c2b"
ENGINE = "9fa5386d3e3a8ee17914fb23643bc5f5c906b683fa33561e79c5445dd78bc389"


def predict(row):
    import needle

    try:
        with needle.Needle(tools=row["tools"]) as model:
            response = model.complete(row["text"], max_new_tokens=512)
        return parse(response)
    except (RuntimeError, ValueError, UnicodeError) as exc:
        return {"call": None, "error": type(exc).__name__}


TIME_LIMIT = 180


def isolated(row):
    # A single blocked native call must not hold up the whole evaluation.
    try:
        job = subprocess.run(
            [sys.executable, "-IB", str(Path(__file__).resolve()), "--one"],
            input=json.dumps(row).encode(),
            timeout=TIME_LIMIT,
            capture_output=True,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"call": None, "error": "timeout"}
    if job.returncode < 0:
        return {"call": None, "error": "native_crash"}
    job.check_returncode()
    return json.loads(job.stdout)


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=1)
    for name in ("wheel", "input", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    assert not args.out.exists() and args.workers > 0
    assert suite.file_hash(args.wheel) == WHEEL
    assert importlib.metadata.version("cactus-needle") == "2.0.15"
    lib = args.wheel.resolve().with_name("libneedle.so")
    if not lib.exists():
        with zipfile.ZipFile(args.wheel) as z, lib.open("xb") as f:
            f.write(z.read("needle/libneedle.so"))
    assert suite.file_hash(lib) == ENGINE
    os.environ.update(
        NEEDLE_TELEMETRY="0", DO_NOT_TRACK="1", NEEDLE_THREADS="1", NEEDLE2_LIB_PATH=str(lib)
    )
    cases = json.loads(args.input.read_bytes())
    assert set(cases) == set(suite.MANIFEST)
    for dataset, rows in cases.items():
        assert suite.digest(rows) == suite.MANIFEST[dataset]["input_sha256"]
        assert all(set(r) == {"text", "tools"} for r in rows)

    obj = {
        "metadata": {
            "model": "Cactus-Compute/needle2",
            "params": 45000000,
            "param_source": "rounded model card size",
            "revision": REVISION,
            "engine": "2.0.4",
            "engine_sha256": ENGINE,
            "python": platform.python_version(),
            "system": platform.system(),
            "arch": platform.machine(),
            "library": "cactus-needle==2.0.15",
            "precision": "CQ2",
            "max_new_tokens": 512,
            "threads": 1,
            "workers": args.workers,
            "timeout_seconds": TIME_LIMIT,
        },
        "results": {},
    }
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for dataset, rows in cases.items():
            output = []
            for result in pool.map(isolated, rows):
                if result["error"] in ("timeout", "native_crash"):
                    print(dataset, len(output), result["error"], flush=True)
                output.append(result)
                if len(output) % 100 == 0:
                    print(dataset, len(output), round(time.monotonic() - started, 1), flush=True)
            obj["results"][dataset] = {"input": suite.digest(rows), "output": output}
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


if __name__ == "__main__":
    if sys.argv[1:] == ["--one"]:
        print(json.dumps(predict(json.load(sys.stdin))))
    else:
        main()
