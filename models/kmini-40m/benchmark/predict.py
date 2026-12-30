"""Run a trusted unpacked KMINI distribution against text + tools only. No dispatch."""

from pathlib import Path
import argparse, sys, os, json, time, hashlib, platform, multiprocessing as mp


def digest(cases):
    return hashlib.sha256(
        json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def init(model_path, threads):
    global engine, kmini
    sys.path.insert(0, str(model_path))
    import kmini

    assert Path(kmini.__file__).resolve().parent == model_path
    kmini.torch.set_num_threads(threads)
    engine = kmini.engine_for()
    assert engine.cfg["model"] == "v36.1_36101" and engine.cfg["total"] == 39996339


def predict(r):
    assert set(r) == {"text", "tools"}
    try:
        p = kmini.compare(engine, r["text"], r["tools"])
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError) as e:
        return dict(call=None, error="input_" + type(e).__name__)
    assert p["executed"] is False
    return dict(call=p["proposal"], error=p["error"] or "")


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSON object mapping benchmark names to arrays of text/tools",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    root = args.model.resolve()
    assert (root / "kmini.py").is_file() and args.workers > 0 and args.threads > 0
    assert not args.out.exists()
    obj = json.loads(args.input.read_bytes())
    assert all(set(q) == {"text", "tools"} for rs in obj.values() for q in rs)
    import importlib.metadata

    meta = dict(
        python=platform.python_version(),
        torch=importlib.metadata.version("torch"),
        threads=args.threads,
        workers=args.workers,
        model="Arkazzae/KMINI-40M",
        revision="v36.1_36101",
        params=39996339,
        config_sha256=hashlib.sha256((root / "trial" / "config.json").read_bytes()).hexdigest(),
    )
    start = time.monotonic()
    with mp.get_context("spawn").Pool(
        args.workers, initializer=init, initargs=(root, args.threads)
    ) as pool:
        results = {}
        for name, cases in obj.items():
            output = []
            print("Begin", name, len(cases), digest(cases), flush=True)
            for i, p in enumerate(pool.imap(predict, cases, chunksize=4), 1):
                output.append(p)
                if i % 100 == 0:
                    print(name, i, "elapsed", round(time.monotonic() - start, 1), flush=True)
            results[name] = dict(input=digest(cases), output=output)
            tmp = args.out.with_suffix(".partial")
            tmp.write_text(
                json.dumps(
                    dict(metadata=meta, results=results), ensure_ascii=False, allow_nan=False
                )
            )
            print(
                name,
                len(output),
                sum(x["call"] is not None for x in output),
                "calls",
                sum(bool(x["error"]) for x in output),
                "errors",
                flush=True,
            )
        tmp.rename(args.out)


if __name__ == "__main__":
    main()
