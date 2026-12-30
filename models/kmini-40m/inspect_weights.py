"""Verify the KMINI 40M weight files and count fitted values without loading PyTorch."""

from pathlib import Path
import math, json, hashlib

ROOT = Path(__file__).resolve().parent


def tensors(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        assert 0 < n < 10_000_000
        header = json.loads(f.read(n))
    count = 0
    offset = 0
    entries = [v for k, v in header.items() if k != "__metadata__"]
    for entry in sorted(entries, key=lambda d: d["data_offsets"]):
        assert entry["dtype"] == "F32"
        assert all(type(x) is int and x >= 0 for x in entry["shape"])
        elements = math.prod(entry["shape"])
        begin, end = entry["data_offsets"]
        assert begin == offset and end - begin == 4 * elements
        offset = end
        count += elements
    assert 8 + n + offset == path.stat().st_size
    return count


def main():
    if not __debug__:
        raise SystemExit("Run without -O")
    files = 0
    nbytes = 0
    neural = 0
    cfg = None
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if name != "trial/config.json" and not name.endswith(".safetensors"):
            continue
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT)
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
        if name == "trial/config.json":
            cfg = json.loads(path.read_bytes())
            continue
        n = tensors(path)
        files += 1
        neural += n
        nbytes += path.stat().st_size
        print(f"{n:>12,}  {name}")
    assert files == 26 and cfg["model"] == "v36.1_36101"
    coefficients = [v for row in cfg["policy"]["coeff"] for v in row]
    assert all(type(v) in (float, int) and math.isfinite(v) for v in coefficients)
    assert len(coefficients) == 6 and neural == cfg["neural"]
    total = neural + len(coefficients)
    assert total == cfg["total"] == 39_996_339
    print(f"{files} files, {nbytes:,} bytes")
    print(
        f"{neural:,} neural parameters + {len(coefficients)} scalar coefficients = {total:,} fitted parameters"
    )


if __name__ == "__main__":
    main()
