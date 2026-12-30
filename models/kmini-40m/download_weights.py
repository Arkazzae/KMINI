"""Fetch only the 26 release tensors after cloning KMINI from GitHub."""
import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REVISION = "d4df32f09f4441c9e55ca612742a6ad547ca79ff"
BASE = f"https://huggingface.co/Arkazzae/KMINI-40M/resolve/{REVISION}/"


def checksum(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    weights = [line.split("  ", 1) for line in lines if line.endswith(".safetensors")]
    if len(weights) != 26:
        raise ValueError("Unexpected release manifest")
    for expected, name in weights:
        destination = ROOT / name
        if not destination.resolve().is_relative_to(ROOT) or destination.is_symlink():
            raise ValueError("Unexpected weight location")
        if destination.exists():
            if checksum(destination) != expected:
                raise ValueError(f"{name} has different contents. Move it aside before retrying.")
            continue
        destination.parent.mkdir(exist_ok=True, parents=True)
        print(f"Downloading {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            part = Path(tmp) / "download"
            with urllib.request.urlopen(BASE + name, timeout=120) as stream, part.open("xb") as f:
                while chunk := stream.read(1024 * 1024):
                    f.write(chunk)
                    if f.tell() > 200 * 1024**2:
                        raise ValueError("Unexpected file size")
            if checksum(part) != expected:
                raise ValueError(f"Incorrect SHA-256 for {name}")
            os.link(part, destination)
    print("All 26 tensors match the release manifest.")


if __name__ == "__main__":
    main()
