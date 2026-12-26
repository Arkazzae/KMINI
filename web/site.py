#!/usr/bin/env python3
"""Assembles the installer page in a new, empty folder. Opens no serial port.

  npm ci --prefix web --ignore-scripts --no-audit --no-fund
  python3 -B web/site.py OUT [--firmware FILE] [--local-weights FILE]

The firmware comes from the GitHub release unless --firmware names a local copy. Either way
its size and SHA-256 must match flash.js. The page downloads the weights from Hugging Face.
--local-weights serves them from the page itself instead, to test before the Hugging Face
repository is public; do not publish a site built with it.
"""
import argparse
import csv
import hashlib
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
RELEASE = "https://github.com/Arkazzae/KMINI/releases/download/kmini-1-v0.1.0/"
ESPTOOL_SHA256 = "d6a4b0b7c9b747a7370cfa976164a962f56332d5faa7c3b45cdb95a2a8b1d456"


def pinned(flash_js):
    """Name, size and SHA-256 of each image, as flash.js states them."""
    found = re.findall(r"name: '([^']+)', url: [^,]+, address: [^,]+, bytes: (\d+),\s*sha256: '([0-9a-f]{64})'",
                       flash_js)
    assert len(found) == 2, found
    return {name: (int(size), digest) for name, size, digest in found}


def checked(data, name, images):
    size, digest = images[name]
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{name} does not match flash.js (size or SHA-256)")
    return data


def publish_paper(out):
    """Build the plot directly from the same two seed columns as Figure 1."""
    for name in ("KMINI.pdf", "checkpoints.csv"):
        shutil.copyfile(ROOT / "paper" / name, out / name)
    # Keep a flat, source-only archive. BibTeX builds the bibliography from
    # references.bib and the original ACL style included alongside main.tex.
    with zipfile.ZipFile(out / "KMINI-source.zip", "w") as archive:
        for name in ("main.tex", "acl.sty", "acl_natbib.bst", "references.bib", "checkpoints.csv"):
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 12, 26, 0, 0, 0)), (ROOT / "paper" / name).read_bytes(),
                             compress_type=zipfile.ZIP_DEFLATED)
    with (out / "checkpoints.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    points = [(int(r["step"]) // 1000, (float(r["em_1"]) + float(r["em_2"])) / 2)
              for r in rows]
    if [x for x, _ in points] != list(range(20, 261, 20)) or not all(44 <= y <= 50 for _, y in points):
        raise ValueError("Check the chart scale and update the accompanying text")

    def x(step):
        return 48 + (step - 20) * 1.7

    def y(em):
        return 14 + (50 - em) * 19

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="480" height="184" viewBox="0 0 480 184">',
           '<g fill="#4c565e" font-family="system-ui, sans-serif" font-size="14">']
    for value in (44, 46, 48, 50):
        svg += [f'<text x="0" y="{y(value)+5}">{value}%</text>',
                f'<path d="M48 {y(value)}H456" stroke="#d7d9d9"/>']
    for step in range(20, 261, 40):
        svg.append(f'<text x="{x(step)}" y="150" text-anchor="middle">{step}k</text>')
    svg.append('<text x="252" y="178" text-anchor="middle">Pretraining steps</text></g>')
    path = " ".join(f"{x(step):g},{y(value):g}" for step, value in points)
    svg.append(f'<polyline points="{path}" fill="none" stroke="#1949c5" stroke-width="2.5"/>')
    for step, value in points:
        svg.append(f'<circle cx="{x(step):g}" cy="{y(value):g}" r="4" fill="#1949c5"/>')
    (out / "extraction.svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="new, empty output folder")
    parser.add_argument("--firmware", type=Path, help="local kmini-1-esp8266.bin")
    parser.add_argument("--local-weights", type=Path, help="local kmini1.bin, for testing only")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("choose a new or empty folder")
    bundle = WEB / "node_modules/esptool-js/bundle.js"
    if not bundle.is_file():
        parser.error("run npm ci --prefix web --ignore-scripts first")
    if hashlib.sha256(bundle.read_bytes()).hexdigest() != ESPTOOL_SHA256:
        parser.error("unexpected esptool-js bundle")

    flash_js = (WEB / "flash.js").read_text()
    images = pinned(flash_js)
    firmware = "kmini-1-esp8266.bin"
    if args.firmware:
        data = args.firmware.read_bytes()
    else:
        with urllib.request.urlopen(RELEASE + firmware, timeout=60) as response:
            data = response.read(images[firmware][0] + 1)
    out.mkdir(parents=True, exist_ok=True)
    (out / firmware).write_bytes(checked(data, firmware, images))
    if args.local_weights:
        (out / "kmini1.bin").write_bytes(checked(args.local_weights.read_bytes(), "kmini1.bin", images))
        line = re.search(r"export const WEIGHTS_URL = '[^']+';", flash_js)
        flash_js = flash_js.replace(line[0], "export const WEIGHTS_URL = 'kmini1.bin';")
    (out / "flash.js").write_text(flash_js)
    publish_paper(out)

    for name in ("index.html", "style.css", "install.js", "try.js", "serial.js"):
        shutil.copyfile(WEB / name, out / name)
    shutil.copyfile(WEB / "assets/banner.jpg", out / "banner.jpg")
    shutil.copyfile(WEB / "assets/mark.png", out / "mark.png")
    shutil.copytree(WEB / "fonts", out / "fonts")
    vendor = out / "vendor"
    vendor.mkdir()
    shutil.copyfile(bundle, vendor / "esptool.js")
    modules = WEB / "node_modules"
    deflate = (modules / "pako/lib/zlib/deflate.js").read_text().split("const ", 1)[0]
    notices = [
        "esptool-js 0.7.1, Copyright (c) 2023 Espressif Systems (Shanghai) Co. Ltd.",
        "https://github.com/espressif/esptool-js",
        (modules / "esptool-js/LICENSE").read_text(),
        "pako, https://github.com/nodeca/pako",
        (modules / "pako/LICENSE").read_text(),
        "\n".join(line for line in deflate.splitlines() if line.startswith("//")),
        "atob-lite, https://www.npmjs.com/package/atob-lite",
        (modules / "atob-lite/LICENSE.md").read_text(),
        "Public Sans, https://github.com/uswds/public-sans",
        (WEB / "fonts/OFL.txt").read_text(),
    ]
    (vendor / "notices.txt").write_text("\n\n".join(notices) + "\n", encoding="utf-8")
    folder = ROOT / "models/kmini-2.4m/firmware/esp8266/notices"
    with (vendor / "firmware.txt").open("wb") as text:
        for path in [folder / "README.md", *sorted(folder.glob("*.txt"))]:
            text.write(path.name.encode() + b"\n\n" + path.read_bytes() + b"\n\n")
    (out / ".nojekyll").touch()
    print(out)


if __name__ == "__main__":
    main()
