#!/usr/bin/env python3
"""Collects the files of a firmware release after build.py has run.

  python3 firmware/esp8266/package.py WORKDIR OUT [--cpu 160] [--update]

OUT must be new or empty. It receives:
  kmini-1-esp8266.bin           the image for flash offset 0
  kmini-1-esp8266-notices.txt   the terms of the libraries linked into it
  kmini-1-esp8266-relink.zip    library sources, application objects and build.py, to link the image again
  SHA256SUMS

notices/linked.txt must agree with the linker map of the build; --update rewrites it.
"""
import collections
import hashlib
import re
import shutil
import subprocess as sp
import sys
import zipfile
from pathlib import Path

here = Path(__file__).resolve().parent
notices = here / "notices"
work, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
cpu = int(sys.argv[sys.argv.index("--cpu") + 1]) if "--cpu" in sys.argv else 80
build = work / f"build-{cpu}"
core = work / "esp8266-3.1.2"
name = "kmini-1-esp8266"
if out.exists() and any(out.iterdir()):
    sys.exit("Choose a new or empty output folder")
out.mkdir(parents=True, exist_ok=True)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        skip = shutil.ignore_patterns("*.elf", "*.a", "*.o", "*.bin", ".DS_Store", "__pycache__")
        shutil.copytree(src, dst, ignore=skip)
    else:
        shutil.copyfile(src, dst)


# Archive members with non-empty sections in RAM or flash, from the linker map.
image = build / "kmini.bin"
members = collections.defaultdict(set)
for line in (build / "kmini.map").read_text().split("Linker script and memory map")[-1].splitlines():
    m = re.search(r"0x([0-9a-f]+)\s+0x([0-9a-f]+)\s+(\S+\.a)\(([^)]+)\)", line)
    if m and 0x3FFE8000 <= int(m[1], 16) < 0x40400000 and int(m[2], 16) > 0:
        members[Path(m[3]).name].add(m[4])
linked = f"{name}.bin  SHA-256 {digest(image)}\nmain.cpp.o\nkmini.c.o\n\n" + "".join(
    archive + "\n" + "".join(f"  {member}\n" for member in sorted(found)) + "\n"
    for archive, found in sorted(members.items()))
if "--update" in sys.argv:
    (notices / "linked.txt").write_text(linked)
elif (notices / "linked.txt").read_text() != linked:
    sys.exit("notices/linked.txt does not describe this build; check the notices, then run with --update")

shutil.copyfile(image, out / f"{name}.bin")
with (out / f"{name}-notices.txt").open("wb") as text:
    for f in [notices / "README.md", *sorted(notices.glob("*.txt"))]:
        text.write(f.name.encode() + b"\n\n" + f.read_bytes() + b"\n\n")

kit = out / f"{name}-relink"
for part in ["cores/esp8266", "variants/generic", "LICENSE", "bootloaders/eboot", "tools/sdk/uzlib/src",
             "tools/sdk/uzlib/LICENSE", "tools/sdk/uzlib/Makefile"]:
    copy(core / part, kit / "library" / part)
module = work / "string_pgmspace.c"
if not module.exists():
    sp.run(["curl", "-fsSL", "--retry", "2", "-o", str(module),
            "https://raw.githubusercontent.com/earlephilhower/newlib-xtensa/"
            "96d752aed1b0586713d8c14f05853f89067111b2/newlib/libc/sys/xtensa/string_pgmspace.c"], check=True)
if digest(module) != "764ffcbb041ea0a8aeab080df6974a255386e3e971cdf06aaa679a3e3e8afa0b":
    sys.exit("SHA-256 " + str(module))
copy(module, kit / "library/newlib/string_pgmspace.c")
copy(work / "toolchain/xtensa-lx106-elf/include/sys/pgmspace.h", kit / "library/newlib/sys/pgmspace.h")
for obj in ["main.cpp.o", "kmini.c.o"]:
    copy(build / obj, kit / "objects" / obj)
copy(notices, kit / "notices")
copy(here / "build.py", kit / "build.py")
copy(here / "relink.md", kit / "README.md")

files = sorted(f for f in kit.rglob("*") if f.is_file())
(kit / "SHA256SUMS").write_text("".join(f"{digest(f)}  {f.relative_to(kit)}\n" for f in files))
with zipfile.ZipFile(out / f"{name}-relink.zip", "w") as z:
    for f in [*files, kit / "SHA256SUMS"]:
        data = f.read_bytes()
        if f.is_symlink() or any(mark in data for mark in (b"/Users/", b"/home/", str(work.parent).encode())):
            sys.exit(f"A local path is stored in {f}")
        entry = zipfile.ZipInfo(str(f.relative_to(out)), (2020, 1, 1, 0, 0, 0))
        entry.external_attr = 0o100644 << 16
        z.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
shutil.rmtree(kit)
sums = "".join(f"{digest(f)}  {f.name}\n" for f in sorted(out.iterdir()))
(out / "SHA256SUMS").write_text(sums)
print(sums, end="")
