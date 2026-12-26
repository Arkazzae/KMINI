#!/usr/bin/env python3
"""Cross-builds the ESP8266 firmware without a global Arduino or PlatformIO install.

  python3 firmware/esp8266/build.py WORKDIR [--cpu 160] [--core-only] [--library DIR] [--objects DIR]

WORKDIR receives the Arduino core for the ESP8266 (3.1.2) and the xtensa-lx106-elf
compiler (GCC 10.3). Both archives are checked against pinned SHA-256 values before
use; put core.zip and lx106.tgz there yourself to build without a network.
The result is WORKDIR/build-80/kmini.bin (build-160 with --cpu 160), to be written at flash offset 0.
On Apple Silicon the compiler runs under Rosetta.

--library DIR builds the Arduino core, the board variant and newlib's PROGMEM string functions
from the sources in DIR instead of the downloaded archives, and --objects DIR links the
application from main.cpp.o and kmini.c.o in DIR. The relink package of a release uses both.
"""
import hashlib
import platform
import shutil
import subprocess as sp
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

here = Path(__file__).resolve().parent
runtime = here.parent.parent / "runtime"
work = Path(sys.argv[1]).resolve()
work.mkdir(parents=True, exist_ok=True)
cpu = int(sys.argv[sys.argv.index("--cpu") + 1]) if "--cpu" in sys.argv else 80
assert cpu in (80, 160)
tmp = work / f"build-{cpu}"
tmp.mkdir(exist_ok=True)


def folder(flag):
    return Path(sys.argv[sys.argv.index(flag) + 1]).resolve() if flag in sys.argv else None


library, objects = folder("--library"), folder("--objects")


def digest(f):
    h = hashlib.sha256()
    with f.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get(name, url, expected):
    f = work / name
    if not f.exists():
        sp.run(["curl", "-fsSL", "--retry", "2", "-o", str(f), url], check=True)
    if digest(f) != expected:
        raise RuntimeError("SHA-256 " + str(f))
    return f


mac = platform.system() == "Darwin"
host = "x86_64-apple-darwin14" if mac else "x86_64-linux-gnu"
corezip = get("core.zip", "https://github.com/esp8266/Arduino/releases/download/3.1.2/esp8266-3.1.2.zip",
              "b3f47686d7783c120c2f10bf82788f921c53db8642cc87012599abb6e335b182")
toolzip = get("lx106.tgz", "https://github.com/earlephilhower/esp-quick-toolchain/releases/download/3.1.0-gcc10.3/"
              + host + ".xtensa-lx106-elf-e5f9fec.220621.tar.gz",
              "e58d166d4c9925585bea67b69dd82b295d86faaac2fe7c74b26ca61e87249e1d" if mac
              else "89d21f38a516e34e0bb44df7e30ef6b1bc2f7f125aae3b7986e5cae545a3ed83")
root, tool = work / "esp8266-3.1.2", work / "toolchain"
bin_ = tool / "bin"
if not root.exists():
    sp.run(["unzip", "-q", str(corezip), "-d", str(work)], check=True)
if not tool.exists():
    tool.mkdir()
    sp.run(["tar", "-xzf", str(toolzip), "-C", str(tool), "--strip-components=1"], check=True)
sdk = root / "tools/sdk"
libc = sdk / "libc/xtensa-lx106-elf"
core = (library or root) / "cores/esp8266"
gcc, gpp = str(bin_ / "xtensa-lx106-elf-gcc"), str(bin_ / "xtensa-lx106-elf-g++")


def run(*a):
    sp.run([str(x) for x in a], cwd=tmp, check=True)


mmu = ["-DMMU_IRAM_SIZE=0x8000", "-DMMU_ICACHE_SIZE=0x8000"]
common = ("-Os -mlongcalls -mtext-section-literals -ffunction-sections -fdata-sections -falign-functions=4 "
          "-fipa-pta -free -fno-exceptions -Werror=return-type -D__ets__ -DICACHE_FLASH -U__STRICT_ANSI__ "
          "-D_GNU_SOURCE -DESP8266 -DNONOSDK22x_190703=1 -DLWIP_OPEN_SRC -DTCP_MSS=536 -DLWIP_FEATURES=1 "
          "-DLWIP_IPV6=0 -DARDUINO=10819 -DARDUINO_ESP8266_GENERIC -DARDUINO_ARCH_ESP8266 -DFLASHMODE_DIO "
          "-DLED_BUILTIN=2").split()
common += [f"-DF_CPU={cpu}000000L", '-DARDUINO_BOARD="ESP8266_GENERIC"', '-DARDUINO_BOARD_ID="generic"', *mmu]
include = ["-I" + str(p) for p in (sdk / "include", sdk / "lwip2/include", libc / "include", tmp, core,
                                   (library or root) / "variants/generic", runtime, tool / "include")]


def build(f):
    out = tmp / (f.name + ".o")      # the linker script places code in flash by these names
    if core in f.parents and out.exists() and out.stat().st_mtime > f.stat().st_mtime:
        return out
    lang = {".c": ["-std=gnu17", "-fno-inline-functions", "-Wno-implicit-function-declaration"],
            ".cpp": ["-fno-rtti", "-std=gnu++17"], ".S": ["-x", "assembler-with-cpp"]}[f.suffix]
    if runtime in f.parents:            # the model's arithmetic: speed over size
        lang = ["-std=gnu17", "-O2", "-Wall", "-Wextra"]
    run(gpp if f.suffix == ".cpp" else gcc, *common, *include, *lang, "-fstack-usage", "-c", f, "-o", out)
    return out


if __name__ == "__main__":
    run(sys.executable, "-I", root / "tools/signing.py", "--mode", "header", "--publickey", tmp / "no-key.pem",
        "--out", tmp / "Updater_Signing.h")
    for name in ["eagle.app.v6.common.ld.h", "eagle.flash.4m.ld"]:
        dest = "local.eagle.app.v6.common.ld" if name.endswith(".h") else "local.eagle.flash.ld"
        run(gcc, "-CC", "-E", "-P", "-x", "c", "-DVTABLES_IN_FLASH", *mmu, sdk / "ld" / name, "-o", dest)
    files = sorted(f for f in core.rglob("*") if f.suffix in (".cpp", ".S", ".c"))
    with ThreadPoolExecutor(5) as pool:
        objs = list(pool.map(build, files))
    archive = "core.a"
    (tmp / archive).unlink(missing_ok=True)
    run(bin_ / "xtensa-lx106-elf-ar", "rcs", archive, *objs)
    if library:                         # the PROGMEM module, replaced in a private copy of libc.a
        run(gcc, "-mlongcalls", "-g", "-Os", "-fno-builtin", "-free", "-fipa-pta", "-I" + str(library / "newlib"),
            "-c", library / "newlib/string_pgmspace.c", "-o", "string_pgmspace.o")
        shutil.copyfile(tool / "xtensa-lx106-elf/lib/libc.a", tmp / "libc.a")
        run(bin_ / "xtensa-lx106-elf-ar", "rcs", "libc.a", "string_pgmspace.o")
    print("core ready", flush=True)
    if "--core-only" in sys.argv:
        sys.exit(0)
    if objects:
        files = [objects / "main.cpp.o", objects / "kmini.c.o"]
    else:
        files = [build(here / "main.cpp"), build(runtime / "kmini.c")]
    run(gcc, "-fno-exceptions", "-Wl,-Map,kmini.map", "-Os", "-nostdlib", "-Wl,--no-check-sections", "-u", "app_entry",
        "-u", "_printf_float", "-Wl,-static",
        *["-L" + str(p) for p in (sdk / "lib", sdk / "lib/NONOSDK22x_190703", tmp, libc / "lib", sdk / "ld")],
        "-Tlocal.eagle.flash.ld", "-Wl,--gc-sections", "-Wl,-wrap,system_restart_local", "-Wl,-wrap,spi_flash_read",
        "-o", "kmini.elf", "-Wl,--start-group", *files, archive,
        *("-lhal -lphy -lpp -lnet80211 -llwip2-536-feat -lwpa -lcrypto -lmain -lwps -lbearssl -lespnow "
          "-lsmartconfig -lairkiss -lwpa2 -lstdc++ -lm -lc -lgcc").split(), "-Wl,--end-group")
    run(sys.executable, "-I", root / "tools/elf2bin.py", "--eboot", root / "bootloaders/eboot/eboot.elf",
        "--app", "kmini.elf", "--flash_mode", "dio", "--flash_freq", "40", "--flash_size", "4M", "--path", bin_,
        "--out", "kmini.bin")
    run(bin_ / "xtensa-lx106-elf-size", "-A", "kmini.elf")
    p = tmp / "kmini.bin"
    assert p.read_bytes()[:4] == bytes([0xE9, 2, 2, 0x40]) and p.stat().st_size < 0x100000
    print(p, p.stat().st_size, digest(p))
