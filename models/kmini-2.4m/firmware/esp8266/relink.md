# KMINI 2.4M on the ESP8266: linking the firmware again

This package lets you change the Arduino core or the PROGMEM string functions of newlib and build the firmware image with the original application objects. The terms of every library are in [notices/README.md](notices/README.md). The Espressif SDK may be used only on ESP8266 hardware. The model weights are a separate file and are not part of the image. The script does not open a serial port and does not write to a board.

## Rebuild

You need Python 3.9 or newer, `tar`, `unzip` and `curl`, on Linux x86_64 or on macOS that can run x86_64 programs. Run the commands in the folder that holds `build.py`, and use a new work folder for every attempt.

```sh
shasum -a 256 -c SHA256SUMS
python3 -B build.py ../work --cpu 160 --library library --objects objects
shasum -a 256 ../work/build-160/kmini.bin
```

The script downloads two archives into the work folder and checks their SHA-256. To work offline, put them there first under these names.

| Name | Archive | SHA-256 |
| --- | --- | --- |
| `core.zip` | [ESP8266 Arduino 3.1.2 with the SDK, scripts and eboot](https://github.com/esp8266/Arduino/releases/download/3.1.2/esp8266-3.1.2.zip) | `b3f47686d7783c120c2f10bf82788f921c53db8642cc87012599abb6e335b182` |
| `lx106.tgz` | [GCC 10.3.0 for macOS](https://github.com/earlephilhower/esp-quick-toolchain/releases/download/3.1.0-gcc10.3/x86_64-apple-darwin14.xtensa-lx106-elf-e5f9fec.220621.tar.gz) | `e58d166d4c9925585bea67b69dd82b295d86faaac2fe7c74b26ca61e87249e1d` |
| `lx106.tgz` | [GCC 10.3.0 for Linux](https://github.com/earlephilhower/esp-quick-toolchain/releases/download/3.1.0-gcc10.3/x86_64-linux-gnu.xtensa-lx106-elf-e5f9fec.220621.tar.gz) | `89d21f38a516e34e0bb44df7e30ef6b1bc2f7f125aae3b7986e5cae545a3ed83` |

The unchanged package gives the released image on macOS; its SHA-256 is the first line of `notices/linked.txt`. The Linux compiler was not tried.

## Change a library

1. Edit the files in `library/cores/esp8266`, `library/variants/generic` or `library/newlib`. Keep the Xtensa LX106 calling convention and the function signatures. If you change an interface the application uses, build the application from its source instead.
2. Run the build command above with a new work folder. The script builds `core.a` from `library/`, replaces `string_pgmspace.o` in a private copy of `libc.a`, and links both with `objects/main.cpp.o` and `objects/kmini.c.o`. The rest of the SDK and eboot come from the downloaded archive. The eboot and uzlib sources in `library/` are for reference.
3. The image is `build-160/kmini.bin` in the work folder, and `kmini.map` beside it shows what was linked. The model starts at flash offset `0x100000`, so the image must stay below that size.

This product includes software developed by Computing Services at Carnegie Mellon University (http://www.cmu.edu/computing/).
