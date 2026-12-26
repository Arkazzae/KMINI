# KMINI 2.4M on the ESP8266: third-party libraries and their terms

The firmware image `kmini-1-esp8266.bin` contains statically linked libraries. Its SHA-256 is the first line of [linked.txt](linked.txt). **The Espressif SDK may be used only on ESPRESSIF SYSTEMS ESP8266 hardware.** Keep these notices with the image.

This list covers the third-party parts. The KMINI application code is under the MIT License of this repository. The model weights are a separate file with their own terms.

## Replacing the LGPL libraries

The image uses the Arduino Core for ESP8266 and the PROGMEM string functions of newlib (`string_pgmspace.c`) under the [GNU LGPL 2.1](arduino-lgpl-2.1.txt). Files marked "or later" may be used under a later version. Section 6 of the LGPL 2.1 lets you modify the linked program for your own use and reverse engineer it to debug such modifications. The authors of the libraries provide them without warranty, as the licence texts say.

Every release with a firmware image also carries `kmini-1-esp8266-relink.zip`. It holds the sources of the core and of the PROGMEM module, the application objects `main.cpp.o` and `kmini.c.o`, and the build script, so that both libraries can be changed and the image linked again. The sources keep their own notices. The full application source is in `firmware/` and `runtime/` under `models/kmini-2.4m/`.

## Parts

The [list of objects](linked.txt) names the archive members that have non-empty application sections in RAM or flash, taken from the linker map. It leaves out archives that were only offered to the linker, and the separate boot program eboot that `elf2bin.py` adds. The network stack of the SDK is linked in, but the firmware never turns Wi-Fi on.

| Part | Source and notices |
| --- | --- |
| [Arduino Core for ESP8266 3.1.2](https://github.com/esp8266/Arduino/releases/tag/3.1.2) | [LGPL](arduino-lgpl-2.1.txt), [heap](heap.txt), [umm_malloc](umm_malloc.txt), [dbglog](dbglog.txt). Other core sources in the relink package include files under [Apache 2.0](apache-2.0.txt). |
| eboot and its decompressor | Ivan Grokhotkov, 2015–2016, [BSD](eboot.txt); [uzlib and the notices of its authors](uzlib.txt). |
| NONOSDK22x_190703 | [ESPRESSIF MIT License](espressif-sdk.txt), [Xtensa LX106 HAL](hal.txt), [WPA, with the BSD option for aes_unwrap](wpa.txt). |
| [lwIP 2.1.3](https://github.com/lwip-tcpip/lwip/tree/STABLE-2_1_3_RELEASE) | [Licence](lwip.txt), [notices of the lwIP, PPP and ESP8266 glue modules](lwip-modules.txt). |
| [newlib 4.0.0 for Xtensa](https://github.com/earlephilhower/newlib-xtensa/tree/xtensa-4_0_0-lock-arduino) | [Terms of libc and libm](newlib.txt), [notices for Xtensa](newlib-xtensa.txt), [source of string_pgmspace.c](https://github.com/earlephilhower/newlib-xtensa/blob/96d752aed1b0586713d8c14f05853f89067111b2/newlib/libc/sys/xtensa/string_pgmspace.c). |
| [Xtensa GCC 10.3.0](https://github.com/earlephilhower/esp-quick-toolchain/releases/tag/3.1.0-gcc10.3) | libgcc and libstdc++ come under the [GPL 3](gcc-gpl3.txt) with the [GCC Runtime Library Exception 3.1](gcc-runtime.txt). |

This product includes software developed by Computing Services at Carnegie Mellon University (http://www.cmu.edu/computing/).
