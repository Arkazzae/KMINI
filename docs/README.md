# KMINI documentation

KMINI works with short English requests. Choose a starting point by the output your application needs.

| Goal | Start here | Output |
|---|---|---|
| Run on an ESP8266EX | [Install over USB](https://arkazzae.github.io/KMINI/) · [Board instructions](#install-and-test-over-usb) | An index, a decision flag and scores |
| Use your own application | [C interface and serial protocol](runtime.md) | The same 2.4M decision on the desktop or a board |
| Train a menu selector | [2.4M recipe](../models/kmini-2.4m/training/) | A calibrated INT8 file for the C runtime |
| Pretrain an encoder | [27.5M recipe](../models/kmini-27.5m/training/) | Tokenizer, encoder checkpoints and recovery state |
| Locate values in a request | [Experiment guide](evaluation.md) · [Data formats and commands](../models/kmini-27.5m/experiments/) | Word spans for a supplied field |
| Inspect 2.4M measurements | [Paper (PDF)](https://arkazzae.github.io/KMINI/KMINI.pdf) · [Sources and counts](../paper/) | Menu decisions, calibration and ESP8266 measurements |
| Inspect 27.5M measurements | [Checkpoint results](../models/kmini-27.5m/experiments/results/) | Preliminary extraction scores |

For “book a table for six”, the 2.4M model can choose “Book a restaurant” from a menu. The 27.5M experiment supplies the field “number of people” and looks for “six”. The two systems are evaluated separately. Only the selector has downloadable weights and firmware. Existing filenames and the Hugging Face repository retain the identifier `KMINI-1`.

## Install and test over USB

Use an **ESP8266EX with 4 MiB of flash and a 26 MHz crystal**, a USB data cable and desktop Chrome or Edge. Installing overwrites flash sectors and can remove the existing program and its data. Disconnect any equipment that should stay inactive when the board resets.

1. Open the [installer](https://arkazzae.github.io/KMINI/#install) over HTTPS. Close any serial monitor. Choose **Select USB port** and select the board. The check restarts it. The installer verifies the release files, chip, flash size and crystal.
2. If the images differ, choose **Read 4 MiB**. The browser compares two complete reads. Save the backup privately. It can contain credentials. If prompted, select the saved file so the browser can compare it locally.
3. Review the files to replace, confirm that you have the checked backup, and choose **Install on the ESP8266**. Keep the cable connected and the tab open. The installer writes changed images and verifies both by reading them back. A board that already matches the release skips the write.
4. Go to [Try it](https://arkazzae.github.io/KMINI/#try), choose **Connect**, select the port again and send the example. With the released model, “turn the heating down a bit” should select “Lower the temperature”. Change the request to “what is the weather like tomorrow” while keeping the four options. Expect a decline.

| File | Start address | Bytes | Source |
|---|---|---:|---|
| `kmini-1-esp8266.bin` | `0x000000` | 280,960 | [Firmware v0.1.0](https://github.com/Arkazzae/KMINI/releases/tag/kmini-1-v0.1.0) |
| `kmini1.bin` | `0x100000` | 2,547,200 | [Pinned weight revision](https://huggingface.co/Arkazzae/KMINI-1/tree/a2759a072c22fec7d1f18753091b19ad525b44cb) |

The page checks each download against the size and SHA-256 in [flash.js](../web/flash.js). The model runs offline once installed. The page needs a network connection to fetch the installer and files. Backups and serial requests stay in the browser and on the device.

## Troubleshooting

| Symptom | Next check |
|---|---|
| No port picker | Open the HTTPS site directly in desktop Chrome or Edge. Check browser permissions and the USB cable. |
| Port busy or board silent | Close the monitor and other installer tabs. Disconnect the test panel before starting another installation. Select the board again. |
| Chip, size or crystal rejected | Check the module markings. ESP32, ESP8285 and other flash layouts are outside this release. |
| Two reads differ or a saved backup fails | Keep the prior backup. Check cable and power, then start with a new board check. |
| Write interrupted or verification failed | Treat the contents as incomplete. Preserve the original backup separately from any new reads. Check power and cable before retrying. |
| No board available | Run the [desktop example](../models/kmini-2.4m/README.md#use) with the same weights. |

See the [manual installation commands](../models/kmini-2.4m/README.md#use), [installer build and tests](../web/) and [firmware notices](../models/kmini-2.4m/firmware/esp8266/notices/).
