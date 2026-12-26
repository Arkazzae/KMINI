<p align="center">
  <img src="docs/assets/banner.png" width="100%" alt="KMINI. A small radio module with the K mark engraved on its shield.">
</p>

# KMINI

[USB installer](https://arkazzae.github.io/KMINI/) · [Documentation](docs/) · [Preprint (PDF)](https://arkazzae.github.io/KMINI/KMINI.pdf) · [LaTeX (ZIP)](https://arkazzae.github.io/KMINI/KMINI-source.zip) · [Results](paper/)

KMINI is a family of small English models for choosing actions and extracting values from requests. Each model folder contains the training code and recipe. The sizes are parameter counts in millions.

| Model | Parameters | What it does | Status |
|---|---:|---|---|
| [KMINI 2.4M](models/kmini-2.4m/) | 2,399,011 | Picks a menu option or declines all of them | [Weights](https://huggingface.co/Arkazzae/KMINI-1) · [ESP8266 firmware](https://github.com/Arkazzae/KMINI/releases) |
| [KMINI 27.5M](models/kmini-27.5m/) | 27,534,720 | Encodes text for experiments in locating parameter values | Pretraining in progress · no released weights |

## Try a model

To run KMINI 2.4M on an ESP8266EX with 4 MiB of flash and a 26 MHz crystal, open the [USB installer](https://arkazzae.github.io/KMINI/#install) in desktop Chrome or Edge. Installing overwrites flash. [Save and check a backup](docs/README.md#install-and-test-over-usb) first. You can [try requests on the board](https://arkazzae.github.io/KMINI/#try) from the same page.

[KMINI 2.4M](models/kmini-2.4m/README.md#use) runs offline on a computer or an ESP8266. The published files retain the original KMINI-1 identifier. To build the command-line program from the repository root, put the downloaded `kmini1.bin` in the current directory and run

```sh
cc -O2 -o kmini models/kmini-2.4m/runtime/host.c models/kmini-2.4m/runtime/kmini.c -lm
echo 'turn the heating down a bit|Lower the temperature|Raise the temperature|Set a timer' | ./kmini kmini1.bin
```

## Train and evaluate

- [2.4M training recipe](models/kmini-2.4m/training/) covers English embedding distillation, task training, calibration and INT8 export. The small CPU example works without teachers.
- [27.5M training recipe](models/kmini-27.5m/training/) covers the tokenizer, data preparation, masked language modeling and checkpoint recovery. [Extraction experiments](models/kmini-27.5m/experiments/) compare supervision, learning rates and a frozen encoder.

The two evaluations measure different tasks. The menu selector chooses an action. The extraction test supplies the relevant fields and checks the exact words that belong to each field.

## Research preprint

[KMINI 2.4M: Selecting Actions and Abstaining on an ESP8266](paper/KMINI.pdf) describes the released selector, its training and quantization, and the trade-off between missed actions and false acceptance. The model scores 87.53% on 16,218 held-out menu presentations in desktop C. On an ESP8266EX it uses a 32,688-byte working buffer and averages 1.04 seconds per request for two to six labels. The [paper sources and counts](paper/) reproduce the sealed decision rates.

The [27.5M checkpoint results](models/kmini-27.5m/experiments/results/) are a separate preliminary analysis of the encoder.

## License

The code is available under the [MIT License](LICENSE). See the [ESP8266 notices](models/kmini-2.4m/firmware/esp8266/notices/) for the libraries linked into the firmware.
