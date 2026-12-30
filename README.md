<p align="center">
  <a href="models/kmini-2.4m/"><img src="docs/assets/banner.png" width="49%" alt="KMINI 2.4M for ESP8266"></a>
  <a href="models/kmini-40m/"><img src="models/kmini-40m/banner.png" width="49%" alt="KMINI 40M for offline function calling"></a>
</p>

# KMINI

[2.4M USB installer](https://arkazzae.github.io/KMINI/) · [Both models on Hugging Face](https://huggingface.co/collections/Arkazzae/kmini-6b353faa421cdd0b89d0387b) · [40M ZIP](https://github.com/Arkazzae/KMINI/releases/tag/kmini-40m-v0.1.0) · [Benchmarks](comparisons/) · [Papers](#papers)

KMINI is a family of small English models for choosing actions and extracting values from requests. The ESP8266 model selects a label. The 40M model runs on a CPU and writes the arguments for one function.

| Model | Parameters | What it does | Status |
|---|---:|---|---|
| [KMINI 2.4M](models/kmini-2.4m/) | 2,399,011 | Picks a menu option or declines all of them | [Weights](https://huggingface.co/Arkazzae/KMINI-2.4M) · [ESP8266 firmware](https://github.com/Arkazzae/KMINI/releases) |
| [KMINI 27.5M](models/kmini-27.5m/) | 27,534,720 | Encodes text for experiments in locating parameter values | Encoder used in KMINI 40M |
| [KMINI 40M](models/kmini-40m/) | 39,996,339 | Proposes one JSON call with arguments or abstains | [Research preview](https://huggingface.co/Arkazzae/KMINI-40M) · [CPU bundle](https://github.com/Arkazzae/KMINI/releases/download/kmini-40m-v0.1.0/KMINI-40M-v0.1.0.zip) |

## Try a model

### KMINI 40M on CPU

Turn an English request into a proposed JSON call using your app’s current function definitions. KMINI runs offline after installation.

Download and extract the [complete ZIP](https://github.com/Arkazzae/KMINI/releases/download/kmini-40m-v0.1.0/KMINI-40M-v0.1.0.zip). In the extracted directory, run the commands below. The console only displays a proposed call.

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -I -B console.py --raw --text "How much would a van from Paddington to Heathrow cost?"
~~~

~~~json
{
  "name": "estimate_fare",
  "arguments": {
    "trip": {"origin": "Paddington", "destination": "Heathrow"},
    "vehicle": "van"
  }
}
~~~

**Change the API, keep the same weights.** KMINI uses 160 MB of FP32 weights on disk. It can fill a nested `trip` object for one catalog and separate `pickup` and `destination` fields for another. [Try both schemas](comparisons/tools/#what-changes-with-the-api).

On our selected BFCL Live requests, KMINI completed 494 of 1,311 calls and correctly abstained on 655 of 882 no-call requests. Together that is **1,149 correct decisions out of 2,193**. Errors count as misses.

[![BFCL Live on CPU. KMINI 40M, Needle 2 and the full Needle 3. Complete calls, correct abstentions and totals.](models/kmini-40m/live-balance.png)](comparisons/tools/#bfcl-v3)

**One action at a time.** On Google Mobile Actions, KMINI matched 361 of 640 single calls without the supplied clock and 314 with it. All 321 multi-call requests count as misses for KMINI. The full scores are 37.57% and 32.67%. We ran these local comparisons on public datasets used during development.

[Compare ten systems](comparisons/tools/) · [All 961 Mobile Actions requests](comparisons/tools/#google-mobile-actions) · [Model card](models/kmini-40m/) · [Use your own tools](models/kmini-40m/USAGE.md)

### KMINI 2.4M on ESP8266 or CPU

To run KMINI 2.4M on an ESP8266EX with 4 MiB of flash and a 26 MHz crystal, open the [USB installer](https://arkazzae.github.io/KMINI/#install) in desktop Chrome or Edge. Installing overwrites flash. [Save and check a backup](docs/README.md#install-and-test-over-usb) first. You can [try requests on the board](https://arkazzae.github.io/KMINI/#try) from the same page.

[KMINI 2.4M](models/kmini-2.4m/README.md#use) runs offline on a computer or an ESP8266. The published files retain the original KMINI-1 identifier. To build the command-line program from the repository root, put the downloaded `kmini1.bin` in the current directory and run

```sh
cc -O2 -o kmini models/kmini-2.4m/runtime/host.c models/kmini-2.4m/runtime/kmini.c -lm
echo 'turn the heating down a bit|Lower the temperature|Raise the temperature|Set a timer' | ./kmini kmini1.bin
```

On [1,021 customer requests from HINT3](comparisons/intent/), the released INT8 file picked the right label 516 times. MiniLM-L6 picked it 514 times and Potion Base 2M picked it 417 times. This desktop comparison measures the first choice on menus of 20 to 55 labels. The firmware accepts up to 32.

## Train and evaluate

- [2.4M training recipe](models/kmini-2.4m/training/) covers English embedding distillation, task training, calibration and INT8 export. The small CPU example works without teachers.
- [27.5M training recipe](models/kmini-27.5m/training/) covers the tokenizer, data preparation, masked language modeling and checkpoint recovery. [Extraction experiments](models/kmini-27.5m/experiments/) compare supervision, learning rates and a frozen encoder.
- [40M recipe and data sources](models/kmini-40m/DATA.md) describe the shared encoder, catalog selection, argument generation and the final two classifiers.

Each evaluation measures a different task. The menu selector chooses an action. The extraction test supplies the relevant fields and checks the exact words that belong to each field. The 40M test requires the function and all of its arguments to agree with the reference.

## Papers

[KMINI 40M. When Does Revising a Function Call Help?](models/kmini-40m/paper/KMINI-40M.pdf) studies when a learned filter or a second reading fixes a call and when it breaks one. The [LaTeX source and supporting counts](models/kmini-40m/paper/) cover the research experiments. The [release evaluation](comparisons/tools/) separately measures the public CPU package.

[KMINI 2.4M: Selecting Actions and Abstaining on an ESP8266](paper/KMINI.pdf) describes the released selector, its training and quantization, and the trade-off between missed actions and false acceptance. The model scores 87.53% on 16,218 held-out menu presentations in desktop C. On an ESP8266EX it uses a 32,688-byte working buffer and averages 1.04 seconds per request for two to six labels. The [paper sources and counts](paper/) reproduce the sealed decision rates.

The [27.5M checkpoint results](models/kmini-27.5m/experiments/results/) are a separate preliminary analysis of the encoder.

## License

The project code and released KMINI 40M weights are available under the [MIT License](LICENSE). [Data credits and third-party terms](models/kmini-40m/DATA.md) apply separately. See the [ESP8266 notices](models/kmini-2.4m/firmware/esp8266/notices/) for the libraries linked into the firmware.
