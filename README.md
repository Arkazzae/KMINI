<p align="center">
  <img src="docs/assets/banner.png" width="100%" alt="KMINI. A render of a small radio module with the K mark engraved on its shield.">
</p>

# KMINI

KMINI is a family of very small action selection models that run offline on microcontrollers.

Give the model a short request and a few options as plain text, and it returns a probability for each option and for "none of these". The options can change on every call without retraining. The model selects text. It does not generate text and does not operate hardware.

## KMINI-1

KMINI-1 is the first English model. It has 2.4M parameters in a 2.5 MB file at 8 bits per weight, and answers in about a second on an ESP8266 with 4 MB of flash.

> **Preview.** The firmware for the ESP8266 is in [Releases](https://github.com/Arkazzae/KMINI/releases). The weights go to [Arkazzae/KMINI-1](https://huggingface.co/Arkazzae/KMINI-1) on Hugging Face; that repository is not public yet.

<p align="center">
  <img src="docs/assets/benchmarks.png" width="100%" alt="KMINI-1 benchmarks. Decision accuracy: the 33M teacher cross-encoder 90.7%, KMINI-1 (2.4M) 87.4%, all-MiniLM-L6-v2 (22.7M) 85.6%, potion-base-8M (7.6M) 82.8%, potion-base-2M (1.9M) 78.9%. Top-1 accuracy on three HINT3 chatbots, for KMINI-1, MiniLM-L6 and potion-2M: curekart 53.8%, 54.9%, 43.4%; powerplay11 47.5%, 49.2%, 41.4%; sofmattress 48.9%, 43.5%, 35.6%.">
</p>

### Example

The caller acts on the best option when its probability reaches the threshold stored in the model file, 0.39.

| Request | Lower the temperature | Raise the temperature | Turn on the lights | Set a timer | None of these | Decision |
|---|---|---|---|---|---|---|
| turn the heating down a bit | 0.84 | 0.13 | 0.00 | 0.00 | 0.03 | Lower the temperature |
| wake me up in twenty minutes | 0.00 | 0.07 | 0.00 | 0.75 | 0.18 | Set a timer |
| what is the weather like tomorrow | 0.04 | 0.03 | 0.00 | 0.00 | 0.93 | nothing |
| my room feels like a sauna | 0.36 | 0.19 | 0.00 | 0.00 | 0.45 | nothing (a miss) |

### Results

The test has 16,114 menus of 2 to 6 options over requests written by people. Half of them hold no right option, so always acting, or never acting, scores 50%. The table gives the mean of three training runs before the 8-bit export.

| Menus | Decisions correct | Acts when nothing fits |
|---|---|---|
| All | 87.4% | 16.9% |
| Known intents, new wording | 95.0% | 5.1% |
| Subjects not seen in training | 89.7% | 11.1% |
| A domain not seen in training (banking) | 77.3% | 34.9% |

A second half of the test, 16,218 menus, was kept unread until this release. On it the three runs in 8 bits decide 87.7% correctly on average, and the released file 87.5%.

With a threshold of 0.78 the model acts on 3% of the menus where nothing fits, and still answers 76% of the requests that have a right option.

On HINT3, real chatbot queries with 20 to 55 options per menu and no part in training, it picks the right option 48% to 54% of the time, measured in Python because the C runtime takes at most 32 options. That is level with `all-MiniLM-L6-v2`, a sentence embedder ten times its size.

### On an ESP8266

Measured on an ESP8266EX at 160 MHz. The model file stays in flash and is read in small pieces.

| | |
|---|---|
| Time per request, menus of 2 to 6 options | 1.0 s on average, 1.5 s for the slowest 5% |
| Time per request, 20 options | 3.1 s |
| Working memory | 32.7 KB |
| Check of the model file at start | 0.7 s |
| Same choice and decision as on a computer | 300 of 300 requests |

### Use

On a computer, with `kmini1.bin` from Hugging Face:

```sh
cc -O2 -o kmini runtime/host.c runtime/kmini.c -lm
echo "turn the heating down a bit|Lower the temperature|Raise the temperature|Turn on the lights|Set a timer" | ./kmini kmini1.bin
```

```json
{"best":0,"act":1,"none":0.029336,"probs":[0.835922,0.131106,0.001346,0.002290],"reads":2244,"bytes":1951260}
```

`best` is the option with the highest probability and `act` tells whether it reached the threshold.

On an ESP8266 with 4 MB of flash, write the firmware from Releases and the weights. This replaces the program on the board, so read a backup first.

```sh
esptool.py --port PORT read_flash 0 0x400000 backup.bin
esptool.py --port PORT write_flash 0x0 kmini-1-esp8266.bin 0x100000 kmini1.bin
```

The board listens on its serial port at 115200 baud. Send one line in the same `request|option|option` form and it answers with one line of JSON.

To build the firmware yourself, run `python3 firmware/esp8266/build.py WORKDIR --cpu 160`. In your own program, call `km_open` and `km_choose` from [runtime/kmini.h](runtime/kmini.h).

One call takes up to 32 options, 24 words of request and 8 words per option. Further words are dropped.

### Limitations

- English only, one request at a time. Only the letters a to z and digits are read.
- It picks from the menu. It does not generate text, extract values such as "twenty minutes", or reason over rules or JSON.
- It is weakest far from its training data: on banking it acts on 35% of the menus where nothing fits. Use a stricter threshold, or a confirmation, where a wrong action has a cost.
- Indirect requests such as "my room feels like a sauna" often go unanswered.
- Menus with a single option were not tested.

### Training

Hashed word and character n-gram vectors, one convolution and one self-attention layer, trained from random weights in two stages:

1. General English: 4.5M short texts from [GooAQ](https://github.com/allenai/gooaq) (Apache-2.0) and [C4](https://huggingface.co/datasets/allenai/c4) (ODC-BY), matching the embeddings of `sentence-transformers/all-MiniLM-L6-v2`.
2. The task: 17,520 requests written by people from [CLINC150](https://github.com/clinc/oos-eval) (CC BY 3.0) and [HWU64](https://github.com/xliuhw/NLU-Evaluation-Data) (CC BY 4.0), and about 54,000 synthetic requests, with a 33M cross-encoder as the teacher.

## License

The code in this repository and the KMINI-1 weights are released under the [MIT License](LICENSE). The firmware image also contains third-party libraries; their terms are in [firmware/esp8266/notices](firmware/esp8266/notices/README.md).
