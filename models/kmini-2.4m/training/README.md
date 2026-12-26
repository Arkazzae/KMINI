# Training KMINI 2.4M

These scripts train the 2,399,011-parameter PyTorch model and write `kmini1.bin` for the [C runtime](../runtime/kmini.h). Start with the small example below to check the whole path on a CPU. Use [the two-stage recipe](#two-stage-recipe) to train with both MiniLM teachers.

The code uses a simpler JSONL interface than the research scripts. The original task split, written labels, synthetic requests, validation menus and intermediate checkpoints are outside this repository. The public example uses a different split and will produce different weights and scores. The [released weights](https://huggingface.co/Arkazzae/KMINI-1) are ready to run.

## Small offline example

Run the commands below from `models/kmini-2.4m/`. Python 3.12 was used for testing. After installing NumPy and PyTorch, this example runs offline. It learns directly from 32 requests across eight intents and skips both teachers.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'numpy>=1.26,<3' 'torch>=2.6,<3'

python training/example.py
python training/student.py task --train build/example/train.jsonl \
    --val build/example/val.jsonl --batch 8 --epochs 16 --out build/example/student
python training/export_int8.py --model build/example/student/model.pt \
    --val build/example/val.jsonl --out build/example/export

cc -O2 -o build/kmini runtime/host.c runtime/kmini.c -lm
echo 'switch my light on|Turn off the lamp|Turn on the lamp|Cool down' | \
    build/kmini build/example/export/kmini1.bin
```

Run `python training/test_training.py` for the offline tests.

The host prints an option index, an act flag and probabilities. The example checks the file format and inference path. Its 16 validation menus are too small to estimate model quality.

## Training data

To use your own requests, write one JSON object per line in `train.jsonl`. Each intent needs a unique key, one or more labels a user might see, and requests that fit that intent. Provide at least three intents. A null key marks requests for which every option is wrong.

```jsonl
{"key":"lamp_on","labels":["Turn on the lamp","Lamp on"],"utterances":["more light please","light up the room"]}
{"key":"lamp_off","labels":["Lights off"],"utterances":["make it dark","turn off my light"]}
{"key":"door","labels":["Open the door"],"utterances":["let me in","open up"]}
{"key":null,"utterances":["how late is it"]}
```

Optional string fields group intents. A `pool` usually names a source, an `area` a product and a `unit` a group of related intents. The sampler draws menus of two to six labels, usually within a pool. For an in-scope request it includes the right intent half the time. For synthetic products, use `"pool":"written"` to mix in menus from the same area.

Use separate requests for `val.jsonl`. Each row has a fixed menu. The target is a zero-based index or null when nothing fits.

```jsonl
{"text":"switch the lamp on","options":["Open the door","Lamp on"],"target":1}
{"text":"switch the lamp on","options":["Open the door","Lights off"],"target":null}
```

Include both kinds of target. The trainer checks for normalized request overlap with validation. Keep test examples separate throughout training and calibration. The runtime reads up to 24 words per request and eight words per option.

### Public data example

The following commands fetch [CLINC150](https://github.com/clinc/oos-eval) (Larson et al., 2019) and [HWU64](https://github.com/xliuhw/NLU-Evaluation-Data) (Liu et al., 2019) at fixed revisions. Omit the second download and the `--hwu` argument to use CLINC150 alone.

```sh
mkdir -p build/public
curl -fL https://raw.githubusercontent.com/clinc/oos-eval/828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json -o build/public/clinc.json
curl -fL https://raw.githubusercontent.com/xliuhw/NLU-Evaluation-Data/f6071b496b17d71e6eb43f543af0707f4ff30557/AnnotatedData/NLU-Data-Home-Domain-Annotated-All.csv -o build/public/hwu.csv
python training/prepare.py --clinc build/public/clinc.json --hwu build/public/hwu.csv --out build/public
```

[prepare.py](prepare.py) uses the CLINC150 train and validation lists and holds out roughly 10% of HWU64 by normalized text. It removes training requests that overlap validation or the CLINC150 test set. It turns intent names into labels and makes matched menus with the right label present and absent. The file `exclude.jsonl` lists held-out texts for filtering the English corpus.

For a faster supervised run, pass these new train and validation paths to the small example and increase the batch size to 64. Use the same validation path at export.

## Two-stage recipe

Use the public data above or substitute your own paths. Install the extra packages once. The scripts use CUDA when available and otherwise run on CPU. The full recipe is intended for a GPU. Downloads and caches can take several GB. The 4.5M by 384 float16 embedding matrix alone takes 3.46 GB.

```sh
python -m pip install -r training/requirements.txt
```

### 1. Distil English embeddings

[corpus.py](corpus.py) samples up to 2M GooAQ questions, 1.5M English C4 sentences and 1M short spans. It removes normalized duplicates and held-out texts. Repeat `--exclude` for additional JSONL files with a `text` field. To use a smaller local corpus, put one filtered text per line in `build/corpus/corpus.txt` and skip the build command.

```sh
python training/corpus.py build --exclude build/public/exclude.jsonl --out build/corpus
python training/corpus.py embed --corpus build/corpus
python training/student.py pre --corpus build/corpus --out build/pre \
    --steps 20000 --batch 256 --lr 0.002 --seed 1
```

The student starts from random weights. It learns to match normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings by minimizing one minus cosine similarity. Keep `corpus.txt` and `vectors.npy` together in the same order.

### 2. Teach the menu decision

[teacher.py](teacher.py) fits a cross-encoder initialized from `sentence-transformers/all-MiniLM-L12-v2`. It reads each request and label together, with a maximum length of 64 tokens. Its new classification head outputs one logit. The score command selects candidate labels by similarity, sampled menus and random draws, then saves the teacher logits.

```sh
python training/teacher.py train --train build/public/train.jsonl --val build/public/val.jsonl \
    --epochs 4 --batch 32 --lr 0.00005 --seed 1 --out build/teacher
python training/teacher.py score --model build/teacher --train build/public/train.jsonl \
    --val build/public/val.jsonl --corpus build/corpus --general 200000 --out build/scored
python training/student.py task --init build/pre/model.pt --corpus build/corpus \
    --train build/public/train.jsonl --val build/public/val.jsonl --scored build/scored \
    --epochs 10 --batch 256 --lr 0.002 --enc-lr 0.3 --seed 3 --out build/student
```

[student.py](student.py) combines three losses with equal weights. The first trains the menu decision and individual option fits. The second matches MiniLM embeddings for requests, labels and general text. The third matches the cross-encoder on another 256 menus per step, half from general text when available. The score command filters general sentences using the held-out subject vocabulary in [teacher.py](teacher.py).

Both models use AdamW, weight decay 0.01 and gradient clipping at 1.0. The student uses a one-cycle schedule with peak rates 0.0006 for the encoder and 0.002 for the head during task training. Each run saves its arguments in `args.json`.

### Export and check

```sh
python training/export_int8.py --model build/student/model.pt --val build/public/val.jsonl --out build/export
cc -O2 -o build/kmini runtime/host.c runtime/kmini.c -lm
python -c 'import json, sys
for line in sys.stdin:
    print(json.loads(line)["line"])' < build/export/reference.jsonl | \
    build/kmini build/export/kmini1.bin > build/export/host.jsonl
python tools/compare.py build/export/reference.jsonl build/export/host.jsonl
```

[export_int8.py](export_int8.py) stores a scale per quantized matrix row and keeps biases, normalization parameters and small layers in float32. It reloads the quantized weights, chooses the threshold that maximizes validation decision accuracy and writes it into the file. The runtime acts when the highest option probability reaches that threshold. Use `--threshold` to supply a previously calibrated value. The export directory also contains `summary.json` and the Python predictions for menus that fit the host line format.

## What the release used

The original training pool listed 17,520 human requests. The training loader skipped 253 requests whose intent had no usable label after filtering. That leaves 17,267 human requests. The synthetic pool adds 54,487 requests across 158 products. The release held back entire subjects, including banking, and blocked validation and test label wordings. The public example above reuses intent names and does not implement that benchmark split.

The teacher and final student settings above follow the saved training configurations. The pretraining step count and number of general sentences to score are example settings from the research scripts. The exact upstream commands were not recorded with the final checkpoints.

All three task runs started from the same pretrained checkpoint, with seeds 1, 2 and 3. The released file uses seed 3 and the plain best-option probability. Re-exporting the original checkpoint with its recorded threshold `0.39377734065055847` reproduces the 2,547,200-byte file with SHA-256 `bfa6720c6f5c29d0b5eed6df822804adea481303a696822587ade4bbe53e4c1c`. Recalibration can change the last digits of the threshold. Calibrate each new model on its own validation set.
