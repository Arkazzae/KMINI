# Extracting a value from a request

Given a request and one field description, the model marks the beginning, inside or outside of the value at each word. It can return an empty set. The test supplies the correct intent and asks separately about each selected field, including ones absent from the request.

**Exact match** counts a sentence only when every selected field has the correct set of word spans. This is the historical `whole_json` metric. It does not test tool selection, JSON syntax or execution. **F1** scores individual spans with both boundaries correct. A missing field can lower sentence accuracy while leaving most spans correct.

## Inputs

Use the environment in the [training recipe](../training/). Run from `models/kmini-27.5m/`. Supply your own local normalized copies of MASSIVE, PRESTO and SNIPS. Preserve the source splits and row order when comparing results. The reader in [reference.py](reference.py) takes one UTF-8 JSON object per line. These examples illustrate the schema.

`sources/massive_en/data.jsonl` uses `train` and `test`.

```json
{"split":"train","intent":"travel","meta":{"annot_utt":"travel to [place_name : Brighton] on [date : Sunday]"}}
```

`sources/presto_en/data.jsonl` uses `train`. Slot values need a unique match in the normalized request.

```json
{"split":"train","text":"book a ferry tomorrow","meta":{"top_level":"book","parse":"book ( date « tomorrow » )"}}
```

`sources/snips/data.jsonl` uses `train_full` and `validate`. The seven intent names and selected slot descriptions are defined in `SNIPS` in the reader.

```json
{"split":"train_full","intent":"GetWeather","meta":{"annotated":"Will it rain in [city : Brighton] [timeRange : tomorrow]?"}}
```

Requests are normalized and limited to 24 words. Each of the first two training sources needs multiple slot types with at least three examples per type. See [test_probe.py](test_probe.py) for a generated fixture that exercises the comparison with a small encoder on CPU.

## Reference measurement

See the [preliminary results](results/) for the saved two-seed measurements and the script that summarizes them.

```sh
python experiments/benchmark.py --sources sources --checkpoint build/run/final --out build/reference-final
```

This procedure follows the original two-seed evaluation. For each seed, load a fresh copy of the encoder and attach a three-class linear head. Train on equal shares of MASSIVE and PRESTO for 1,500 steps. Read known fields on MASSIVE test and transfer to the 700 SNIPS validation requests before adaptation. Next, sample 50 training requests per SNIPS intent and adapt for 375 steps, retaining examples from the first two sources. Score the same SNIPS validation set again. The command writes both seed results into a new directory. Pass a different checkpoint and output directory to measure an earlier encoder.

## Controlled comparison

```sh
python experiments/run.py check --sources sources --run build/run
python experiments/run.py run --sources sources --run build/run --out build/comparison
```

Use a completed run with its original `DONE` marker. The comparison reserves 100 distinct requests per intent from `train_full` for development. It removes normalized overlaps with held-out sentences and requires another 200 distinct examples per intent. The 350-example draw is a subset of the 1,400-example draw. Report these scores separately from the reference measurement.

| Arm | SNIPS examples | Peak encoder LR, first phase | What changes |
|---|---:|---:|---|
| base | 350 | 0.0002 | Reference for this development split |
| more | 1,400 | 0.0002 | Four times as many distinct training sentences at the same step count |
| slow | 350 | 0.00005 | Lower encoder learning rate in both phases |
| frozen | 350 | 0 | Train the linear head alone throughout |

Each arm uses 1,500 steps then 375 adaptation steps, AdamW and a one-cycle learning rate. The head peaks at 0.001. Both peak rates halve during adaptation. Initialization, subset selection and sampling order have separate random streams paired across arms.

The default evaluates the final encoder with three seeds per arm, for 12 trials. Add `--full` to include steps 20,000 and 240,000, for 36 trials total. Add `--device cpu` to use the CPU. Rerunning the same command skips completed trials after checking input and prediction digests. Use a fresh output directory for changed inputs. Run only one writer per directory.

An optional fifth arm accepts `--marks reviewed.jsonl` with reviewed training pairs. It replaces half the initial training pairs with labeled text at the same step count. Include both present and absent values. The reader removes texts in the three evaluation sources and skips spans that cut through normalized words. Positions in this input file are zero-based character offsets with an exclusive end.

```jsonl
{"text":"Visit Lisbon tomorrow","label":"city","spans":[[6,12]]}
{"text":"Visit Lisbon tomorrow","label":"country","spans":[]}
```

## Results

- `report.md` lists the mean score and changes relative to the same seed of base. Incomplete groups remain unscored.
- `paired.csv` counts newly correct and newly incorrect sentences. `fields.csv` separates missing, spurious and boundary errors for each field.
- `score.json` and `predictions.jsonl` retain the metrics and predicted spans per trial. Spans here index normalized **words**, with an exclusive end. The row index refers to `Dataset(sources).dev` in [data.py](data.py).

Use the development results to choose settings. Keep the validation protocol fixed when reporting changes to the encoder.
