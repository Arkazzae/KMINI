# KMINI comparisons

| Task | Public evaluation | Files |
|---|---|---|
| Propose a JSON call from the supplied functions | [BFCL v3 and Google Mobile Actions on CPU](tools/) | [Scores](tools/data/scores.csv) · [Paired counts](tools/data/paired.csv) · [Code](tools/report.py) |
| Compare KMINI 40M with larger models | [Nine-system comparison](../models/kmini-40m/benchmark/) | [Scores](../models/kmini-40m/benchmark/scores.csv) · [Paired counts](../models/kmini-40m/benchmark/paired.csv) |
| Pick one intent from a menu | [HINT3 v2 on desktop](intent/) | [Scores](intent/hint3.csv) · [Code](intent/hint3.py) |

The two function-calling comparisons share inputs, KMINI predictions and scoring rules. KMINI Project ran these evaluations locally. Each linked protocol gives the dataset revisions, denominators, model versions and limitations.

To try the same English request against two API definitions, run the [catalog example](tools/catalog_demo.py) with the [KMINI 40M CPU bundle](https://github.com/Arkazzae/KMINI/releases/tag/kmini-40m-v0.1.0).
