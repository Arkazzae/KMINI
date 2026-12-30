# KMINI comparisons

| Task | Evaluation | Reproduce it |
|---|---|---|
| Propose a function call or abstain | [BFCL v3, including Live](tools/#bfcl-v3) | [Exact counts](tools/data/bfcl.csv) · [Paired decisions](tools/data/live_proposals.csv) |
| Supply a date and time with a request | [Google Mobile Actions, 640 single calls](tools/#google-mobile-actions) · [All 961 requests](tools/APPENDIX.md#google-mobile-actions) | [With and without the clock](tools/data/clock/mobile.csv) · [Flags](tools/data/clock/) |
| Choose an intent from a menu | [HINT3 v2 on desktop](intent/) | [Counts](intent/hint3.csv) · [Code](intent/hint3.py) |

KMINI Project ran these local comparisons on public datasets used during development. The function-calling results include both CPU and GPU systems. Their runtimes, precision and input formats differ. Each protocol specifies its scoring rules.

[One request with two APIs](tools/#what-changes-with-the-api) · [Run the comparisons](tools/REPRODUCE.md) · [Technical appendix](tools/APPENDIX.md)
