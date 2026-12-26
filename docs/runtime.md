# KMINI 2.4M runtime

The [C API](../models/kmini-2.4m/runtime/kmini.h) scores one menu at a time. The caller supplies the weights through a read callback and owns the working memory. The [desktop example](../models/kmini-2.4m/runtime/host.c) keeps the file in memory. The [firmware](../models/kmini-2.4m/firmware/esp8266/main.cpp) reads from flash.

## Embed the selector

Save this example as `choose.c` at the repository root. Download [kmini1.bin](https://huggingface.co/Arkazzae/KMINI-1/tree/a2759a072c22fec7d1f18753091b19ad525b44cb) into the same directory.

```c
#include <stdio.h>
#include "kmini.h"

static km_model model;

static int read_at(void *ctx, uint32_t offset, void *dst, uint32_t len) {
    FILE *f = ctx;
    return fseek(f, (long)offset, SEEK_SET) != 0 || fread(dst, 1, len, f) != len;
}

int main(void) {
    FILE *file = fopen("kmini1.bin", "rb");
    if (!file) { perror("kmini1.bin"); return 1; }
    int err = km_open(&model, read_at, file);
    if (!err) err = km_verify(&model);

    const char *options[] = {"Lower the temperature", "Raise the temperature",
                             "Turn on the lights", "Set a timer"};
    km_result result;
    if (!err) err = km_choose(&model, "turn the heating down a bit",
                              options, 4, &result);
    fclose(file);
    if (err) { fprintf(stderr, "KMINI error %d\n", err); return 1; }
    puts(result.act ? options[result.best] : "No match");
    return 0;
}
```

```sh
cc -std=c99 -O2 -Imodels/kmini-2.4m/runtime choose.c models/kmini-2.4m/runtime/kmini.c -lm -o choose
./choose
```

The released file prints `Lower the temperature`. For more requests, keep the file and context alive, reuse the open model and call `km_choose` again before closing the file. Serialize access to each instance. The runtime changes its working buffers during a call.

- `km_open` checks the header and section layout. Offsets and lengths passed to the reader are multiples of four, relative to the beginning of the file. Return zero only after copying the entire range.
- `km_verify` reads the body once to check its CRC-32. Verify the SHA-256 of downloaded files separately. The optional `model.tick` callback can be set after opening for platforms that must yield during long operations.
- `km_choose` fills `km_result` on success. Use `result.prob[0]` through `result.prob[result.n - 1]`. Read and byte counters live on `model` and reset for each request.

| Return | Meaning | Caller response |
|---|---|---|
| `KM_OK` (0) | Operation succeeded | Read the result after a successful choice |
| `KM_ERR_READ` (−1) | Storage callback failed | Check offset mapping, file and I/O |
| `KM_ERR_FILE` (−2) | Unsupported layout, bounds or failed CRC | Verify the model file and runtime version |
| `KM_ERR_INPUT` (−3) | Bad menu size, empty text or normalized length violation | Correct the input before retrying |

## Interpret a decision

`best` is the zero-based index of the highest scoring option. It remains populated on a decline. The runtime sets `act` when `prob[best] >= model.threshold`. The released threshold is about 0.39378. The `none` probability and all option scores sum to one up to rounding.

For example, scores of 0.40 and 0.15 with `none = 0.45` would still yield `best = 0` and `act = 1`. The threshold is applied to the best menu option. Do not recalculate `act` from rounded output. If a stricter policy is needed, measure false accepts and missed requests on representative menus when selecting the threshold. Changing the options can change all scores.

## Line protocol

Use UTF-8. Send one line of `request|option|option` followed by a newline. A pipe, newline or NUL inside a field cannot be escaped. On the board, open the serial port at 115200 baud and wait for `KMINI READY`. Sending `!INFO` repeats the status. Keep one request in flight. Startup messages precede the JSON replies.

```text
turn the heating down a bit|Lower the temperature|Raise the temperature|Turn on the lights|Set a timer
```

One desktop build returned these scores with the release file. Floating-point results can differ slightly across builds. The firmware adds elapsed microseconds (`us`) and memory counters. `prob` in C becomes `probs` in JSON. A failed request returns an object such as `{"error":-3}`.

```json
{"best":0,"act":1,"none":0.029337,"probs":[0.835897,0.131130,0.001346,0.002290],"reads":2244,"bytes":1951260}
```

The board accepts up to 1,023 bytes before the newline. The model accepts 1–32 options. Each field needs at least one usable word. The tokenizer lowercases ASCII letters, keeps digits and recognizes an apostrophe followed by a letter suffix. It drops words beyond 24 for the request or eight per option. The retained words must fit 256 normalized bytes for a request or 128 per option, excluding separators. A single word can occupy at most 255 bytes.
