/* Runs the runtime on a computer: one request per line, the same format as the board's UART.
 *
 *   cc -O2 -o kmini runtime/host.c runtime/kmini.c -lm
 *   echo "turn on the lights|Turn on the lights|Set a timer" | ./kmini kmini1.bin
 *
 * Input:  request|option|option...
 * Output: {"best":0,"act":1,"none":0.03,"probs":[0.96,0.01],"reads":123,"bytes":45678}
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kmini.h"

typedef struct { unsigned char *data; size_t size; } blob;

static int read_blob(void *ctx, uint32_t offset, void *dst, uint32_t len) {
    blob *b = ctx;
    if ((offset | len) & 3u) return 1;
    if (offset > b->size || len > b->size - offset) return 1;
    memcpy(dst, b->data + offset, len);
    return 0;
}

#ifdef KM_TRACE
void km_trace(const char *name, const float *v, int n) {
    printf("{\"trace\":\"%s\",\"v\":[", name);
    for (int i = 0; i < n; i++) printf(i ? ",%.6g" : "%.6g", (double)v[i]);
    printf("]}\n");
}
#endif

static km_model model;

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL.bin < lines\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 2;
    }
    blob b;
    fseek(f, 0, SEEK_END);
    b.size = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    b.data = malloc(b.size);
    if (!b.data || fread(b.data, 1, b.size, f) != b.size) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 2;
    }
    fclose(f);
    int e = km_open(&model, read_blob, &b);
    if (!e) e = km_verify(&model);
    if (e) {
        fprintf(stderr, "model file rejected (%d)\n", e);
        return 2;
    }
    fprintf(stderr, "model ok: %u bytes, threshold %.4f, working memory %zu bytes\n",
            model.size, (double)model.threshold, sizeof model);

    static char line[8192];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        const char *opts[KM_MAX_OPTIONS + 1];
        int n = 0, over = 0;
        char *p = strchr(line, '|');
        while (p) {
            *p++ = 0;
            if (n < KM_MAX_OPTIONS) opts[n++] = p;
            else over = 1;
            p = strchr(p, '|');
        }
        km_result r;
        e = over ? KM_ERR_INPUT : km_choose(&model, line, opts, n, &r);
        if (e) {
            printf("{\"error\":%d}\n", e);
            continue;
        }
        printf("{\"best\":%d,\"act\":%d,\"none\":%.6f,\"probs\":[", r.best, r.act, (double)r.none);
        for (int k = 0; k < r.n; k++) printf(k ? ",%.6f" : "%.6f", (double)r.prob[k]);
        printf("],\"reads\":%u,\"bytes\":%u}\n", model.reads, model.bytes);
    }
    return 0;
}
