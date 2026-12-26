/* KMINI 2.4M runtime: picks one option of a menu for a short English request, or none.
 *
 * The model file is read through a callback, a few hundred bytes at a time, so it can
 * stay in flash. All working memory is inside km_model; nothing is allocated. */
#ifndef KMINI_H
#define KMINI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KM_T_UTT 24        /* words read from a request */
#define KM_T_OPT 8         /* words read from an option */
#define KM_MAX_OPTIONS 32
#define KM_REQUEST_BYTES 256   /* a request's words after normalisation, without spaces */
#define KM_OPTION_BYTES 128

#define KM_D 64
#define KM_H 128
#define KM_M 64
#define KM_MH 4
#define KM_HEADS 4
#define KM_TD 384
#define KM_GRAMS 16
#define KM_FEAT 287
#define KM_SECTIONS 35
#define KM_TILE 1056       /* bytes of weight rows held in RAM at a time */
#define KM_BLOCK 3         /* words that go through a layer together */

enum {
    KM_OK = 0,
    KM_ERR_READ = -1,      /* the read callback failed */
    KM_ERR_FILE = -2,      /* not a model file this code can run */
    KM_ERR_INPUT = -3,     /* no words, too many options, or text over the byte limits */
};

/* Copies len bytes at offset of the model file to dst. Returns 0 on success.
 * Offsets and lengths are always multiples of 4. */
typedef int (*km_read_fn)(void *ctx, uint32_t offset, void *dst, uint32_t len);

typedef struct { uint16_t off; uint8_t len, stem; } km_tok;
typedef struct { uint32_t kind, offset, rows, cols; } km_section;

typedef struct {
    int n;                          /* options scored */
    int best;                       /* index of the most probable option */
    int act;                        /* 1 when prob[best] reaches the threshold */
    float none;                     /* probability that no option fits */
    float prob[KM_MAX_OPTIONS];
} km_result;

typedef struct km_model {
    km_read_fn read;
    void *ctx;
    void (*tick)(void *ctx);        /* optional: called between steps of a long computation */
    uint32_t size, crc;
    float threshold;
    uint32_t reads, bytes;          /* read calls and bytes since the last km_choose started */
    km_section sec[KM_SECTIONS];

    /* working memory */
    int16_t a[KM_T_UTT][KM_H], b[KM_T_UTT][KM_H];
    float sa[KM_T_UTT], sb[KM_T_UTT];
    uint16_t p[KM_HEADS][KM_T_UTT][KM_T_UTT];
    int16_t mu[KM_T_UTT][KM_M], mo[KM_T_OPT][KM_M];
    float u[KM_H], ua[KM_T_UTT], tu[KM_TD];
    float o[KM_H], oa[KM_T_OPT];
    float tmp[2 * KM_TD], par[640];
    int16_t xq[KM_BLOCK * KM_H], padq[KM_H];
    union { uint8_t bytes[KM_TILE]; uint32_t align; } tile;
    char utext[KM_REQUEST_BYTES], otext[KM_OPTION_BYTES];
    km_tok utok[KM_T_UTT], otok[KM_T_OPT];
} km_model;

/* Reads and checks the header. The caller sets nothing but passes the callback. */
int km_open(km_model *m, km_read_fn read, void *ctx);

/* CRC-32 of the file body, compared with the header. Reads the whole file once. */
int km_verify(km_model *m);

/* Scores the options. Texts are UTF-8; only ASCII letters, digits and apostrophes form words. */
int km_choose(km_model *m, const char *request, const char *const *options, int n, km_result *out);

#ifdef KM_TRACE
void km_trace(const char *name, const float *v, int n);
#endif

#ifdef __cplusplus
}
#endif
#endif
