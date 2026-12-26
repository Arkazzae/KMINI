/* KMINI 2.4M runtime. See kmini.h.
 *
 * Weights are 8-bit integers with one scale per row. A layer's input is turned into
 * 16-bit integers with one scale per vector, the products are summed as integers, and
 * the sum is scaled back to a float. Layer norms, softmax and the last small layers are
 * plain float code. Word vectors of a text are kept as 16-bit integers between layers. */
#include "kmini.h"

#include <math.h>
#include <string.h>

#define KM_N_WORD 20480u
#define KM_N_CHAR 12288u
#define HEAD_DIM (KM_H / KM_HEADS)
#define MATCH_DIM (KM_M / KM_MH)

enum {
    S_TABLE, S_UP_W, S_UP_B, S_CONV_W, S_CONV_B, S_NORM1_W, S_NORM1_B, S_ATT_IN_W, S_ATT_IN_B,
    S_ATT_OUT_W, S_ATT_OUT_B, S_NORM2_W, S_NORM2_B, S_FFN0_W, S_FFN0_B, S_FFN2_W, S_FFN2_B,
    S_NORM3_W, S_NORM3_B, S_ATTEND_W, S_ATTEND_B, S_MATCH_W, S_MATCH_B, S_TEACH_W, S_TEACH_B,
    S_SC0_W, S_SC0_B, S_SC3_W, S_SC3_B, S_FIT_W, S_FIT_B, S_MENU0_W, S_MENU0_B, S_MENU2_W, S_MENU2_B
};

/* kind, rows, cols of every section, in file order */
static const uint32_t SHAPE[KM_SECTIONS][3] = {
    {1, KM_N_WORD + KM_N_CHAR, KM_D},
    {1, KM_H, KM_D}, {0, 1, KM_H},
    {1, KM_H, 3 * KM_H}, {0, 1, KM_H},
    {0, 1, KM_H}, {0, 1, KM_H},
    {1, 3 * KM_H, KM_H}, {0, 1, 3 * KM_H},
    {1, KM_H, KM_H}, {0, 1, KM_H},
    {0, 1, KM_H}, {0, 1, KM_H},
    {1, 2 * KM_H, KM_H}, {0, 1, 2 * KM_H},
    {1, KM_H, 2 * KM_H}, {0, 1, KM_H},
    {0, 1, KM_H}, {0, 1, KM_H},
    {0, 1, KM_H}, {0, 1, 1},
    {1, KM_M, KM_H}, {0, 1, KM_M},
    {1, KM_TD, KM_H}, {0, 1, KM_TD},
    {1, KM_H, KM_FEAT}, {0, 1, KM_H},
    {1, KM_H, KM_H}, {0, 1, KM_H},
    {0, 1, KM_H}, {0, 1, 1},
    {0, 16, 4}, {0, 1, 16},
    {0, 1, 16}, {0, 1, 1},
};

#ifdef KM_TRACE
#define TR(name, v, n) km_trace(name, v, n)
#else
#define TR(name, v, n) ((void)0)
#endif

/* ---------------------------------------------------------------- file access */

#define CHECK(x) do { int e_ = (x); if (e_) return e_; } while (0)

static int rd(km_model *m, uint32_t off, void *dst, uint32_t len) {
    if (off > m->size || len > m->size - off) return KM_ERR_FILE;
    m->reads++;
    m->bytes += len;
    return m->read(m->ctx, off, dst, len) ? KM_ERR_READ : KM_OK;
}

static uint32_t record_size(const km_section *s) { return 4 + ((s->cols + 3u) & ~3u); }

static int floats(km_model *m, int sec, float *dst) {
    const km_section *s = &m->sec[sec];
    return rd(m, s->offset, dst, 4 * s->rows * s->cols);
}

typedef struct { uint32_t off, rec; int left, have; const uint8_t *at; } km_rows;

static void rows_open(km_model *m, km_rows *it, int sec, int row0, int n) {
    const km_section *s = &m->sec[sec];
    it->rec = record_size(s);
    it->off = s->offset + (uint32_t)row0 * it->rec;
    it->left = n;
    it->have = 0;
    it->at = 0;
}

/* The next row: a float scale followed by int8 weights. NULL when the read fails. */
static const uint8_t *rows_next(km_model *m, km_rows *it) {
    if (!it->have) {
        int fit = (int)(KM_TILE / it->rec);
        int take = it->left < fit ? it->left : fit;
        if (take < 1 || rd(m, it->off, m->tile.bytes, (uint32_t)take * it->rec)) return 0;
        it->off += (uint32_t)take * it->rec;
        it->left -= take;
        it->have = take;
        it->at = m->tile.bytes;
    }
    const uint8_t *row = it->at;
    it->at += it->rec;
    it->have--;
    return row;
}

/* ---------------------------------------------------------------- arithmetic */

static int32_t dot8(const int8_t *w, const int16_t *x, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; i++) s += (int32_t)w[i] * x[i];
    return s;
}

/* Sum of products of two 16-bit vectors, each product shifted right to keep the sum in 32 bits. */
static int32_t dot16(const int16_t *a, const int16_t *b, int n, int shift) {
    int32_t s = 0;
    for (int i = 0; i < n; i++) s += ((int32_t)a[i] * b[i]) >> shift;
    return s;
}

/* Floats to 16-bit integers; returns the scale (x = q * scale). The scale is a power of two that
 * puts the largest value between 16384 and 32767, so the conversion needs only integer shifts. */
static float quant(const float *x, int n, int16_t *q) {
    union { float f; uint32_t u; } v;
    uint32_t top = 0;
    for (int i = 0; i < n; i++) {
        v.f = x[i];
        uint32_t a = v.u & 0x7fffffffu;
        if (a > top) top = a;
    }
    int etop = (int)(top >> 23);
    if (etop < 16 || etop == 255) {             /* all zero (or too small to matter), or not a number */
        memset(q, 0, (size_t)n * sizeof *q);
        return 0.0f;
    }
    for (int i = 0; i < n; i++) {
        v.f = x[i];
        int ex = (int)(v.u >> 23 & 0xffu), r = 9 + etop - ex;
        int32_t mag = 0;
        if (ex && r < 25) {
            mag = (int32_t)((((v.u & 0x7fffffu) | 0x800000u) + (1u << (r - 1))) >> r);
            if (mag > 32767) mag = 32767;
        }
        q[i] = (int16_t)(v.u >> 31 ? -mag : mag);
    }
    v.u = (uint32_t)(etop - 14) << 23;
    return v.f;
}

/* Rows of a matrix section times k input vectors, in one pass over the rows:
 * y[j * n + r] = row r times vector j, plus bias[r]. Vector j starts at xq + j * stride. */
static int matvec(km_model *m, int sec, int row0, int n, int k, const int16_t *xq, int stride,
                  const float *sx, int cols, const float *bias, float *y) {
    km_rows it;
    rows_open(m, &it, sec, row0, n);
    for (int r = 0; r < n; r++) {
        const uint8_t *row = rows_next(m, &it);
        if (!row) return KM_ERR_READ;
        const int8_t *w = (const int8_t *)row + 4;
        float s;
        memcpy(&s, row, 4);
        for (int j = 0; j < k; j++)
            y[j * n + r] = (float)dot8(w, xq + j * stride, cols) * (s * sx[j]) + bias[r];
    }
    return KM_OK;
}

static void layernorm(float *x, const float *w, const float *b, int n) {
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    float inv = 1.0f / sqrtf(var / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) x[i] = (x[i] - mean) * inv * w[i] + b[i];
}

static void softmax(float *x, int n) {
    float top = x[0], sum = 0.0f;
    for (int i = 1; i < n; i++) if (x[i] > top) top = x[i];
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - top);
        sum += x[i];
    }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

/* y[c] = sum over words j of coef[j] * word j, for columns c0 .. c0+len-1. */
static void mix(const float *coef, int16_t (*tok)[KM_H], const float *st, int n, int c0, int len, float *y) {
    float w[KM_T_UTT];
    int16_t wq[KM_T_UTT];
    for (int j = 0; j < n; j++) w[j] = coef[j] * st[j];
    float s = quant(w, n, wq) * 64.0f;
    for (int c = c0; c < c0 + len; c++) {
        int32_t acc = 0;
        for (int j = 0; j < n; j++) acc += ((int32_t)wq[j] * tok[j][c]) >> 6;
        y[c - c0] = (float)acc * s;
    }
}

/* ---------------------------------------------------------------- BLAKE2b, 8-byte digest */

static const uint64_t B2_IV[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};
static const uint8_t B2_SIGMA[12][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
};

static uint64_t rotr64(uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

static void b2_compress(uint64_t h[8], const uint8_t block[128], uint64_t t, int last) {
    uint64_t v[16], w[16];
    for (int i = 0; i < 16; i++) {
        uint64_t x = 0;
        for (int j = 7; j >= 0; j--) x = (x << 8) | block[8 * i + j];
        w[i] = x;
    }
    for (int i = 0; i < 8; i++) {
        v[i] = h[i];
        v[i + 8] = B2_IV[i];
    }
    v[12] ^= t;
    if (last) v[14] = ~v[14];
    for (int r = 0; r < 12; r++) {
        const uint8_t *s = B2_SIGMA[r];
#define G(a, b, c, d, x, y) \
        v[a] += v[b] + w[x]; v[d] = rotr64(v[d] ^ v[a], 32); v[c] += v[d]; v[b] = rotr64(v[b] ^ v[c], 24); \
        v[a] += v[b] + w[y]; v[d] = rotr64(v[d] ^ v[a], 16); v[c] += v[d]; v[b] = rotr64(v[b] ^ v[c], 63);
        G(0, 4, 8, 12, s[0], s[1]) G(1, 5, 9, 13, s[2], s[3]) G(2, 6, 10, 14, s[4], s[5]) G(3, 7, 11, 15, s[6], s[7])
        G(0, 5, 10, 15, s[8], s[9]) G(1, 6, 11, 12, s[10], s[11]) G(2, 7, 8, 13, s[12], s[13]) G(3, 4, 9, 14, s[14], s[15])
#undef G
    }
    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}

/* 1 + (BLAKE2b-64 of kind followed by s, read as a big-endian number) mod (n - 1). */
static uint32_t bucket(char kind, const char *s, int len, uint32_t n) {
    uint64_t h[8];
    uint8_t block[128];
    for (int i = 0; i < 8; i++) h[i] = B2_IV[i];
    h[0] ^= 0x01010000ULL ^ 8ULL;
    int total = len + 1, done = 0;
    for (;;) {
        int take = total - done > 128 ? 128 : total - done;
        memset(block, 0, sizeof block);
        for (int i = 0; i < take; i++) block[i] = (uint8_t)(done + i == 0 ? kind : s[done + i - 1]);
        done += take;
        if (done == total) {
            b2_compress(h, block, (uint64_t)done, 1);
            break;
        }
        b2_compress(h, block, (uint64_t)done, 0);
    }
    uint64_t le = h[0], be = 0;
    for (int i = 0; i < 8; i++) {
        be = (be << 8) | (le & 0xff);
        le >>= 8;
    }
    return 1u + (uint32_t)(be % (uint64_t)(n - 1));
}

/* ---------------------------------------------------------------- text */

/* The next character as a word character (a-z, 0-9), an apostrophe, a space for anything else, or 0. */
static int next_char(const unsigned char **pp) {
    const unsigned char *p = *pp;
    int c = *p;
    if (!c) return 0;
    if (c == 0xE2 && p[1] == 0x80 && p[2] == 0x99) {
        *pp = p + 3;
        return '\'';
    }
    *pp = p + 1;
    if (c >= 'A' && c <= 'Z') return c + 32;
    if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '\'') return c;
    return ' ';
}

static int is_word(int c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'); }
static int is_letter(int c) { return c >= 'a' && c <= 'z'; }

static int stem_len(const char *w, int len) {
    static const char suffix[4][4] = {"ing", "ed", "es", "s"};
    static const uint8_t size[4] = {3, 2, 2, 1};
    for (int i = 0; i < 4; i++)
        if (len - size[i] >= 3 && !memcmp(w + len - size[i], suffix[i], size[i])) return len - size[i];
    return len;
}

/* Words of a text: runs of a-z0-9, optionally followed by an apostrophe and letters.
 * Returns the number of words kept (at most max), or KM_ERR_INPUT when they do not fit. */
static int tokenise(const char *text, int max, char *buf, int cap, km_tok *tok) {
    const unsigned char *p = (const unsigned char *)text;
    int n = 0, used = 0;
    while (n < max) {
        const unsigned char *q = p;
        int c = next_char(&q);
        if (!c) break;
        if (!is_word(c)) {
            p = q;
            continue;
        }
        int start = used;
        while (is_word(c)) {
            if (used >= cap) return KM_ERR_INPUT;
            buf[used++] = (char)c;
            p = q;
            c = next_char(&q);
        }
        if (c == '\'') {
            const unsigned char *r = q;
            int d = next_char(&r);
            if (is_letter(d)) {
                if (used >= cap) return KM_ERR_INPUT;
                buf[used++] = '\'';
                do {
                    if (used >= cap) return KM_ERR_INPUT;
                    buf[used++] = (char)d;
                    p = r;
                    d = next_char(&r);
                } while (is_letter(d));
            }
        }
        if (used - start > 255) return KM_ERR_INPUT;
        tok[n].off = (uint16_t)start;
        tok[n].len = (uint8_t)(used - start);
        tok[n].stem = (uint8_t)stem_len(buf + start, used - start);
        n++;
    }
    return n;
}

/* ---------------------------------------------------------------- encoder */

/* A word's vector: two rows for the whole word plus the mean of the rows of its character
 * 3-5-grams, as 16-bit integers with one scale. The rows are summed as integers. */
static int embed(km_model *m, const char *w, int len, int16_t *out, float *scale) {
    enum { ROWS = 2 + KM_GRAMS, REC = 4 + KM_D };
    uint8_t *rec = (uint8_t *)m->a;             /* free while words are being embedded */
    uint32_t row[ROWS];
    float weight[ROWS];
    int16_t wq[ROWS];
    int n = 0;
    row[n++] = bucket('w', w, len, KM_N_WORD);
    row[n++] = bucket('v', w, len, KM_N_WORD);
    for (int size = 3; size <= 5; size++)
        for (int j = 0; j + size <= len + 2 && n < ROWS; j++) {
            char gram[5];
            for (int i = 0; i < size; i++) {
                int at = j + i;
                gram[i] = at == 0 ? '<' : at == len + 1 ? '>' : w[at - 1];
            }
            row[n++] = KM_N_WORD + bucket('c', gram, size, KM_N_CHAR);
        }
    const km_section *s = &m->sec[S_TABLE];
    for (int i = 0; i < n; i++) {
        CHECK(rd(m, s->offset + row[i] * REC, rec + i * REC, REC));
        memcpy(&weight[i], rec + i * REC, 4);
        if (i >= 2) weight[i] /= (float)(n - 2);
    }
    float sw = quant(weight, n, wq);
    int32_t *acc = (int32_t *)m->tmp, top = 0;      /* the float work area is free here */
    for (int c = 0; c < KM_D; c++) {
        int32_t sum = 0;
        for (int i = 0; i < n; i++) sum += (int32_t)wq[i] * (int8_t)rec[i * REC + 4 + c];
        acc[c] = sum;
        if (sum > top) top = sum;
        if (-sum > top) top = -sum;
    }
    int shift = 0;
    while ((top >> shift) > 32767) shift++;
    for (int c = 0; c < KM_D; c++)
        out[c] = (int16_t)(shift ? (acc[c] + (1 << (shift - 1))) >> shift : acc[c]);
    *scale = sw * (float)(1u << shift);
    return KM_OK;
}

#define TICK(m) do { if ((m)->tick) (m)->tick((m)->ctx); } while (0)

/* Encodes n words of a text padded to T slots. Leaves the word vectors in m->b and writes the
 * pooled vector, the pooling weights, the matching vectors and the teacher-space vector.
 * Words go through each layer KM_BLOCK at a time, so a layer's weights are read once per block. */
static int encode(km_model *m, const char *text, const km_tok *tok, int n, int T, int who,
                  float *pooled, float *weight, int16_t (*match)[KM_M], float *teacher) {
    float *t1 = m->tmp, *par = m->par, sx[KM_BLOCK];
    (void)who;

    /* word vectors -> b (first KM_D entries) */
    for (int t = 0; t < n; t++) {
        CHECK(embed(m, text + tok[t].off, tok[t].len, m->b[t], &m->sb[t]));
#ifdef KM_TRACE
        if (who == 0 && t == 0) {
            for (int c = 0; c < KM_D; c++) t1[c] = m->sb[t] * (float)m->b[t][c];
            TR("emb0", t1, KM_D);
        }
#endif
    }
    TICK(m);

#define BLOCKS for (int t0 = 0, k; k = n - t0 < KM_BLOCK ? n - t0 : KM_BLOCK, t0 < n; t0 += KM_BLOCK)

    /* up: b -> a. An empty slot enters the convolution as the bias of this layer. */
    CHECK(floats(m, S_UP_B, par));
    float spad = quant(par, KM_H, m->padq);
    BLOCKS {
        CHECK(matvec(m, S_UP_W, 0, KM_H, k, m->b[t0], KM_H, m->sb + t0, KM_D, par, t1));
        for (int j = 0; j < k; j++) {
            if (who == 0 && t0 + j == 0) TR("xpre0", t1, KM_H);
            m->sa[t0 + j] = quant(t1 + j * KM_H, KM_H, m->a[t0 + j]);
        }
    }
    TICK(m);

    /* convolution over neighbours, residual, norm1: a -> b */
    CHECK(floats(m, S_CONV_B, par));
    CHECK(floats(m, S_NORM1_W, par + KM_H));
    CHECK(floats(m, S_NORM1_B, par + 2 * KM_H));
    BLOCKS {
        km_rows it;
        rows_open(m, &it, S_CONV_W, 0, KM_H);
        for (int r = 0; r < KM_H; r++) {
            const uint8_t *row = rows_next(m, &it);
            if (!row) return KM_ERR_READ;
            const int8_t *w = (const int8_t *)row + 4;
            float s;
            memcpy(&s, row, 4);
            for (int j = 0; j < k; j++) {
                int t = t0 + j;
                float acc = 0.0f;
                if (t > 0) acc += m->sa[t - 1] * (float)dot8(w, m->a[t - 1], KM_H);
                acc += m->sa[t] * (float)dot8(w + KM_H, m->a[t], KM_H);
                if (t + 1 < n) acc += m->sa[t + 1] * (float)dot8(w + 2 * KM_H, m->a[t + 1], KM_H);
                else if (t + 1 < T) acc += spad * (float)dot8(w + 2 * KM_H, m->padq, KM_H);
                float v = s * acc + par[r];
                t1[j * KM_H + r] = (v > 0.0f ? v : 0.0f) + m->sa[t] * (float)m->a[t][r];
            }
        }
        for (int j = 0; j < k; j++) {
            int t = t0 + j;
            layernorm(t1 + j * KM_H, par + KM_H, par + 2 * KM_H, KM_H);
            if (who == 0 && t == 0) TR("x1_0", t1 + j * KM_H, KM_H);
            if (who == 0 && t == n - 1) TR("x1_last", t1 + j * KM_H, KM_H);
            m->sb[t] = quant(t1 + j * KM_H, KM_H, m->b[t]);
        }
        TICK(m);
    }

    /* self-attention. Keys -> a. */
    CHECK(floats(m, S_ATT_IN_B, par));
    BLOCKS {
        CHECK(matvec(m, S_ATT_IN_W, KM_H, KM_H, k, m->b[t0], KM_H, m->sb + t0, KM_H, par + KM_H, t1));
        for (int j = 0; j < k; j++) m->sa[t0 + j] = quant(t1 + j * KM_H, KM_H, m->a[t0 + j]);
    }
    TICK(m);
    /* Queries against keys -> attention weights p. */
    BLOCKS {
        CHECK(matvec(m, S_ATT_IN_W, 0, KM_H, k, m->b[t0], KM_H, m->sb + t0, KM_H, par, t1));
        for (int j = 0; j < k; j++) {
            float sq = quant(t1 + j * KM_H, KM_H, m->xq) * (64.0f / sqrtf((float)HEAD_DIM));
            for (int h = 0; h < KM_HEADS; h++) {
                float sc[KM_T_UTT];
                for (int i = 0; i < n; i++)
                    sc[i] = (float)dot16(m->xq + h * HEAD_DIM, m->a[i] + h * HEAD_DIM, HEAD_DIM, 6) * (sq * m->sa[i]);
                softmax(sc, n);
                for (int i = 0; i < n; i++) m->p[h][t0 + j][i] = (uint16_t)(sc[i] * 65535.0f + 0.5f);
            }
        }
    }
    TICK(m);
    /* Values -> a (the keys are no longer needed). */
    BLOCKS {
        CHECK(matvec(m, S_ATT_IN_W, 2 * KM_H, KM_H, k, m->b[t0], KM_H, m->sb + t0, KM_H, par + 2 * KM_H, t1));
        for (int j = 0; j < k; j++) m->sa[t0 + j] = quant(t1 + j * KM_H, KM_H, m->a[t0 + j]);
    }
    TICK(m);
    /* Weighted values, output projection, residual, norm2: -> b in place. */
    CHECK(floats(m, S_ATT_OUT_B, par));
    CHECK(floats(m, S_NORM2_W, par + KM_H));
    CHECK(floats(m, S_NORM2_B, par + 2 * KM_H));
    BLOCKS {
        for (int j = 0; j < k; j++) {
            for (int h = 0; h < KM_HEADS; h++) {
                float coef[KM_T_UTT];
                for (int i = 0; i < n; i++) coef[i] = (float)m->p[h][t0 + j][i] * (1.0f / 65535.0f);
                mix(coef, m->a, m->sa, n, h * HEAD_DIM, HEAD_DIM, t1 + h * HEAD_DIM);
            }
            sx[j] = quant(t1, KM_H, m->xq + j * KM_H);
        }
        CHECK(matvec(m, S_ATT_OUT_W, 0, KM_H, k, m->xq, KM_H, sx, KM_H, par, t1));
        for (int j = 0; j < k; j++) {
            int t = t0 + j;
            float *y = t1 + j * KM_H;
            for (int c = 0; c < KM_H; c++) y[c] += m->sb[t] * (float)m->b[t][c];
            layernorm(y, par + KM_H, par + 2 * KM_H, KM_H);
            m->sb[t] = quant(y, KM_H, m->b[t]);
        }
        TICK(m);
    }

    /* feed-forward, residual, norm3: b in place. The hidden layer's integers borrow a. */
    CHECK(floats(m, S_FFN0_B, par));
    CHECK(floats(m, S_FFN2_B, par + 2 * KM_H));
    CHECK(floats(m, S_NORM3_W, par + 3 * KM_H));
    CHECK(floats(m, S_NORM3_B, par + 4 * KM_H));
    BLOCKS {
        CHECK(matvec(m, S_FFN0_W, 0, 2 * KM_H, k, m->b[t0], KM_H, m->sb + t0, KM_H, par, t1));
        for (int j = 0; j < k; j++) {
            float *hid = t1 + j * 2 * KM_H;
            for (int c = 0; c < 2 * KM_H; c++) if (hid[c] < 0.0f) hid[c] = 0.0f;
            sx[j] = quant(hid, 2 * KM_H, m->a[0] + j * 2 * KM_H);
        }
        CHECK(matvec(m, S_FFN2_W, 0, KM_H, k, m->a[0], 2 * KM_H, sx, 2 * KM_H, par + 2 * KM_H, t1));
        for (int j = 0; j < k; j++) {
            int t = t0 + j;
            float *y = t1 + j * KM_H;
            for (int c = 0; c < KM_H; c++) y[c] += m->sb[t] * (float)m->b[t][c];
            layernorm(y, par + 3 * KM_H, par + 4 * KM_H, KM_H);
            if (who == 0 && t == 0) TR("ux0", y, KM_H);
            if (who == 0 && t == n - 1) TR("ux_last", y, KM_H);
            m->sb[t] = quant(y, KM_H, m->b[t]);
        }
        TICK(m);
    }

    /* attention pooling */
    CHECK(floats(m, S_ATTEND_W, par));
    CHECK(floats(m, S_ATTEND_B, par + KM_H));
    float sw = quant(par, KM_H, m->xq) * 256.0f;
    for (int t = 0; t < n; t++)
        weight[t] = (float)dot16(m->xq, m->b[t], KM_H, 8) * (sw * m->sb[t]) + par[KM_H];
    softmax(weight, n);
    mix(weight, m->b, m->sb, n, 0, KM_H, pooled);

    /* matching vectors: unit length in each of KM_MH subspaces, as Q14 */
    CHECK(floats(m, S_MATCH_B, par));
    BLOCKS {
        CHECK(matvec(m, S_MATCH_W, 0, KM_M, k, m->b[t0], KM_H, m->sb + t0, KM_H, par, t1));
        for (int j = 0; j < k; j++)
            for (int h = 0; h < KM_MH; h++) {
                float *v = t1 + j * KM_M + h * MATCH_DIM, sum = 0.0f;
                for (int c = 0; c < MATCH_DIM; c++) sum += v[c] * v[c];
                float norm = sqrtf(sum);
                float scale = 16384.0f / (norm > 1e-12f ? norm : 1e-12f);
                for (int c = 0; c < MATCH_DIM; c++) {
                    float x = v[c] * scale;
                    match[t0 + j][h * MATCH_DIM + c] = (int16_t)(x >= 0.0f ? x + 0.5f : x - 0.5f);
                }
            }
    }
    TICK(m);
#undef BLOCKS

    /* the pooled vector in the teacher's space */
    CHECK(floats(m, S_TEACH_B, par));
    sx[0] = quant(pooled, KM_H, m->xq);
    CHECK(matvec(m, S_TEACH_W, 0, KM_TD, 1, m->xq, 0, sx, KM_H, par, teacher));
    TICK(m);
    return KM_OK;
}

/* ---------------------------------------------------------------- decision */

static float cosine(const float *a, const float *b, int n) {
    float ab = 0.0f, aa = 0.0f, bb = 0.0f;
    for (int i = 0; i < n; i++) {
        ab += a[i] * b[i];
        aa += a[i] * a[i];
        bb += b[i] * b[i];
    }
    aa = sqrtf(aa);
    bb = sqrtf(bb);
    return ab / ((aa > 1e-8f ? aa : 1e-8f) * (bb > 1e-8f ? bb : 1e-8f));
}

/* The 287 inputs of the scorer for the option now in m->o, m->oa, m->mo, m->otok, with its
 * teacher-space vector in to. Written to feat. */
static void features(km_model *m, int nu, int no, const float *to, float *feat) {
    float lab[KM_MH][KM_T_OPT], utt[KM_MH][KM_T_UTT];
    for (int c = 0; c < KM_H; c++) {
        feat[c] = m->u[c] * m->o[c];
        feat[KM_H + c] = fabsf(m->u[c] - m->o[c]);
    }
    for (int h = 0; h < KM_MH; h++) {
        for (int t = 0; t < no; t++) lab[h][t] = -1.0f;
        for (int s = 0; s < nu; s++) utt[h][s] = -1.0f;
        for (int t = 0; t < no; t++)
            for (int s = 0; s < nu; s++) {
                float v = (float)dot16(m->mo[t] + h * MATCH_DIM, m->mu[s] + h * MATCH_DIM, MATCH_DIM, 0)
                          * (1.0f / 268435456.0f);
                if (v > lab[h][t]) lab[h][t] = v;
                if (v > utt[h][s]) utt[h][s] = v;
            }
    }
    float *cover = feat + 2 * KM_H;
    for (int h = 0; h < KM_MH; h++) {
        float wsum = 0.0f, sum = 0.0f, low = 1.0f;
        for (int t = 0; t < no; t++) {
            wsum += m->oa[t] * lab[h][t];
            sum += lab[h][t];
            if (lab[h][t] < low) low = lab[h][t];
        }
        cover[h] = wsum;
        cover[KM_MH + h] = sum / (float)no;
        cover[2 * KM_MH + h] = low;
        wsum = 0.0f;
        sum = 0.0f;
        float high = -1.0f;
        for (int s = 0; s < nu; s++) {
            wsum += m->ua[s] * utt[h][s];
            sum += utt[h][s];
            if (utt[h][s] > high) high = utt[h][s];
        }
        cover[3 * KM_MH + h] = wsum;
        cover[4 * KM_MH + h] = sum / (float)nu;
        cover[5 * KM_MH + h] = high;
    }
    /* words with the same stem */
    float *exact = cover + 6 * KM_MH;
    uint32_t seen_u = 0;
    float lab_w = 0.0f, lab_n = 0.0f, utt_w = 0.0f, utt_n = 0.0f;
    for (int t = 0; t < no; t++) {
        int any = 0;
        for (int s = 0; s < nu; s++)
            if (m->otok[t].stem == m->utok[s].stem
                && !memcmp(m->otext + m->otok[t].off, m->utext + m->utok[s].off, m->otok[t].stem)) {
                any = 1;
                seen_u |= 1u << s;
            }
        if (any) {
            lab_w += m->oa[t];
            lab_n += 1.0f;
        }
    }
    for (int s = 0; s < nu; s++)
        if (seen_u >> s & 1u) {
            utt_w += m->ua[s];
            utt_n += 1.0f;
        }
    exact[0] = lab_w;
    exact[1] = lab_n / (float)no;
    exact[2] = utt_w;
    exact[3] = utt_n / (float)nu;
    exact[4] = cosine(m->u, m->o, KM_H);
    exact[5] = cosine(m->tu, to, KM_TD);
    exact[6] = (float)no / (float)KM_T_OPT;
}

int km_choose(km_model *m, const char *request, const char *const *options, int n, km_result *out) {
    float fit[KM_MAX_OPTIONS], *t1 = m->tmp, *t2 = m->tmp + KM_TD, *par = m->par;
    m->reads = m->bytes = 0;
    if (n < 1 || n > KM_MAX_OPTIONS) return KM_ERR_INPUT;
    int nu = tokenise(request, KM_T_UTT, m->utext, KM_REQUEST_BYTES, m->utok);
    if (nu < 1) return KM_ERR_INPUT;
    CHECK(encode(m, m->utext, m->utok, nu, KM_T_UTT, 0, m->u, m->ua, m->mu, m->tu));
    TR("u", m->u, KM_H);
    TR("ua", m->ua, nu);
    TR("tu", m->tu, KM_TD);

    for (int k = 0; k < n; k++) {
        int no = tokenise(options[k], KM_T_OPT, m->otext, KM_OPTION_BYTES, m->otok);
        if (no < 1) return KM_ERR_INPUT;
        CHECK(encode(m, m->otext, m->otok, no, KM_T_OPT, 1 + k, m->o, m->oa, m->mo, t2));
        if (k == 0) {
            TR("o0", m->o, KM_H);
            TR("oa0", m->oa, no);
        }
        features(m, nu, no, t2, t1);
        TR("feat", t1, KM_FEAT);

        /* scorer: the two halves of the pooled part and the small features keep their own scales */
        int16_t *q0 = m->a[0], *q1 = m->a[1], *q2 = m->a[2];
        float s0 = quant(t1, KM_H, q0), s1 = quant(t1 + KM_H, KM_H, q1);
        float s2 = quant(t1 + 2 * KM_H, KM_FEAT - 2 * KM_H, q2);
        CHECK(floats(m, S_SC0_B, par));
        CHECK(floats(m, S_SC3_B, par + KM_H));
        CHECK(floats(m, S_FIT_W, par + 2 * KM_H));
        CHECK(floats(m, S_FIT_B, par + 3 * KM_H));
        km_rows it;
        rows_open(m, &it, S_SC0_W, 0, KM_H);
        for (int r = 0; r < KM_H; r++) {
            const uint8_t *row = rows_next(m, &it);
            if (!row) return KM_ERR_READ;
            const int8_t *w = (const int8_t *)row + 4;
            float s;
            memcpy(&s, row, 4);
            float v = s * (s0 * (float)dot8(w, q0, KM_H) + s1 * (float)dot8(w + KM_H, q1, KM_H)
                           + s2 * (float)dot8(w + 2 * KM_H, q2, KM_FEAT - 2 * KM_H)) + par[r];
            t2[r] = v > 0.0f ? v : 0.0f;
        }
        float sx = quant(t2, KM_H, m->xq);
        CHECK(matvec(m, S_SC3_W, 0, KM_H, 1, m->xq, 0, &sx, KM_H, par + KM_H, t1));
        float f = par[3 * KM_H];
        for (int c = 0; c < KM_H; c++) if (t1[c] > 0.0f) f += par[2 * KM_H + c] * t1[c];
        fit[k] = f;
        TICK(m);
    }
    TR("fit", fit, n);

    /* how each option stands against the rest of the menu */
    CHECK(floats(m, S_MENU0_W, par));
    CHECK(floats(m, S_MENU0_B, par + 64));
    CHECK(floats(m, S_MENU2_W, par + 80));
    CHECK(floats(m, S_MENU2_B, par + 96));
    float top = fit[0], second = fit[0], mean = 0.0f;
    int at = 0;
    for (int k = 1; k < n; k++) if (fit[k] > top) { top = fit[k]; at = k; }
    for (int k = 0, first = 1; k < n; k++) {
        mean += fit[k];
        if (k == at) continue;
        if (first || fit[k] > second) second = fit[k];
        first = 0;
    }
    if (n == 1) second = top;
    mean /= (float)n;
    float logit[KM_MAX_OPTIONS + 1];
    logit[0] = 0.0f;
    for (int k = 0; k < n; k++) {
        float rel[4] = {fit[k], fit[k] - (fit[k] == top ? second : top), fit[k] - mean, (float)n / 6.0f};
        float y = par[96];
        for (int j = 0; j < 16; j++) {
            float hsum = par[64 + j];
            for (int c = 0; c < 4; c++) {
                float v = rel[c] > 20.0f ? 20.0f : rel[c] < -20.0f ? -20.0f : rel[c];
                hsum += par[4 * j + c] * v;
            }
            if (hsum > 0.0f) y += par[80 + j] * hsum;
        }
        logit[1 + k] = fit[k] + y;
    }
    TR("logits", logit + 1, n);
    softmax(logit, n + 1);
    out->n = n;
    out->none = logit[0];
    out->best = 0;
    for (int k = 0; k < n; k++) {
        out->prob[k] = logit[1 + k];
        if (out->prob[k] > out->prob[out->best]) out->best = k;
    }
    out->act = out->prob[out->best] >= m->threshold;
    return KM_OK;
}

/* ---------------------------------------------------------------- opening the file */

static uint32_t get32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

int km_open(km_model *m, km_read_fn read, void *ctx) {
    static const uint32_t dims[11] = {KM_N_WORD, KM_N_CHAR, KM_GRAMS, KM_D, KM_H, KM_M, KM_HEADS, KM_MH,
                                      KM_TD, KM_T_UTT, KM_T_OPT};
    uint8_t *head = m->tile.bytes;
    m->read = read;
    m->ctx = ctx;
    m->tick = 0;
    m->reads = m->bytes = 0;
    m->size = 64;
    CHECK(rd(m, 0, head, 64));
    if (memcmp(head, "KMN1", 4) || get32(head + 4) != 1) return KM_ERR_FILE;
    for (int i = 0; i < 11; i++)
        if (get32(head + 16 + 4 * i) != dims[i]) return KM_ERR_FILE;
    uint32_t size = get32(head + 8);
    m->crc = get32(head + 12);
    memcpy(&m->threshold, head + 60, 4);
    if (size < 68 + 16 * KM_SECTIONS) return KM_ERR_FILE;
    m->size = size;
    CHECK(rd(m, 64, head, 4 + 16 * KM_SECTIONS));
    if (get32(head) != KM_SECTIONS) return KM_ERR_FILE;
    for (int i = 0; i < KM_SECTIONS; i++) {
        const uint8_t *e = head + 4 + 16 * i;
        km_section *s = &m->sec[i];
        s->kind = get32(e);
        s->offset = get32(e + 4);
        s->rows = get32(e + 8);
        s->cols = get32(e + 12);
        if (s->kind != SHAPE[i][0] || s->rows != SHAPE[i][1] || s->cols != SHAPE[i][2]) return KM_ERR_FILE;
        uint32_t bytes = s->kind ? s->rows * record_size(s) : 4 * s->rows * s->cols;
        if ((s->offset & 3u) || s->offset > size || bytes > size - s->offset) return KM_ERR_FILE;
    }
    return KM_OK;
}

int km_verify(km_model *m) {
    static const uint32_t nibble[16] = {
        0x00000000, 0x1db71064, 0x3b6e20c8, 0x26d930ac, 0x76dc4190, 0x6b6b51f4, 0x4db26158, 0x5005713c,
        0xedb88320, 0xf00f9344, 0xd6d6a3e8, 0xcb61b38c, 0x9b64c2b0, 0x86d3d2d4, 0xa00ae278, 0xbdbdf21c,
    };
    uint32_t crc = 0xffffffffu, at = 64;
    while (at < m->size) {
        uint32_t take = m->size - at < KM_TILE ? m->size - at : KM_TILE;
        CHECK(rd(m, at, m->tile.bytes, take));
        for (uint32_t i = 0; i < take; i++) {
            crc ^= m->tile.bytes[i];
            crc = nibble[crc & 15u] ^ (crc >> 4);
            crc = nibble[crc & 15u] ^ (crc >> 4);
        }
        at += take;
        TICK(m);
    }
    return (crc ^ 0xffffffffu) == m->crc ? KM_OK : KM_ERR_FILE;
}
