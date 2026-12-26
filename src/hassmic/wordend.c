/* The wake word's end by a small network: see wordend.h.  The reference is tools/wakealign/wordend.py (numpy), which
 * also writes the files; tests/unit/wordend_ref.py holds the two to each other. */
#include "wordend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HOP 160
#define WINDOW (WAKEALIGN_BEFORE + WAKEALIGN_AFTER)
#define PRYON (WAKEALIGN_BEFORE / HOP)  /* Pryon's end, a frame of the window */
#define F0 40                           /* the picture's first frame */
#define FIRST (PRYON - 60)              /* no command starts before it: 600 ms ahead of Pryon's end */
#define T (WINDOW / HOP - F0)           /* frames of the picture */
#define FRAME 400
#define LEAD 120                        /* a frame starts so many samples before its 10 ms */
#define NFFT 512
#define BINS (NFFT / 2 + 1)
#define NMEL 40
#define NPOS 12                         /* bumps 80 ms apart that say how far a frame is from Pryon's end */
#define NIN (NMEL + NPOS + 1)
#define WIDE 5                          /* frames a convolution joins */
#define MAXHID 128
#define MAXLAYERS 8
#define AROUND 2                        /* the answer's window: so many frames to each side (50 ms) */
#define SHIFT 2                         /* +20 ms nudge to offset the 5x clipping penalty's early bias */

/* Four floats at a time: 32-bit ARM's compiler leaves float loops scalar (NEON is not quite IEEE), these it does not */
typedef float v4 __attribute__((vector_size(16)));
#define BLOCK 16                        /* outputs summed at once: four of them, a cache line of weights */

struct wordend {
    int hid, layers, dil[MAXLAYERS];
    float *data, *in_w, *in_b, *w[MAXLAYERS], *b[MAXLAYERS], *out;      /* weights: a row of outputs per input */
    float win[FRAME], mel[NMEL][BINS], cosine[NFFT / 2], sine[NFFT / 2]; int from[NMEL], to[NMEL]; unsigned short rev[NFFT];
};

static double mel_of(double hz) { return 2595 * log10(1 + hz / 700); }

static void tables(struct wordend *e)
{
    double edge[NMEL + 2], lo = mel_of(60), hi = mel_of(7800);
    for (int i = 0; i < NMEL + 2; i++) edge[i] = 700 * (pow(10, (lo + (hi - lo) * i / (NMEL + 1)) / 2595) - 1);
    for (int m = 0; m < NMEL; m++) {
        e->from[m] = BINS;
        for (int k = 0; k < BINS; k++) {
            double f = k * 16000.0 / NFFT, up = (f - edge[m]) / (edge[m + 1] - edge[m]), down = (edge[m + 2] - f) / (edge[m + 2] - edge[m + 1]), v = fmin(up, down);
            e->mel[m][k] = v > 0 ? (float)v : 0;
            if (v > 0) { if (e->from[m] == BINS) e->from[m] = k; e->to[m] = k + 1; }
        }
    }
    for (int i = 0; i < FRAME; i++) e->win[i] = (float)(0.5 - 0.5 * cos(2 * M_PI * i / (FRAME - 1)));
    for (int i = 0; i < NFFT / 2; i++) { e->cosine[i] = (float)cos(2 * M_PI * i / NFFT); e->sine[i] = (float)-sin(2 * M_PI * i / NFFT); }
    for (int i = 0; i < NFFT; i++) { int r = 0; for (int b = 1, j = i; b < NFFT; b <<= 1, j >>= 1) r = r << 1 | (j & 1); e->rev[i] = (unsigned short)r; }
}

struct wordend *wordend_load(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    struct wordend *e = calloc(1, sizeof *e); char magic[4]; uint32_t h[4], d[MAXLAYERS];
    int ok = e && fread(magic, 1, 4, f) == 4 && !memcmp(magic, "HMWE", 4) && fread(h, 4, 4, f) == 4 && h[0] == 2 && h[1] == NIN
             && h[2] > 0 && h[2] <= MAXHID && h[2] % BLOCK == 0 && h[3] > 0 && h[3] <= MAXLAYERS && fread(d, 4, h[3], f) == h[3];
    for (uint32_t i = 0; ok && i < h[3]; i++) { ok = d[i] > 0 && d[i] < T; e->dil[i] = (int)d[i]; }
    if (ok) {
        size_t H = h[2], n = (NIN + 1) * H + h[3] * (WIDE * H + 1) * H + H;
        e->hid = (int)H; e->layers = (int)h[3];
        ok = (e->data = malloc(sizeof(float) * n)) && fread(e->data, 4, n, f) == n && fgetc(f) == EOF;
        for (size_t i = 0; ok && i < n; i++) ok = isfinite(e->data[i]);
        if (ok) {
            float *p = e->data;
            e->in_w = p; p += NIN * H; e->in_b = p; p += H;
            for (int i = 0; i < e->layers; i++) { e->w[i] = p; p += WIDE * H * H; e->b[i] = p; p += H; }
            e->out = p;
        }
    }
    fclose(f);
    if (!ok) { fprintf(stderr, "wordend: %s: not a word end network\n", path); wordend_free(e); return NULL; }
    tables(e);
    return e;
}

void wordend_free(struct wordend *e)
{
    if (!e) return;
    free(e->data); free(e);
}

static void fft(const struct wordend *e, float *re, float *im)
{
    for (int i = 0; i < NFFT; i++) {
        int j = e->rev[i]; float t;
        if (j > i) { t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (int half = 1; half < NFFT; half *= 2)
        for (int k = 0, step = NFFT / 2 / half; k < half; k++) {
            float c = e->cosine[k * step], s = e->sine[k * step];
            for (int i = k; i < NFFT; i += 2 * half) {
                int j = i + half; float r = re[j] * c - im[j] * s, q = re[j] * s + im[j] * c;
                re[j] = re[i] - r; im[j] = im[i] - q; re[i] += r; im[i] += q;
            }
        }
}

/* the picture: log mel power, its mean over the window taken out (how loud the talker is says nothing) */
static void picture(const struct wordend *e, const int16_t *pcm, float x[T][NIN])
{
    double sum = 0;
    for (int t = 0; t < T; t += 2) {                /* two frames in one transform: one real, the other imaginary */
        float z[2][NFFT] = { { 0 } }, pw[2][BINS];
        for (int j = 0; j < 2; j++)
            for (int i = 0, s = (F0 + t + j) * HOP - LEAD; i < FRAME; i++) z[j][i] = s + i < WINDOW ? pcm[s + i] * e->win[i] : 0;
        fft(e, z[0], z[1]);
        for (int k = 0; k < BINS; k++) {
            int n = (NFFT - k) % NFFT;
            float ar = z[0][k] + z[0][n], ai = z[1][k] - z[1][n], br = z[1][k] + z[1][n], bi = z[0][n] - z[0][k];
            pw[0][k] = (ar * ar + ai * ai) / 4; pw[1][k] = (br * br + bi * bi) / 4;
        }
        for (int j = 0; j < 2; j++) for (int m = 0; m < NMEL; m++) {
            float s = 1e3f;
            for (int k = e->from[m]; k < e->to[m]; k++) s += pw[j][k] * e->mel[m][k];
            sum += x[t + j][m] = logf(s);
        }
    }
    for (int t = 0; t < T; t++) for (int m = 0; m < NMEL; m++) x[t][m] = (x[t][m] - (float)(sum / (T * NMEL))) / 4;
}

/* out[t] = max(0, b + the sum over the inputs of frame t of value * its row of w) */
struct term { float v; int row; };

static void layer(int hid, const float *w, const float *b, const struct term *in, const int *count, int most, float *out)
{
    for (int o = 0; o < hid; o += BLOCK)            /* a block's weights over all frames: they stay in the cache */
        for (int t = 0; t < T; t++) {
            const struct term *q = in + (size_t)t * (size_t)most; v4 a[4], r[4];
            memcpy(a, b + o, sizeof a);
            for (int i = 0; i < count[t]; i++) {
                v4 v = { q[i].v, q[i].v, q[i].v, q[i].v };
                memcpy(r, w + (size_t)q[i].row * (size_t)hid + o, sizeof r);
                a[0] += v * r[0]; a[1] += v * r[1]; a[2] += v * r[2]; a[3] += v * r[3];
            }
            float *y = out + t * hid + o; memcpy(y, a, sizeof a);
            for (int i = 0; i < BLOCK; i++) if (y[i] < 0) y[i] = 0;
        }
}

long wordend_at(const struct wordend *e, const int16_t *pcm, size_t n)
{
    enum { N = T - (FIRST - F0), SKIP = FIRST - F0 };
    if (n != WINDOW) return -1;
    int H = e->hid, most = WIDE * H > NIN ? WIDE * H : NIN, count[T];
    float (*x)[NIN] = calloc(T, sizeof *x), *h = malloc(sizeof(float) * (size_t)(T * H)), *a = malloc(sizeof(float) * (size_t)(T * H));
    struct term *in = malloc(sizeof *in * (size_t)(T * most)); long answer = -1;
    if (!x || !h || !a || !in) goto out;
    picture(e, pcm, x);
    for (int t = 0; t < T; t++) {                   /* the bumps only where an answer may be, as it was taught */
        float q = (float)(t + F0 - PRYON);
        for (int k = 0; k < NPOS && t >= SKIP; k++) { float d = (q - (float)(8 * k - 40)) / 8; x[t][NMEL + k] = expf(-d * d / 2); }
        x[t][NMEL + NPOS] = q / 50;
        for (int i = 0; i < NIN; i++) in[t * most + i] = (struct term){ x[t][i], i };
        count[t] = NIN;
    }
    layer(H, e->in_w, e->in_b, in, count, most, h);
    for (int l = 0; l < e->layers; l++) {
        for (int t = 0; t < T; t++) {               /* half of the units are 0: only the others are multiplied */
            struct term *q = in + t * most; int c = 0;
            for (int k = 0; k < WIDE; k++) {
                int s = t + (k - WIDE / 2) * e->dil[l];
                if (s >= 0 && s < T) for (int i = 0; i < H; i++) { float v = h[s * H + i]; q[c] = (struct term){ v, k * H + i }; c += v != 0; }
            }
            count[t] = c;
        }
        layer(H, e->w[l], e->b[l], in, count, most, a);
        for (int i = 0; i < T * H; i++) h[i] += a[i];
    }
    double p[N], m[N], top = -INFINITY, sum = 0, best = 0;
    for (int t = 0; t < N; t++) {
        double s = 0;
        for (int i = 0; i < H; i++) s += h[(SKIP + t) * H + i] * e->out[i];
        p[t] = s; if (s > top) top = s;
    }
    for (int t = 0; t < N; t++) sum += p[t] = exp(p[t] - top);
    for (int t = 0; t < N; t++) {
        m[t] = 0;
        for (int i = t - AROUND; i <= t + AROUND; i++) if (i >= 0 && i < N) m[t] += p[i] / sum;
        if (m[t] > best) best = m[t];
    }
    int k = 0;                                      /* the middle one of those as good as the best (a plateau in a pause) */
    for (int t = 0; t < N; t++) k += m[t] >= best - 1e-3;
    for (int t = 0, i = 0; t < N; t++) if (m[t] >= best - 1e-3 && i++ == k / 2) { int pos = t + SHIFT; if (pos >= N) pos = N - 1; answer = (long)(FIRST + pos) * HOP; break; }
out:
    free(x); free(h); free(a); free(in);
    return answer;
}
