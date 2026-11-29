/* Shared test/bench helpers: IEEE half<->float, Q8_0 quantization, deterministic fill. */
#ifndef JAM_REF_H
#define JAM_REF_H

#include <float.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include "jam.h"

/* ISA ladder benched/tested, in order - shared by jam_bench.c and jam_test.c so adding a tier is one edit.
 * Levels the hardware lacks are auto-skipped (jam_context_isa != the requested cap). */
__attribute__((unused)) static const int32_t jam_isa_levels[] = {
    JAM_ISA_GENERIC, JAM_ISA_SSE3, JAM_ISA_SSSE3, JAM_ISA_AVX2, JAM_ISA_AVX_VNNI, JAM_ISA_AVX512, JAM_ISA_AVX512_VNNI,
    JAM_ISA_NEON, JAM_ISA_DOTPROD, JAM_ISA_I8MM, JAM_ISA_METAL };
#define JAM_ISA_LEVELS_N (sizeof jam_isa_levels / sizeof *jam_isa_levels)

typedef struct { uint16_t d; int8_t qs[32]; } jam_ref_blk;   /* == GGML block_q8_0 (34 bytes) */

static inline uint16_t jam_ref_f2h(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  e    = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m    = x & 0x7FFFFFu;
    if (e <= 0)  return (uint16_t) sign;                       /* flush tiny to zero (scale only) */
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t) e << 10) | (m >> 13));
}

/* Round-to-nearest-even f32->f16, matching hardware conversions (Metal, FCVT). jam_ref_f2h above
 * truncates; a truncated half reference carries a BIAS that accumulates linearly over a dot, so
 * references for half-staged kernels must use this one. */
static inline uint16_t jam_ref_f2h_rtn(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  e    = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m    = x & 0x7FFFFFu;
    if (e <= 0)  return (uint16_t) sign;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    m += 0xFFFu + ((m >> 13) & 1u);                            /* round half to even */
    if (m & 0x800000u) { m = 0; if (++e >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t) e << 10) | (m >> 13));
}

static inline float jam_ref_h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, f;
    if (e == 0) { if (!m) f = sign; else { e = 113; while (!(m & 0x400u)) { m <<= 1; --e; } m &= 0x3FFu; f = sign | (e << 23) | (m << 13); } }
    else if (e == 0x1Fu) f = sign | 0x7F800000u | (m << 13);
    else f = sign | ((e - 15 + 127) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}

/* Quantize a [rows×k] f32 matrix to contiguous Q8_0 blocks (malloc'd; caller frees). */
static inline jam_ref_blk* jam_ref_quant_q8_0(const float* X, int rows, int k) {
    int nb = k / 32;
    jam_ref_blk* o = (jam_ref_blk*) malloc((size_t) rows * nb * sizeof(jam_ref_blk));
    for (int i = 0; i < rows; ++i) for (int b = 0; b < nb; ++b) {
        const float* x = X + (size_t) i * k + b * 32;
        float amax = 0; for (int e = 0; e < 32; ++e) { float a = fabsf(x[e]); if (a > amax) amax = a; }
        if (amax < (128.0f / FLT_MAX)) amax = 0.0f;
        float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
        jam_ref_blk* p = &o[(size_t) i * nb + b]; p->d = jam_ref_f2h(d);
        for (int e = 0; e < 32; ++e) { int v = (int) lrintf(x[e] * id); if (v > 127) v = 127; else if (v < -128) v = -128; p->qs[e] = (int8_t) v; }
    }
    return o;
}

/* Deterministic, reproducible fill in roughly [-1, 1]. */
static inline void jam_ref_fill(float* X, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; ++i)
        X[i] = (float)((double)(((unsigned)(i * 2654435761u) + seed) % 2003u) / 1000.0) - 1.0f;
}

/* ---- MXFP4 (OCP microscaling FP4): block = { e8m0 scale; 32 FP4 nibbles } = 17 bytes ---- */
typedef struct { uint8_t e; uint8_t qs[16]; } jam_ref_mxfp4_blk;
static const float jam_ref_mxfp4_mag[8] = { 0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f };

static inline float jam_ref_mxfp4_dhalf(uint8_t e) {   /* matches jam_mxfp4_dhalf: 0.5·2^(e-127) */
    uint32_t bits = e < 2 ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
    float s; memcpy(&s, &bits, 4); return s;
}
static inline float jam_ref_mxfp4_decode(uint8_t nib, float dhalf) {   /* code -> value×2 -> ×dhalf */
    static const int8_t kv[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
    return dhalf * (float) kv[nib & 0x0F];
}
static inline uint8_t jam_ref_fp4_code(float q) {      /* nearest E2M1 code */
    int sgn = q < 0; float a = fabsf(q); int best = 0; float bd = 1e30f;
    for (int i = 0; i < 8; ++i) { float d = fabsf(a - jam_ref_mxfp4_mag[i]); if (d < bd) { bd = d; best = i; } }
    return (uint8_t)(sgn ? (best | 8) : best);
}
static inline jam_ref_mxfp4_blk* jam_ref_quant_mxfp4(const float* X, int rows, int k) {
    int nb = k / 32;
    jam_ref_mxfp4_blk* o = (jam_ref_mxfp4_blk*) calloc((size_t) rows * nb, sizeof(jam_ref_mxfp4_blk));
    for (int i = 0; i < rows; ++i) for (int b = 0; b < nb; ++b) {
        const float* x = X + (size_t) i * k + b * 32;
        float amax = 0; for (int e = 0; e < 32; ++e) { float a = fabsf(x[e]); if (a > amax) amax = a; }
        jam_ref_mxfp4_blk* p = &o[(size_t) i * nb + b];
        if (amax == 0) { p->e = 127; for (int t = 0; t < 16; ++t) p->qs[t] = 0; continue; }
        int sexp = (int) floorf(log2f(amax)) - 2;   /* E2M1 emax = 2 (OCP) */
        int e = sexp + 127; if (e < 1) e = 1; if (e > 254) e = 254; p->e = (uint8_t) e;
        float scale = exp2f((float)(e - 127));
        for (int t = 0; t < 16; ++t)
            p->qs[t] = (uint8_t)(jam_ref_fp4_code(x[t]/scale) | (jam_ref_fp4_code(x[t+16]/scale) << 4));
    }
    return o;
}

/* ---- Q1_0 (1-bit sign) - GGML block_q1_0 { fp16 d; uint8_t qs[16] } = 18 bytes, 128 elems.
 * Mirrors quantize_row_q1_0_ref: d = mean(|x|), bit = x >= 0 (LSB-first). */
typedef struct { uint16_t d; uint8_t qs[16]; } jam_ref_q1_0_blk;

static inline void* jam_ref_quant_q1_0(const float* X, int rows, int k) {
    int nblk = k / 128;
    jam_ref_q1_0_blk* o = (jam_ref_q1_0_blk*) malloc((size_t) rows * nblk * sizeof(jam_ref_q1_0_blk));
    for (int i = 0; i < rows; ++i) for (int bb = 0; bb < nblk; ++bb) {
        jam_ref_q1_0_blk* p = &o[(size_t) i * nblk + bb];
        const float* x = X + (size_t) i * k + (size_t) bb * 128;
        float sum_abs = 0.0f;
        for (int j = 0; j < 128; ++j) sum_abs += fabsf(x[j]);
        p->d = jam_ref_f2h(sum_abs / 128.0f);
        for (int b = 0; b < 16; ++b) p->qs[b] = 0;
        for (int j = 0; j < 128; ++j) if (x[j] >= 0.0f) p->qs[j / 8] |= (uint8_t)(1u << (j % 8));
    }
    return o;
}

/* ---- the low-bit codes formats: Q2_0 (64-elem, 18 B), PQ2_0 (128-elem, 34 B), PTQ1_0 (128-elem, 28 B).
 * Q2_0/PQ2_0 mirror quantize_row_q2_0_ref with d = amax / 2 instead of amax, so every code 0..3
 * (-1..+2) occurs. PTQ1_0 and the PTQ1_0 decode below are the PrismML fork's quantize_row_ptq1_0_ref
 * and dequantize_row_ptq1_0, ported line for line. */
static inline void* jam_ref_quant_q2(const float* X, int rows, int k, int qk) {
    int nblk = k / qk, bytes = 2 + qk / 4;
    uint8_t* o = (uint8_t*) calloc((size_t) rows * nblk, (size_t) bytes);
    for (int i = 0; i < rows; ++i) for (int bb = 0; bb < nblk; ++bb) {
        uint8_t* p = o + ((size_t) i * nblk + bb) * bytes;
        const float* x = X + (size_t) i * k + (size_t) bb * qk;
        float amax = 0.0f;
        for (int j = 0; j < qk; ++j) if (fabsf(x[j]) > amax) amax = fabsf(x[j]);
        float d = amax / 2.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        uint16_t h = jam_ref_f2h(d); memcpy(p, &h, 2);
        for (int j = 0; j < qk; ++j) {
            int q = (int) roundf(x[j] * id) + 1;
            q = q < 0 ? 0 : q > 3 ? 3 : q;
            p[2 + j / 4] |= (uint8_t) (q << 2 * (j % 4));
        }
    }
    return o;
}

static const size_t jam_ref_ptq1_0_stages[3] = { 32, 16, 8 };

static inline void* jam_ref_quant_ptq1_0(const float* X, int rows, int k) {
    int nb = k / 128;
    uint8_t* o = (uint8_t*) calloc((size_t) rows * nb, 28);
    for (int i = 0; i < rows; ++i) {
        const float* x = X + (size_t) i * k;
        for (int b = 0; b < nb; ++b) {
            uint8_t* qs = o + ((size_t) i * nb + b) * 28; uint8_t* qh = qs + 24;
            float amax = 0.0f;
            for (int j = 0; j < 128; j++) amax = fmaxf(amax, fabsf(x[j]));
            const float d = amax, id = d ? 1.0f / d : 0.0f;
            uint16_t h = jam_ref_f2h(d); memcpy(qs + 26, &h, 2);
            size_t j = 0;
            for (size_t s = 0; s < 3; ++s) {
                const size_t c = jam_ref_ptq1_0_stages[s];
                for (; j + c <= 24; j += c) {
                    for (size_t m = 0; m < c; ++m) {
                        uint8_t q = 0;
                        for (size_t n = 0; n < 5; ++n) { int xi = (int) lroundf(x[m + n * c] * id) + 1; q *= 3; q += xi; }
                        q = ((uint16_t) q * 256 + (243 - 1)) / 243;
                        qs[j + m] = q;
                    }
                    x += 5 * c;
                }
            }
            for (size_t hh = 0; hh < 2; ++hh) {
                uint8_t q = 0;
                for (size_t m = 0; m < 4; ++m) { int xi = (int) lroundf(x[hh + m * 2] * id) + 1; q *= 3; q += xi; }
                q *= 3;
                q = ((uint16_t) q * 256 + (243 - 1)) / 243;
                qh[hh] = q;
            }
            x += 8;
        }
    }
    return o;
}

/* One block's 128 PTQ1_0 codes (trit - 1), as dequantize_row_ptq1_0 walks them. */
static inline void jam_ref_ptq1_0_codes(const uint8_t* blk, int* out) {
    const uint8_t pow3[6] = { 1, 3, 9, 27, 81, 243 };
    size_t j = 0;
    for (size_t s = 0; s < 3; ++s) {
        const size_t c = jam_ref_ptq1_0_stages[s];
        for (; j + c <= 24; j += c)
            for (size_t n = 0; n < 5; ++n)
                for (size_t m = 0; m < c; ++m) { uint8_t q = blk[j + m] * pow3[n]; *out++ = (((uint16_t) q * 3) >> 8) - 1; }
    }
    for (size_t n = 0; n < 4; ++n)
        for (size_t hh = 0; hh < 2; ++hh) { uint8_t q = blk[24 + hh] * pow3[n]; *out++ = (((uint16_t) q * 3) >> 8) - 1; }
}

/* ---- NVFP4 (NVIDIA FP4) - GGUF block_nvfp4 { uint8_t d[4] (UE4M3 per-16); uint8_t qs[32] } = 36 bytes,
 * 64 elements. value = kvalues_mxfp4[nibble] · ue4m3(d[s]); no global scale. Mirrors ggml's quant/dequant. */
typedef struct { uint8_t d[4]; uint8_t qs[32]; } jam_ref_nvfp4_blk;
static inline float jam_ref_ue4m3_to_float(uint8_t x) {   /* matches ggml_ue4m3_to_fp32 (bit 7 ignored) */
    x &= 0x7F;
    if (x == 0 || x == 0x7F) return 0.0f;
    int e = (x >> 3) & 0xF, m = x & 0x7;
    return 0.5f * (e ? ldexpf(1.0f + (float) m / 8.0f, e - 7) : ldexpf((float) m, -9));
}
static inline uint8_t jam_ref_fp32_to_ue4m3(float v) {    /* nearest UE4M3 code (scales are >= 0) */
    uint8_t best = 0; float bd = 1e30f;
    for (int c = 0; c < 127; ++c) {                       /* skip 0x7F (== 0) */
        float d = fabsf(v - jam_ref_ue4m3_to_float((uint8_t) c));
        if (d < bd) { bd = d; best = (uint8_t) c; }
    }
    return best;
}
static inline uint8_t jam_ref_best_mxfp4(float x, float d) {   /* argmin |kvalues[i]·d - x| (== ggml) */
    static const int8_t kv[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
    int best = 0; float bd = fabsf(kv[0] * d - x);
    for (int i = 1; i < 16; ++i) { float e = fabsf(kv[i] * d - x); if (e < bd) { bd = e; best = i; } }
    return (uint8_t) best;
}
/* Quantize [rows×k] to GGUF NVFP4 blocks (mirrors quantize_row_nvfp4_ref). Caller frees the returned buffer. */
static inline void* jam_ref_quant_nvfp4(const float* X, int rows, int k) {
    int nblk = k / 64;
    jam_ref_nvfp4_blk* o = (jam_ref_nvfp4_blk*) malloc((size_t) rows * nblk * sizeof(jam_ref_nvfp4_blk));
    for (int i = 0; i < rows; ++i) for (int bb = 0; bb < nblk; ++bb) {
        jam_ref_nvfp4_blk* p = &o[(size_t) i * nblk + bb];
        for (int s = 0; s < 4; ++s) {                     /* 4 sub-blocks of 16 */
            const float* xb = X + (size_t) i * k + bb * 64 + s * 16;
            float amax = 0; for (int e = 0; e < 16; ++e) { float a = fabsf(xb[e]); if (a > amax) amax = a; }
            uint8_t ue = jam_ref_fp32_to_ue4m3(amax / 6.0f);
            p->d[s] = ue;
            float d = jam_ref_ue4m3_to_float(ue); if (d <= 0) d = 1e-30f;
            for (int j = 0; j < 8; ++j) {
                uint8_t x0 = jam_ref_best_mxfp4(xb[j],     d);    /* low  -> elem j     */
                uint8_t x1 = jam_ref_best_mxfp4(xb[8 + j], d);    /* high -> elem j + 8 */
                p->qs[s * 8 + j] = (uint8_t) (x0 | (x1 << 4));
            }
        }
    }
    return o;
}

/* ---- Q4_K: build random VALID super-blocks [rows×k] + the matching dequantized f32 weight (reference).
 * Block = { d(f16) dmin(f16) scales[12] qs[128] } = 144 bytes; value = d·sc·nibble - dmin·min. ---- */
/* wdq = full dequant (scale·nibble - min); wmin = just the `min` term per element (applied with EXACT
 * activation in the VNNI kernel, so the test must split it out). wscale = wdq + wmin. */
static inline uint8_t* jam_ref_make_q4k(int rows, int k, unsigned seed, float* wdq, float* wmin) {
    int sblocks = k / 256;
    uint8_t* W = (uint8_t*) malloc((size_t) rows * sblocks * 144);
    uint32_t st = seed * 2654435761u + 1u;
    #define JAM_RND() (st = st * 1664525u + 1013904223u, (st >> 16))
    for (int i = 0; i < rows; i++) {
        uint8_t* w = W + (size_t) i * sblocks * 144;
        float* dq = wdq + (size_t) i * k;
        float* mq = wmin + (size_t) i * k;
        for (int B = 0; B < sblocks; B++, w += 144, dq += 256, mq += 256) {
            float d = 0.01f + (JAM_RND() % 100) / 2000.0f, dmin = (JAM_RND() % 100) / 4000.0f;
            *(uint16_t*) w = jam_ref_f2h(d); *(uint16_t*)(w + 2) = jam_ref_f2h(dmin);
            d = jam_ref_h2f(jam_ref_f2h(d)); dmin = jam_ref_h2f(jam_ref_f2h(dmin));   /* fp16 round-trip */
            uint8_t sc[8], mn[8];
            for (int t = 0; t < 8; t++) { sc[t] = JAM_RND() % 64; mn[t] = JAM_RND() % 64; }
            uint8_t* b = w + 4;
            for (int j = 0; j < 4; j++) {
                b[j]     = (uint8_t)((sc[j] & 63)    | ((sc[j + 4] >> 4) << 6));
                b[j + 4] = (uint8_t)((mn[j] & 63)    | ((mn[j + 4] >> 4) << 6));
                b[j + 8] = (uint8_t)((sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4));
            }
            uint8_t* q = w + 16;
            for (int t = 0; t < 128; t++) q[t] = (uint8_t) JAM_RND();
            for (int g = 0; g < 4; g++) {
                float dl = d*sc[g*2], ml = dmin*mn[g*2], dh = d*sc[g*2+1], mh = dmin*mn[g*2+1];
                for (int e = 0; e < 32; e++) {
                    dq[g*64+e]    = dl * (q[g*32+e] & 0xF) - ml;  mq[g*64+e]    = ml;
                    dq[g*64+32+e] = dh * (q[g*32+e] >> 4) - mh;   mq[g*64+32+e] = mh;
                }
            }
        }
    }
    #undef JAM_RND
    return W;
}

/* Q6_K: ql[128] qh[64] scales[16](s8) d(f16) = 210B; value = d·scale·(qv-32). wmin = 32·d·scale. */
static inline uint8_t* jam_ref_make_q6k(int rows, int k, unsigned seed, float* wdq, float* wmin) {
    int sblocks = k / 256;
    uint8_t* W = (uint8_t*) malloc((size_t) rows * sblocks * 210);
    uint32_t st = seed * 2654435761u + 1u;
    #define JAM_RND() (st = st * 1664525u + 1013904223u, (st >> 16))
    for (int i = 0; i < rows; i++) {
        uint8_t* w = W + (size_t) i * sblocks * 210;
        float* dq = wdq + (size_t) i * k; float* mq = wmin + (size_t) i * k;
        for (int B = 0; B < sblocks; B++, w += 210, dq += 256, mq += 256) {
            uint8_t* ql = w; uint8_t* qh = w + 128; int8_t* sc = (int8_t*)(w + 192);
            for (int t = 0; t < 128; t++) ql[t] = (uint8_t) JAM_RND();
            for (int t = 0; t < 64;  t++) qh[t] = (uint8_t) JAM_RND();
            for (int t = 0; t < 16;  t++) sc[t] = (int8_t)((int)(JAM_RND() % 127) - 63);   /* signed -63..63 */
            float d = 0.01f + (JAM_RND() % 100) / 2000.0f;
            *(uint16_t*)(w + 208) = jam_ref_f2h(d); d = jam_ref_h2f(jam_ref_f2h(d));
            for (int h = 0; h < 2; h++) {
                uint8_t* qlb = ql + h*64; uint8_t* qhb = qh + h*32;
                for (int j = 0; j < 4; j++) for (int l = 0; l < 32; l++) {
                    int qv;
                    switch (j) { case 0: qv=qlb[l]&0xF; break; case 1: qv=qlb[32+l]&0xF; break;
                                 case 2: qv=qlb[l]>>4; break; default: qv=qlb[32+l]>>4; break; }
                    qv |= ((qhb[l] >> (2*j)) & 3) << 4;
                    float ws = d * sc[h*8 + j*2 + l/16];
                    int idx = h*128 + j*32 + l;
                    dq[idx] = ws * (qv - 32); mq[idx] = ws * 32.0f;
                }
            }
        }
    }
    #undef JAM_RND
    return W;
}

/* Q5_K: d dmin scales[12] qh[32] qs[128] = 176B; 5-bit q = qs nibble | (qh bit<<4); value = d·sc·q5 - dmin·min. */
static inline uint8_t* jam_ref_make_q5k(int rows, int k, unsigned seed, float* wdq, float* wmin) {
    int sblocks = k / 256;
    uint8_t* W = (uint8_t*) malloc((size_t) rows * sblocks * 176);
    uint32_t st = seed * 2654435761u + 1u;
    #define JAM_RND() (st = st * 1664525u + 1013904223u, (st >> 16))
    for (int i = 0; i < rows; i++) {
        uint8_t* w = W + (size_t) i * sblocks * 176;
        float* dq = wdq + (size_t) i * k; float* mq = wmin + (size_t) i * k;
        for (int B = 0; B < sblocks; B++, w += 176, dq += 256, mq += 256) {
            float d = 0.01f + (JAM_RND() % 100) / 2000.0f, dmin = (JAM_RND() % 100) / 4000.0f;
            *(uint16_t*) w = jam_ref_f2h(d); *(uint16_t*)(w + 2) = jam_ref_f2h(dmin);
            d = jam_ref_h2f(jam_ref_f2h(d)); dmin = jam_ref_h2f(jam_ref_f2h(dmin));
            uint8_t sc[8], mn[8];
            for (int t = 0; t < 8; t++) { sc[t] = JAM_RND() % 64; mn[t] = JAM_RND() % 64; }
            uint8_t* b = w + 4;
            for (int j = 0; j < 4; j++) {
                b[j]     = (uint8_t)((sc[j] & 63)    | ((sc[j + 4] >> 4) << 6));
                b[j + 4] = (uint8_t)((mn[j] & 63)    | ((mn[j + 4] >> 4) << 6));
                b[j + 8] = (uint8_t)((sc[j + 4] & 0xF) | ((mn[j + 4] & 0xF) << 4));
            }
            uint8_t* qh = w + 16; uint8_t* qs = w + 48;
            for (int t = 0; t < 32;  t++) qh[t] = (uint8_t) JAM_RND();
            for (int t = 0; t < 128; t++) qs[t] = (uint8_t) JAM_RND();
            for (int g = 0; g < 4; g++) {
                float dl=d*sc[g*2], ml=dmin*mn[g*2], dh=d*sc[g*2+1], mh=dmin*mn[g*2+1];
                for (int e = 0; e < 32; e++) {
                    int qlo = (qs[g*32+e] & 0xF) | (((qh[e] >> (2*g))   & 1) << 4);
                    int qhi = (qs[g*32+e] >> 4)  | (((qh[e] >> (2*g+1)) & 1) << 4);
                    dq[g*64+e]    = dl*qlo - ml; mq[g*64+e]    = ml;
                    dq[g*64+32+e] = dh*qhi - mh; mq[g*64+32+e] = mh;
                }
            }
        }
    }
    #undef JAM_RND
    return W;
}

/* ---- reference packers for the jam.h JAM_PACK_ABI 1 layouts (per-4-row-group; the Java loader
 * is the production packer - these exist so the C tests can exercise the packed kernels, and they
 * are the layout's executable spec). src = canonical blocks, rows dense (row stride k). ---- */

static inline size_t jam_ref_pack_group_bytes(int dt, int k) {
    size_t nb = (size_t) k / 32, sb = (size_t) k / 256;
    switch (dt) {
        case JAM_Q4_0: return nb * 80;
        case JAM_MXFP4: return nb * 68;
        case JAM_Q4_K: return nb * 72 + sb * 32;
        case JAM_Q5_K: return nb * 136 + sb * 32;
        case JAM_Q6_K: return nb * 136 + sb * 16;
        default: return 0;
    }
}

/* get_scale_min_k4: the 8 6-bit (scale,min) pairs of a Q4_K/Q5_K super-block. */
static inline void jam_ref_scales_mins(const uint8_t* q, uint8_t* sc, uint8_t* mn) {
    for (int t = 0; t < 4; t++) {
        sc[t] = q[t] & 63; mn[t] = q[t + 4] & 63;
        sc[t + 4] = (uint8_t) ((q[t + 8] & 0xF) | ((q[t] >> 6) << 4));
        mn[t + 4] = (uint8_t) ((q[t + 8] >> 4) | ((q[t + 4] >> 6) << 4));
    }
}

static inline void jam_ref_pack(int dt, uint8_t* dst, const uint8_t* src, int m, int k) {
    const int nb = k / 32, sb = k / 256;
    const size_t GB = jam_ref_pack_group_bytes(dt, k);
    for (int g = 0; g < m / 4; g++, dst += GB)
        for (int r = 0; r < 4; r++) {
            const int row = g * 4 + r;
            if (dt == JAM_MXFP4) {
                const uint8_t* w = src + (size_t) row * nb * 17;
                for (int b = 0; b < nb; b++) {
                    uint8_t* d = dst + (size_t) b * 68;
                    d[r] = w[(size_t) b * 17];
                    for (int c = 0; c < 4; c++)
                        memcpy(d + 4 + (size_t) c * 16 + (size_t) r * 4,
                               w + (size_t) b * 17 + 1 + c * 4, 4);
                }
            } else if (dt == JAM_Q4_0) {
                const uint8_t* w = src + (size_t) row * nb * 18;
                float* S = (float*) (dst + (size_t) nb * 64);
                for (int b = 0; b < nb; b++) {
                    memcpy(dst + (size_t) b * 64 + (size_t) r * 16, w + (size_t) b * 18 + 2, 16);
                    uint16_t h; memcpy(&h, w + (size_t) b * 18, 2);
                    S[(size_t) b * 4 + r] = jam_ref_h2f(h);
                }
            } else if (dt == JAM_Q6_K) {
                int8_t* P = (int8_t*) dst;
                int8_t* SC = P + (size_t) nb * 128;
                float*  D  = (float*) (SC + (size_t) nb * 8);
                for (int B = 0; B < sb; B++) {
                    const uint8_t* w = src + ((size_t) row * sb + B) * 210;
                    const uint8_t* ql = w; const uint8_t* qh = w + 128;
                    const int8_t* sc = (const int8_t*) (w + 192);
                    uint16_t h; memcpy(&h, w + 208, 2);
                    D[(size_t) B * 4 + r] = jam_ref_h2f(h);
                    for (int hh = 0; hh < 2; hh++)
                        for (int gg = 0; gg < 4; gg++) {
                            int blk = B * 8 + hh * 4 + gg;
                            const uint8_t* qlb = ql + hh * 64 + (gg & 1) * 32;
                            const uint8_t* qhb = qh + hh * 32;
                            int8_t* d = P + (size_t) blk * 128 + (size_t) r * 32;
                            for (int j = 0; j < 32; j++) {
                                int lo = (gg < 2) ? (qlb[j] & 0xF) : (qlb[j] >> 4);
                                d[j] = (int8_t) ((lo | (((qhb[j] >> (2 * gg)) & 3) << 4)) - 32);
                            }
                            SC[(size_t) blk * 8 + r]     = sc[hh * 8 + gg * 2];
                            SC[(size_t) blk * 8 + 4 + r] = sc[hh * 8 + gg * 2 + 1];
                        }
                }
            } else {                                             /* Q4_K / Q5_K */
                const int q5 = dt == JAM_Q5_K, pb = q5 ? 128 : 64, bytes = q5 ? 176 : 144;
                uint8_t* P = dst;
                uint8_t* SM = P + (size_t) nb * pb;
                float*   DD = (float*) (SM + (size_t) nb * 8);
                for (int B = 0; B < sb; B++) {
                    const uint8_t* w = src + ((size_t) row * sb + B) * bytes;
                    uint16_t hd, hm; memcpy(&hd, w, 2); memcpy(&hm, w + 2, 2);
                    DD[(size_t) B * 8 + r]     = jam_ref_h2f(hd);
                    DD[(size_t) B * 8 + 4 + r] = jam_ref_h2f(hm);
                    uint8_t sc[8], mn[8];
                    jam_ref_scales_mins(w + 4, sc, mn);
                    const uint8_t* qh = w + 16;
                    const uint8_t* qs = w + (q5 ? 48 : 16);
                    for (int gg = 0; gg < 4; gg++) {
                        int bl = B * 8 + 2 * gg, bh = bl + 1;
                        if (q5) {
                            int8_t* dl = (int8_t*) P + (size_t) bl * 128 + (size_t) r * 32;
                            int8_t* dh = (int8_t*) P + (size_t) bh * 128 + (size_t) r * 32;
                            for (int j = 0; j < 32; j++) {
                                dl[j] = (int8_t) ((qs[gg*32+j] & 0xF) | (((qh[j] >> (2*gg))     & 1) << 4));
                                dh[j] = (int8_t) ((qs[gg*32+j] >> 4)  | (((qh[j] >> (2*gg + 1)) & 1) << 4));
                            }
                        } else {
                            uint8_t* dl = P + (size_t) bl * 64 + (size_t) r * 16;
                            uint8_t* dh = P + (size_t) bh * 64 + (size_t) r * 16;
                            for (int j = 0; j < 16; j++) {   /* elem e low nibble, e+16 high */
                                uint8_t alo = qs[gg*32 + j], ahi = qs[gg*32 + 16 + j];
                                dl[j] = (uint8_t) ((alo & 0xF) | ((ahi & 0xF) << 4));
                                dh[j] = (uint8_t) ((alo >> 4) | ((ahi >> 4) << 4));
                            }
                        }
                        SM[(size_t) bl * 8 + r]     = sc[2*gg];
                        SM[(size_t) bl * 8 + 4 + r] = mn[2*gg];
                        SM[(size_t) bh * 8 + r]     = sc[2*gg + 1];
                        SM[(size_t) bh * 8 + 4 + r] = mn[2*gg + 1];
                    }
                }
            }
        }
}

/* Q4_0: { fp16 d; nibble qs[16] } = 18B; value = d·(nibble-8), no min (wmin=0). Builder signature
 * matches the K-quant suite (wdq + wmin) so it reuses suite_kquant. */
static inline uint8_t* jam_ref_make_q4_0(int rows, int k, unsigned seed, float* wdq, float* wmin) {
    int nb = k / 32;
    uint8_t* W = (uint8_t*) malloc((size_t) rows * nb * 18);
    uint32_t st = seed * 2654435761u + 1u;
    #define JAM_RND() (st = st * 1664525u + 1013904223u, (st >> 16))
    for (int i = 0; i < rows; i++)
        for (int b = 0; b < nb; b++) {
            float d = 0.02f + (JAM_RND() % 100) / 1000.0f;
            uint8_t* w = W + (size_t)(i * nb + b) * 18;
            *(uint16_t*) w = jam_ref_f2h(d); float dd = jam_ref_h2f(jam_ref_f2h(d));
            uint8_t* qs = w + 2;
            float* dq = wdq + (size_t) i * k + b * 32; float* mq = wmin + (size_t) i * k + b * 32;
            for (int e = 0; e < 16; e++) {
                int lo = JAM_RND() & 0xF, hi = JAM_RND() & 0xF;
                qs[e] = (uint8_t)(lo | (hi << 4));
                /* wmin = 8·d: the -8 offset (repack corrects it exactly; wscale = wmin+wdq = d·nibble) */
                dq[e]    = dd * (lo - 8); mq[e]    = 8.f * dd;
                dq[e+16] = dd * (hi - 8); mq[e+16] = 8.f * dd;
            }
        }
    #undef JAM_RND
    return W;
}

/* Q5_0: { fp16 d; u32 qh; nibble qs[16] } = 22B; value = d·(q-16), q = nibble | (bit of qh) << 4, bit j
 * for element j and bit j+16 for element j+16. No min (wmin=0), so the "requant, exact min" reference is
 * the plain requant one; suite_kquant's builder signature is kept for reuse. */
static inline uint8_t* jam_ref_make_q5_0(int rows, int k, unsigned seed, float* wdq, float* wmin) {
    int nb = k / 32;
    uint8_t* W = (uint8_t*) malloc((size_t) rows * nb * 22);
    uint32_t st = seed * 2654435761u + 1u;
    #define JAM_RND() (st = st * 1664525u + 1013904223u, (st >> 16))
    for (int i = 0; i < rows; i++)
        for (int b = 0; b < nb; b++) {
            float d = 0.02f + (JAM_RND() % 100) / 1000.0f;
            uint8_t* w = W + (size_t)(i * nb + b) * 22;
            *(uint16_t*) w = jam_ref_f2h(d); float dd = jam_ref_h2f(jam_ref_f2h(d));
            uint32_t qh = 0;
            uint8_t* qs = w + 6;
            float* dq = wdq + (size_t) i * k + b * 32; float* mq = wmin + (size_t) i * k + b * 32;
            for (int e = 0; e < 16; e++) {
                int lo = JAM_RND() & 0x1F, hi = JAM_RND() & 0x1F;
                qs[e] = (uint8_t)((lo & 0xF) | ((hi & 0xF) << 4));
                qh |= (uint32_t)(lo >> 4) << e; qh |= (uint32_t)(hi >> 4) << (e + 16);
                dq[e]    = dd * (lo - 16); mq[e]    = 0.f;
                dq[e+16] = dd * (hi - 16); mq[e+16] = 0.f;
            }
            memcpy(w + 2, &qh, 4);
        }
    #undef JAM_RND
    return W;
}

#endif /* JAM_REF_H */
