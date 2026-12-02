/* The ARM 8x4 prefill band for Q8_0 weights (n >= JAM_VNNI_MIN_SEQ columns), tuned on Cortex-A76 (Raspberry
 * Pi 5) and also the faster one on Apple M3. Same contract as jam_band4_neon.inc: workers claim row tiles
 * from the job's counter, repack their tile into scratch, then stream the activation columns past it.
 *
 * Why it beats the 4x4 band (one A76 core, L1-hot: 21.3 vs 13.7 int8 MACs per cycle, 67% vs 43% of SDOT
 * peak; the SDOT-only loop reaches 97%):
 *  - lane = COLUMN, not k: the requant interleaves 4 columns 4 bytes at a time, the weight repack does the
 *    same for 4 rows, so one 16-byte chunk of each side feeds a vdotq_laneq per column. A k-step loads 2
 *    weight chunks (8 rows) and 1 activation chunk (4 columns) for 8 SDOTs.
 *  - 8 rows x 4 columns = 8 int32 accumulators + 8 float ones, 22 of the 32 registers: no spill.
 *  - no SCVTF or FCVTNS anywhere: a Q-form convert issues on one A76 pipe for 2 cycles (measured 2.2
 *    each). An int in (-2^22, 2^22) and the float 1.5 * 2^23 + int have the same low bits, so:
 *      int -> float: a block's accumulators START at the bits of 1.5 * 2^23 (JAM_B8_MAGIC); read as
 *        floats after the block, one FSUB leaves float(dot) exactly (|dot| <= 32 * 128 * 127 < 2^22);
 *      float -> int8: FADD 1.5 * 2^23 rounds to nearest even (the sum's ulp is 1), and the code is the
 *        low byte of its bits.
 *    Both give the convert's value, so the results are the 4x4 band's bit for bit.
 *
 * ponytail: the plain structure. Blocking k or the columns, prefetching any stream by hand and requantizing
 * on demand inside the band each measured within 1% or slower at 4 threads; what is left over the kernel
 * there (8-15%) is the first read of the floats and of the weights from DRAM. */
#include <stdatomic.h>
#define JAM_B8_MAGIC 0x4B400000   /* the bits of 1.5 * 2^23 */
#define JAM_B8_BIAS  12582912.0f  /* 1.5 * 2^23 */

/* The rows of a tile: about 128 KB of repacked codes, 8 to 32 rows. A tile must stay in the core's L2 while
 * the columns stream past it (A76, 512 KB L2, k = 4608: 16-32 rows 146-150 GMAC/s, 48-64 rows 127, 96
 * rows 68), and 32 rows beat 64 at k = 1024 (177 vs 168). */
#define JAM_B8_ROWS_MAX 32
static inline int jam_b8_rows(int k) {
    const int r = 128 * 1024 / k / 8 * 8;
    return r < 8 ? 8 : r > JAM_B8_ROWS_MAX ? JAM_B8_ROWS_MAX : r;
}
/* The tile lives in jam.c ensure_repack's per-worker scratch, sized for the x86 bands (see
 * jam_band4_neon.inc): per 8 blocks, JAM_B8_ROWS_MAX * 256 bytes of qs and JAM_B8_ROWS_MAX * 8 floats of dw. */
_Static_assert(JAM_B8_ROWS_MAX * 256 <= JAM_VNNI_BAND / 16 * JAM_BAND32_BLOB, "the 8x4 tile's codes outgrow ensure_repack's qs");
_Static_assert(JAM_B8_ROWS_MAX <= JAM_VNNI_BAND / 16 * 2 * 16, "the 8x4 tile's scales outgrow ensure_repack's dw");

/* max |b[0..31]|, per lane */
static inline float32x4_t jam_b8_absmax(const float* b) {
    const float32x4_t m0 = vmaxq_f32(vabsq_f32(vld1q_f32(b)),      vabsq_f32(vld1q_f32(b + 4)));
    const float32x4_t m1 = vmaxq_f32(vabsq_f32(vld1q_f32(b + 8)),  vabsq_f32(vld1q_f32(b + 12)));
    const float32x4_t m2 = vmaxq_f32(vabsq_f32(vld1q_f32(b + 16)), vabsq_f32(vld1q_f32(b + 20)));
    const float32x4_t m3 = vmaxq_f32(vabsq_f32(vld1q_f32(b + 24)), vabsq_f32(vld1q_f32(b + 28)));
    return vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
}

/* The band's activation requant, fanned over column groups. Group g = columns 4g..4g+3 (zeros past n): per
 * 32-block, 8 chunks of 16 bytes, chunk s = the 4 columns' elements 4s..4s+3 (aq [g][nb][128]), and their
 * 4 scales (ad [g][nb][4]). jam_q8_0_requant's codes and scales bit for bit, 0.9 against its 2.2 cycles
 * per element on the A76: one vector FDIV pair for the 4 columns (the divider is not pipelined), the
 * FADD rounding above, and UZP1 to narrow and interleave at once. */
void jam_q8_0_requant_x4(void* arg, int gb, int ge, int tid) {
    (void) tid;
    static const float zeros[32];
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const int n = J->n, nb = J->nb;
    const float32x4_t bias = vdupq_n_f32(JAM_B8_BIAS), amin = vdupq_n_f32(JAM_Q8_AMAX_MIN);
    for (int g = gb; g < ge; ++g) {
        int8_t* q = J->aq + (size_t) g * nb * 128;
        float* d = J->ad + (size_t) g * nb * 4;
        const float* b[4]; size_t step[4];   /* a column past n reads the zero block, and stays on it */
        for (int c = 0; c < 4; ++c) {
            const int in = 4 * g + c < n;
            b[c] = in ? (const float*) J->b + (size_t) (4 * g + c) * J->ldb : zeros; step[c] = in ? 32 : 0;
        }
        for (int blk = 0; blk < nb; ++blk, q += 128, d += 4) {
            float32x4_t amax = vpmaxq_f32(vpmaxq_f32(jam_b8_absmax(b[0]), jam_b8_absmax(b[1])),
                                          vpmaxq_f32(jam_b8_absmax(b[2]), jam_b8_absmax(b[3])));   /* lane c = column c's */
            amax = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(amax), vcltq_f32(amax, amin)));
            const float32x4_t scale = vdivq_f32(amax, vdupq_n_f32(127.0f));
            const float32x4_t inv = vreinterpretq_f32_u32(vandq_u32(   /* scale > 0 ? 1 / scale : 0 */
                vreinterpretq_u32_f32(vdivq_f32(vdupq_n_f32(1.0f), scale)), vcgtq_f32(scale, vdupq_n_f32(0))));
            vst1q_f32(d, scale);
            for (int s = 0; s < 8; ++s) {
                float32x4_t x0 = vmulq_laneq_f32(vld1q_f32(b[0] + 4 * s), inv, 0), x1 = vmulq_laneq_f32(vld1q_f32(b[1] + 4 * s), inv, 1);
                float32x4_t x2 = vmulq_laneq_f32(vld1q_f32(b[2] + 4 * s), inv, 2), x3 = vmulq_laneq_f32(vld1q_f32(b[3] + 4 * s), inv, 3);
                /* the product rounds on its own first, as lrintf(b * inv) does: no FMLA contraction */
                __asm__("" : "+w"(x0), "+w"(x1), "+w"(x2), "+w"(x3));
                const int16x8_t c01 = vuzp1q_s16(vreinterpretq_s16_f32(vaddq_f32(x0, bias)), vreinterpretq_s16_f32(vaddq_f32(x1, bias)));
                const int16x8_t c23 = vuzp1q_s16(vreinterpretq_s16_f32(vaddq_f32(x2, bias)), vreinterpretq_s16_f32(vaddq_f32(x3, bias)));
                vst1q_s8(q + 16 * s, vuzp1q_s8(vreinterpretq_s8_s16(c01), vreinterpretq_s8_s16(c23)));
            }
            for (int c = 0; c < 4; ++c) b[c] += step[c];
        }
    }
}

/* 8 rows of W (fewer at m's tail, the rest zero), wrow bytes apart, into one panel: qs [nb][256] = rows
 * 0-3's 8 chunks, then rows 4-7's (chunk s = the 4 rows' elements 4s..4s+3); sc [nb][8] their scales. */
static inline void jam_b8_repack(const uint8_t* W, size_t wrow, int rows, int nb, int8_t* qs, float* sc) {
    for (int blk = 0; blk < nb; ++blk, qs += 256, sc += 8)
        for (int h = 0; h < 2; ++h) {
            int32x4x4_t lo, hi;
            for (int r = 0; r < 4; ++r) {
                int8x16_t l = vdupq_n_s8(0), u = l;
                sc[4 * h + r] = 0;
                if (4 * h + r < rows)
                    jam_decode_q8_0_neon(W + (size_t) (4 * h + r) * wrow + (size_t) blk * JAM_Q8_0_BYTES, &l, &u, &sc[4 * h + r]);
                lo.val[r] = vreinterpretq_s32_s8(l); hi.val[r] = vreinterpretq_s32_s8(u);
            }
            vst4q_s32((int32_t*) (qs + 128 * h), lo);   /* vst4 interleaves the rows 4 bytes at a time */
            vst4q_s32((int32_t*) (qs + 128 * h + 64), hi);
        }
}

/* One k-step: 2 weight chunks (rows 0-3, 4-7) x 1 activation chunk (columns 0-3), 8 SDOTs. */
#define JAM_B8_STEP(s)                                                                             \
    do {                                                                                           \
        const int8x16_t w0 = vld1q_s8(w + 16 * (s)), w1 = vld1q_s8(w + 128 + 16 * (s));            \
        const int8x16_t av = vld1q_s8(a + 16 * (s));                                               \
        i00 = vdotq_laneq_s32(i00, w0, av, 0); i01 = vdotq_laneq_s32(i01, w0, av, 1);              \
        i02 = vdotq_laneq_s32(i02, w0, av, 2); i03 = vdotq_laneq_s32(i03, w0, av, 3);              \
        i10 = vdotq_laneq_s32(i10, w1, av, 0); i11 = vdotq_laneq_s32(i11, w1, av, 1);              \
        i12 = vdotq_laneq_s32(i12, w1, av, 2); i13 = vdotq_laneq_s32(i13, w1, av, 3);              \
    } while (0)

/* f += float(dot) * (4 row scales * column c's scale): 3 SIMD ops against the accumulator's 8 SDOTs */
#define JAM_B8_SCALE(f, i, d, c) f = vfmaq_f32(f, vsubq_f32(vreinterpretq_f32_s32(i), bias), vmulq_laneq_f32(d, ad, c))

/* One 8-row panel (w, ws) against one column group (a, as) over all nb blocks: f[c] = rows 0-3 of
 * column c, f[4 + c] = rows 4-7. */
static inline void jam_b8_kernel(const int8_t* w, const float* ws, const int8_t* a, const float* as, int nb,
                                 float32x4_t f[8]) {
    /* The start value is LOADED, each accumulator from its own address: loads issue on the A76's two load
     * pipes, which this loop leaves half idle, while a MOVI or MOV takes a SIMD slot from the SDOTs. The
     * empty asm hides the address, or the compiler folds the 8 loads into one and 7 MOVs. */
    static const int32_t magic[32] = { [0 ... 31] = JAM_B8_MAGIC };
    const float32x4_t bias = vdupq_n_f32(JAM_B8_BIAS);
    float32x4_t f00 = vdupq_n_f32(0), f01 = f00, f02 = f00, f03 = f00, f10 = f00, f11 = f00, f12 = f00, f13 = f00;
    for (int blk = 0; blk < nb; ++blk, w += 256, ws += 8, a += 128, as += 4) {
        const int32_t* mp = magic;
        __asm__ volatile("" : "+r"(mp));
        int32x4_t i00 = vld1q_s32(mp),      i01 = vld1q_s32(mp + 4),  i02 = vld1q_s32(mp + 8),  i03 = vld1q_s32(mp + 12);
        int32x4_t i10 = vld1q_s32(mp + 16), i11 = vld1q_s32(mp + 20), i12 = vld1q_s32(mp + 24), i13 = vld1q_s32(mp + 28);
        JAM_B8_STEP(0); JAM_B8_STEP(1); JAM_B8_STEP(2); JAM_B8_STEP(3);
        JAM_B8_STEP(4); JAM_B8_STEP(5); JAM_B8_STEP(6); JAM_B8_STEP(7);
        const float32x4_t ad = vld1q_f32(as), d0 = vld1q_f32(ws), d1 = vld1q_f32(ws + 4);
        JAM_B8_SCALE(f00, i00, d0, 0); JAM_B8_SCALE(f01, i01, d0, 1); JAM_B8_SCALE(f02, i02, d0, 2); JAM_B8_SCALE(f03, i03, d0, 3);
        JAM_B8_SCALE(f10, i10, d1, 0); JAM_B8_SCALE(f11, i11, d1, 1); JAM_B8_SCALE(f12, i12, d1, 2); JAM_B8_SCALE(f13, i13, d1, 3);
    }
    f[0] = f00; f[1] = f01; f[2] = f02; f[3] = f03; f[4] = f10; f[5] = f11; f[6] = f12; f[7] = f13;
}

/* The band. The tiles are claimed inside; the fan-out's range is only its width. */
void jam_q8_0_band8_dotprod(void* arg, int rb, int re, int tid) {
    (void) rb; (void) re;
    jam_q8_job* J = (jam_q8_job*) arg;
    const int n = J->n, nb = J->nb, m = J->m, groups = (n + 3) / 4;
    const int tile = jam_b8_rows(J->k), ntiles = (m + tile - 1) / tile;
    const size_t wrow = (size_t) (J->lda / JAM_QK) * JAM_Q8_0_BYTES;
    int8_t* qs = (int8_t*) J->repack[tid].qs;   /* [tile / 8][nb][256] */
    float* sc = J->repack[tid].dw;              /* [tile / 8][nb][8] */
    for (int t; (t = atomic_fetch_add_explicit(&J->next_tile, 1, memory_order_relaxed)) < ntiles; ) {
        const int i0 = t * tile, rows = m - i0 < tile ? m - i0 : tile;
        for (int i = 0; i < rows; i += 8)
            jam_b8_repack((const uint8_t*) J->a + (size_t) (i0 + i) * wrow, wrow, rows - i, nb,
                          qs + (size_t) i / 8 * nb * 256, sc + (size_t) i / 8 * nb * 8);
        for (int g = 0; g < groups; ++g)
            for (int i = 0; i < rows; i += 8) {
                float32x4_t f[8];
                jam_b8_kernel(qs + (size_t) i / 8 * nb * 256, sc + (size_t) i / 8 * nb * 8,
                              J->aq + (size_t) g * nb * 128, J->ad + (size_t) g * nb * 4, nb, f);
                for (int c = 0; c < 4 && 4 * g + c < n; ++c) {
                    float* dst = (float*) J->c + (size_t) (4 * g + c) * J->ldc + i0 + i;
                    if (rows - i >= 8) { vst1q_f32(dst, f[c]); vst1q_f32(dst + 4, f[4 + c]); }
                    else {   /* m's tail: the panel's rows past m lie outside C */
                        float o[8]; vst1q_f32(o, f[c]); vst1q_f32(o + 4, f[4 + c]);
                        memcpy(dst, o, (size_t) (rows - i) * sizeof(float));
                    }
                }
            }
    }
}
