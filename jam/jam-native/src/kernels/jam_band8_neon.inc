/* The ARM prefill band: the one prefill path (n >= JAM_VNNI_MIN_SEQ columns) for every quantized format
 * jam reads on ARM, from its GGUF rows or its packed layout (jam.h JAM_PACK_ABI); decode and smaller n
 * keep the per-format row kernels. Tuned on Cortex-A76 (Raspberry Pi 5), and the faster one on Apple M3
 * too. Workers claim row tiles from the job's counter (a slow core then takes fewer tiles instead of
 * stalling the call), repack their tile into scratch (int8 codes whatever the format), then stream the
 * activation columns past it.
 *
 * Why 8x4, against the 4x4 band it replaced (one A76 core, L1-hot: 21.3 vs 13.7 int8 MACs per cycle, 67% vs 43% of SDOT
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
 *    Both give the convert's value, so the results are the 4x4 kernels' bit for bit.
 *
 * ponytail: the plain structure. Blocking k or the columns, prefetching any stream by hand and requantizing
 * on demand inside the band each measured within 1% or slower at 4 threads; what is left over the kernel
 * there (8-15%) is the first read of the floats and of the weights from DRAM. */
#include <stdatomic.h>
#define JAM_B8_MAGIC 0x4B400000   /* the bits of 1.5 * 2^23 */
#define JAM_B8_BIAS  12582912.0f  /* 1.5 * 2^23 */
#define JAM_B8_INLINE static inline __attribute__((always_inline))

/* The rows of a tile: about 128 KB of repacked codes, 8 to 32 rows. A tile must stay in the core's L2 while
 * the columns stream past it (A76, 512 KB L2, k = 4608: 16-32 rows 146-150 GMAC/s, 48-64 rows 127, 96
 * rows 68), and 32 rows beat 64 at k = 1024 (177 vs 168). */
#define JAM_B8_ROWS_MAX 32
static inline int jam_b8_rows(int k) {
    const int r = 128 * 1024 / k / 8 * 8;
    return r < 8 ? 8 : r > JAM_B8_ROWS_MAX ? JAM_B8_ROWS_MAX : r;
}
/* The tile lives in jam.c ensure_repack's per-worker scratch, sized for the x86 bands:
 * per 8 blocks, JAM_B8_ROWS_MAX * 256 bytes of qs and JAM_B8_ROWS_MAX * 8 floats each
 * of dw (the scales) and mw (the mins or second-half scales). */
_Static_assert(JAM_B8_ROWS_MAX * 256 <= JAM_VNNI_BAND / 16 * JAM_BAND32_BLOB, "the 8x4 tile's codes outgrow ensure_repack's qs");
_Static_assert(JAM_B8_ROWS_MAX <= JAM_VNNI_BAND / 16 * 2 * 16, "the 8x4 tile's scales outgrow ensure_repack's dw / mw");

/* max |b[0..31]|, per lane */
static inline float32x4_t jam_b8_absmax(const float* b) {
    const float32x4_t m0 = vmaxq_f32(vabsq_f32(vld1q_f32(b)),      vabsq_f32(vld1q_f32(b + 4)));
    const float32x4_t m1 = vmaxq_f32(vabsq_f32(vld1q_f32(b + 8)),  vabsq_f32(vld1q_f32(b + 12)));
    const float32x4_t m2 = vmaxq_f32(vabsq_f32(vld1q_f32(b + 16)), vabsq_f32(vld1q_f32(b + 20)));
    const float32x4_t m3 = vmaxq_f32(vabsq_f32(vld1q_f32(b + 24)), vabsq_f32(vld1q_f32(b + 28)));
    return vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
}

/* The band's activation requant, fanned over column groups. Group g = columns 4g..4g+3 (zeros past n): per
 * 32-block, 8 chunks of 16 bytes, chunk s = the 4 columns' elements 4s..4s+3 (aq [g][nb][128]), and the
 * columns' scales and code sums (ad, asum [g][nb][4]; the sums feed the K-quant min term).
 * jam_q8_0_requant's values bit for bit, 0.9 against its 2.2 cycles per element on the A76: one vector
 * FDIV pair for the 4 columns (the divider is not pipelined), the FADD rounding above, and UZP1 to narrow
 * and interleave at once. */
void jam_q8_0_requant_x4(void* arg, int gb, int ge, int tid) {
    (void) tid;
    static const float zeros[32];
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const int n = J->n, nb = J->nb;
    const float32x4_t bias = vdupq_n_f32(JAM_B8_BIAS), amin = vdupq_n_f32(JAM_Q8_AMAX_MIN);
    for (int g = gb; g < ge; ++g) {
        int8_t* q = J->aq + (size_t) g * nb * 128;
        float* d = J->ad + (size_t) g * nb * 4;
        float* sum = J->asum + (size_t) g * nb * 4;
        const float* b[4]; size_t step[4];   /* a column past n reads the zero block, and stays on it */
        for (int c = 0; c < 4; ++c) {
            const int in = 4 * g + c < n;
            b[c] = in ? (const float*) J->b + (size_t) (4 * g + c) * J->ldb : zeros; step[c] = in ? 32 : 0;
        }
        for (int blk = 0; blk < nb; ++blk, q += 128, d += 4, sum += 4) {
            float32x4_t amax = vpmaxq_f32(vpmaxq_f32(jam_b8_absmax(b[0]), jam_b8_absmax(b[1])),
                                          vpmaxq_f32(jam_b8_absmax(b[2]), jam_b8_absmax(b[3])));   /* lane c = column c's */
            amax = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(amax), vcltq_f32(amax, amin)));
            const float32x4_t scale = vdivq_f32(amax, vdupq_n_f32(127.0f));
            const float32x4_t inv = vreinterpretq_f32_u32(vandq_u32(   /* scale > 0 ? 1 / scale : 0 */
                vreinterpretq_u32_f32(vdivq_f32(vdupq_n_f32(1.0f), scale)), vcgtq_f32(scale, vdupq_n_f32(0))));
            vst1q_f32(d, scale);
            int32x4_t total = vdupq_n_s32(0);   /* a chunk's 32-bit lane is one column's 4 codes */
            for (int s = 0; s < 8; ++s) {
                float32x4_t x0 = vmulq_laneq_f32(vld1q_f32(b[0] + 4 * s), inv, 0), x1 = vmulq_laneq_f32(vld1q_f32(b[1] + 4 * s), inv, 1);
                float32x4_t x2 = vmulq_laneq_f32(vld1q_f32(b[2] + 4 * s), inv, 2), x3 = vmulq_laneq_f32(vld1q_f32(b[3] + 4 * s), inv, 3);
                /* the product rounds on its own first, as lrintf(b * inv) does: no FMLA contraction */
                __asm__("" : "+w"(x0), "+w"(x1), "+w"(x2), "+w"(x3));
                const int16x8_t c01 = vuzp1q_s16(vreinterpretq_s16_f32(vaddq_f32(x0, bias)), vreinterpretq_s16_f32(vaddq_f32(x1, bias)));
                const int16x8_t c23 = vuzp1q_s16(vreinterpretq_s16_f32(vaddq_f32(x2, bias)), vreinterpretq_s16_f32(vaddq_f32(x3, bias)));
                const int8x16_t codes = vuzp1q_s8(vreinterpretq_s8_s16(c01), vreinterpretq_s8_s16(c23));
                vst1q_s8(q + 16 * s, codes);
                total = vdotq_s32(total, codes, vdupq_n_s8(1));
            }
            vst1q_f32(sum, vcvtq_f32_s32(total));
            for (int c = 0; c < 4; ++c) b[c] += step[c];
        }
    }
}

/* The repacks: the panel of weight rows [i, i + 8) (only `rows` of them exist at m's tail, the rest zero)
 * as int8 codes, qs [nb][256] = rows 0-3's 8 chunks, then rows 4-7's (chunk s = the 4 rows' elements
 * 4s..4s+3); sc [nb][8] the rows' scales; mn [nb][8] what the format's mode says:
 *   JAM_B8_PLAIN   nothing
 *   JAM_B8_MINS    the rows' mins (Q4_K, Q5_K: value = d * q - m, so the dot gains -m * sum(a))
 *   JAM_B8_HALVES  the scales of the block's second half, sc holding the first's (Q6_K, NVFP4: a scale
 *                  per 16 elements) */
enum { JAM_B8_PLAIN, JAM_B8_MINS, JAM_B8_HALVES };

/* 4 rows' halves of a block into their 8 chunks: vst4 interleaves the rows 4 bytes at a time */
static inline void jam_b8_put(int8_t* qs, const int8x16_t lo[4], const int8x16_t hi[4]) {
    const int32x4x4_t l = { { vreinterpretq_s32_s8(lo[0]), vreinterpretq_s32_s8(lo[1]), vreinterpretq_s32_s8(lo[2]), vreinterpretq_s32_s8(lo[3]) } };
    const int32x4x4_t u = { { vreinterpretq_s32_s8(hi[0]), vreinterpretq_s32_s8(hi[1]), vreinterpretq_s32_s8(hi[2]), vreinterpretq_s32_s8(hi[3]) } };
    vst4q_s32((int32_t*) qs, l);
    vst4q_s32((int32_t*) (qs + 64), u);
}

/* The GGUF rows of any format, through its row decoder (jam_decode_neon.h); `decode` and `mode` are
 * constants at every call. A decoded block's dh is its second half's scale, m its min. */
JAM_B8_INLINE void jam_b8_repack_gguf(const jam_q8_job* J, int i, int rows, int8_t* qs, float* sc, float* mn,
                                      jam_b8_decode decode, size_t wrow, int mode) {
    const uint8_t* W = (const uint8_t*) J->a + (size_t) i * wrow;
    for (int blk = 0; blk < J->nb; ++blk, qs += 256, sc += 8, mn += 8)
        for (int h = 0; h < 2; ++h) {
            int8x16_t lo[4], hi[4];
            for (int r = 0; r < 4; ++r) {
                jam_b8_blk b = { vdupq_n_s8(0), vdupq_n_s8(0), 0, 0, 0 };
                if (4 * h + r < rows) decode(W + (size_t) (4 * h + r) * wrow, blk, &b);
                lo[r] = b.lo; hi[r] = b.hi; sc[4 * h + r] = b.d; mn[4 * h + r] = mode == JAM_B8_HALVES ? b.dh : b.m;
            }
            jam_b8_put(qs + 128 * h, lo, hi);
        }
}

/* Packed Q4_0 (jam.h JAM_PACK_ABI): per 4-row group, nb x 64 B of nibbles (16 B a row), then nb x f32 scale[4] */
static inline void jam_b8_repack_q4_0p(const jam_q8_job* J, int i, int rows, int8_t* qs, float* sc) {
    const int nb = J->nb;
    const size_t GB = (size_t) nb * 80;
    const uint8_t* base = (const uint8_t*) J->a + (size_t) (i / 4) * GB;
    for (int blk = 0; blk < nb; ++blk, qs += 256, sc += 8)
        for (int h = 0; h < 2; ++h) {
            const uint8_t* pg = base + h * GB;
            if (4 * h >= rows) { memset(qs + 128 * h, 0, 128); memset(sc + 4 * h, 0, 16); continue; }
            int8x16_t lo[4], hi[4];
            for (int r = 0; r < 4; ++r) {
                const uint8x16_t q = vld1q_u8(pg + (size_t) blk * 64 + r * 16);
                lo[r] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F))), vdupq_n_s8(8));
                hi[r] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), vdupq_n_s8(8));
            }
            memcpy(sc + 4 * h, pg + (size_t) nb * 64 + (size_t) blk * 16, 16);
            jam_b8_put(qs + 128 * h, lo, hi);
        }
}

/* Packed MXFP4: per 4-row group and block, 4 E8M0 scales, then 64 B of nibbles already in the band's chunk
 * order (low nibbles = chunks 0-3, high = chunks 4-7), each a JAM_MXFP4_CODES index */
static inline void jam_b8_repack_mxfp4p(const jam_q8_job* J, int i, int rows, int8_t* qs, float* sc) {
    static const int8_t codes[16] = { JAM_MXFP4_CODES };
    const int8x16_t lut = vld1q_s8(codes);
    const size_t GB = (size_t) J->nb * 68;
    const uint8_t* base = (const uint8_t*) J->a + (size_t) (i / 4) * GB;
    for (int blk = 0; blk < J->nb; ++blk, qs += 256, sc += 8)
        for (int h = 0; h < 2; ++h) {
            const uint8_t* p = base + h * GB + (size_t) blk * 68;
            if (4 * h >= rows) { memset(qs + 128 * h, 0, 128); memset(sc + 4 * h, 0, 16); continue; }
            for (int ch = 0; ch < 4; ++ch) {
                const uint8x16_t q = vld1q_u8(p + 4 + 16 * ch);
                vst1q_s8(qs + 128 * h + 16 * ch, vqtbl1q_s8(lut, vandq_u8(q, vdupq_n_u8(0x0F))));
                vst1q_s8(qs + 128 * h + 64 + 16 * ch, vqtbl1q_s8(lut, vshrq_n_u8(q, 4)));
            }
            for (int r = 0; r < 4; ++r) sc[4 * h + r] = jam_mxfp4_dhalf(p[r]);
        }
}

/* The packed K-quants, `dt` a constant at every call. Per 4-row group:
 *   Q4_K  nb x 64 B of nibbles (0..15),      nb x u8 sc[4] | mn[4],          per super-block f32 d[4] | dmin[4]
 *   Q5_K  nb x 128 B of codes (0..31),       nb x u8 sc[4] | mn[4],          per super-block f32 d[4] | dmin[4]
 *   Q6_K  nb x 128 B of codes (-32..31),     nb x i8 sc[4] of each half,     per super-block f32 d[4]
 * A row's scale is d * sc and its min dmin * mn. */
JAM_B8_INLINE void jam_b8_repack_kp(const jam_q8_job* J, int i, int rows, int8_t* qs, float* sc, float* mn, jam_dtype dt) {
    const int nb = J->nb;
    const size_t codes = dt == JAM_Q4_K ? 64 : 128, dbytes = dt == JAM_Q6_K ? 16 : 32;
    const size_t GB = (size_t) nb * (codes + 8) + (size_t) (nb / 8) * dbytes;
    const uint8_t* base = (const uint8_t*) J->a + (size_t) (i / 4) * GB;
    for (int blk = 0; blk < nb; ++blk, qs += 256, sc += 8, mn += 8)
        for (int h = 0; h < 2; ++h) {
            const uint8_t* pg = base + h * GB;
            if (4 * h >= rows) { memset(qs + 128 * h, 0, 128); memset(sc + 4 * h, 0, 16); memset(mn + 4 * h, 0, 16); continue; }
            int8x16_t lo[4], hi[4];
            for (int r = 0; r < 4; ++r) {
                const uint8_t* p = pg + (size_t) blk * codes + (size_t) r * (codes / 4);
                if (dt == JAM_Q4_K) {
                    const uint8x16_t q = vld1q_u8(p);
                    lo[r] = vreinterpretq_s8_u8(vandq_u8(q, vdupq_n_u8(0x0F)));
                    hi[r] = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
                } else {
                    lo[r] = vld1q_s8((const int8_t*) p); hi[r] = vld1q_s8((const int8_t*) p + 16);
                }
            }
            const uint8_t* s8 = pg + (size_t) nb * codes + (size_t) blk * 8;
            const uint8_t* dd = pg + (size_t) nb * (codes + 8) + (size_t) (blk / 8) * dbytes;
            /* Q6_K's scales are signed and both halves take d; the others' are unsigned, the mins take dmin */
            const int16x8_t w = dt == JAM_Q6_K ? vmovl_s8(vld1_s8((const int8_t*) s8)) : vreinterpretq_s16_u16(vmovl_u8(vld1_u8(s8)));
            vst1q_f32(sc + 4 * h, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w))), jam_neon_f32x4_at(dd)));
            vst1q_f32(mn + 4 * h, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w))), jam_neon_f32x4_at(dt == JAM_Q6_K ? dd : dd + 16)));
            jam_b8_put(qs + 128 * h, lo, hi);
        }
}

/* The panel's repack: from the GGUF rows where the format comes with a `decode`r, else from the packed
 * layout of weight type `dt`; all constants at every call */
JAM_B8_INLINE void jam_b8_repack(const jam_q8_job* J, int i, int rows, int8_t* qs, float* sc, float* mn,
                                 jam_b8_decode decode, size_t wrow, jam_dtype dt, int mode) {
    if (decode) jam_b8_repack_gguf(J, i, rows, qs, sc, mn, decode, wrow, mode);
    else if (dt == JAM_Q4_0) jam_b8_repack_q4_0p(J, i, rows, qs, sc);
    else if (dt == JAM_MXFP4) jam_b8_repack_mxfp4p(J, i, rows, qs, sc);
    else jam_b8_repack_kp(J, i, rows, qs, sc, mn, dt);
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
#define JAM_B8_SCALE(f, i, d, c) f = vfmaq_f32(f, vsubq_f32(vreinterpretq_f32_s32(i), bias), vmulq_laneq_f32(d, da, c))
/* the K-quant min term: f -= 4 row mins * (column c's scale * its code sum) */
#define JAM_B8_MIN(f, m, c) f = vfmsq_laneq_f32(f, m, ds, c)

/* One 8-row panel (codes w, scales ws, mins or second-half scales wm) against one column group (codes a,
 * scales ad, code sums asum) over all nb blocks: f[c] = rows 0-3 of column c, f[4 + c] = rows 4-7.
 * `mode` is a constant at every call. */
JAM_B8_INLINE void jam_b8_kernel(const int8_t* w, const float* ws, const float* wm, const int8_t* a, const float* ad,
                                 const float* asum, int nb, int mode, float32x4_t f[8]) {
    /* The start value is LOADED, each accumulator from its own address: loads issue on the A76's two load
     * pipes, which this loop leaves half idle, while a MOVI or MOV takes a SIMD slot from the SDOTs. The
     * empty asm hides the address, or the compiler folds the 8 loads into one and 7 MOVs. */
    static const int32_t magic[32] = { [0 ... 31] = JAM_B8_MAGIC };
    const float32x4_t bias = vdupq_n_f32(JAM_B8_BIAS);
    float32x4_t f00 = vdupq_n_f32(0), f01 = f00, f02 = f00, f03 = f00, f10 = f00, f11 = f00, f12 = f00, f13 = f00;
    int32x4_t i00, i01, i02, i03, i10, i11, i12, i13;
#define JAM_B8_START()                                                                             \
    do {                                                                                           \
        const int32_t* mp = magic;                                                                 \
        __asm__ volatile("" : "+r"(mp));                                                           \
        i00 = vld1q_s32(mp);      i01 = vld1q_s32(mp + 4);  i02 = vld1q_s32(mp + 8);  i03 = vld1q_s32(mp + 12); \
        i10 = vld1q_s32(mp + 16); i11 = vld1q_s32(mp + 20); i12 = vld1q_s32(mp + 24); i13 = vld1q_s32(mp + 28); \
    } while (0)
#define JAM_B8_FLUSH(d)   /* the accumulators into f, by the 8 row scales at d */                  \
    do {                                                                                           \
        const float32x4_t da = vld1q_f32(ad), d0 = vld1q_f32(d), d1 = vld1q_f32((d) + 4);          \
        JAM_B8_SCALE(f00, i00, d0, 0); JAM_B8_SCALE(f01, i01, d0, 1); JAM_B8_SCALE(f02, i02, d0, 2); JAM_B8_SCALE(f03, i03, d0, 3); \
        JAM_B8_SCALE(f10, i10, d1, 0); JAM_B8_SCALE(f11, i11, d1, 1); JAM_B8_SCALE(f12, i12, d1, 2); JAM_B8_SCALE(f13, i13, d1, 3); \
    } while (0)
    for (int blk = 0; blk < nb; ++blk, w += 256, ws += 8, wm += 8, a += 128, ad += 4, asum += 4) {
        JAM_B8_START();
        JAM_B8_STEP(0); JAM_B8_STEP(1); JAM_B8_STEP(2); JAM_B8_STEP(3);
        if (mode == JAM_B8_HALVES) { JAM_B8_FLUSH(ws); JAM_B8_START(); }
        JAM_B8_STEP(4); JAM_B8_STEP(5); JAM_B8_STEP(6); JAM_B8_STEP(7);
        JAM_B8_FLUSH(mode == JAM_B8_HALVES ? wm : ws);
        if (mode == JAM_B8_MINS) {
            const float32x4_t ds = vmulq_f32(vld1q_f32(ad), vld1q_f32(asum)), m0 = vld1q_f32(wm), m1 = vld1q_f32(wm + 4);
            JAM_B8_MIN(f00, m0, 0); JAM_B8_MIN(f01, m0, 1); JAM_B8_MIN(f02, m0, 2); JAM_B8_MIN(f03, m0, 3);
            JAM_B8_MIN(f10, m1, 0); JAM_B8_MIN(f11, m1, 1); JAM_B8_MIN(f12, m1, 2); JAM_B8_MIN(f13, m1, 3);
        }
    }
#undef JAM_B8_START
#undef JAM_B8_FLUSH
    f[0] = f00; f[1] = f01; f[2] = f02; f[3] = f03; f[4] = f10; f[5] = f11; f[6] = f12; f[7] = f13;
}

/* The band over one worker's claimed tiles; all but J and tid are constants at every call. */
JAM_B8_INLINE void jam_b8_band(jam_q8_job* J, int tid, jam_b8_decode decode, size_t wrow, jam_dtype dt, int mode) {
    const int n = J->n, nb = J->nb, m = J->m, groups = (n + 3) / 4;
    const int tile = jam_b8_rows(J->k), ntiles = (m + tile - 1) / tile;
    int8_t* qs = (int8_t*) J->repack[tid].qs;                  /* [tile / 8][nb][256] */
    float* sc = J->repack[tid].dw; float* mn = J->repack[tid].mw;   /* [tile / 8][nb][8] each */
    for (int t; (t = atomic_fetch_add_explicit(&J->next_tile, 1, memory_order_relaxed)) < ntiles; ) {
        const int i0 = t * tile, rows = m - i0 < tile ? m - i0 : tile;
        for (int i = 0; i < rows; i += 8)
            jam_b8_repack(J, i0 + i, rows - i, qs + (size_t) i / 8 * nb * 256, sc + (size_t) i / 8 * nb * 8, mn + (size_t) i / 8 * nb * 8, decode, wrow, dt, mode);
        for (int g = 0; g < groups; ++g)
            for (int i = 0; i < rows; i += 8) {
                float32x4_t f[8];
                jam_b8_kernel(qs + (size_t) i / 8 * nb * 256, sc + (size_t) i / 8 * nb * 8, mn + (size_t) i / 8 * nb * 8,
                              J->aq + (size_t) g * nb * 128, J->ad + (size_t) g * nb * 4, J->asum + (size_t) g * nb * 4, nb, mode, f);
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

/* The exports; the fan-out's range is only its width, the tiles are claimed inside. The includer
 * instantiates the GGUF ones: JAM_B8_GGUF(name, decoder, elements per weight block, its bytes, mode). */
#define JAM_B8_GGUF(name, decode, elems, bytes, mode)                                                \
    void name(void* job, int rb, int re, int tid) {                                                  \
        (void) rb; (void) re;                                                                        \
        jam_q8_job* J = (jam_q8_job*) job;                                                           \
        jam_b8_band(J, tid, decode, (size_t) (J->lda / (elems)) * (bytes), 0, mode);                 \
    }
#define JAM_B8_PACKED(name, dt, mode) \
    void name(void* job, int rb, int re, int tid) { (void) rb; (void) re; jam_b8_band((jam_q8_job*) job, tid, NULL, 0, dt, mode); }
JAM_B8_PACKED(jam_q4_0_packed_band8_dotprod, JAM_Q4_0, JAM_B8_PLAIN)
JAM_B8_PACKED(jam_mxfp4_packed_band8_dotprod, JAM_MXFP4, JAM_B8_PLAIN)
JAM_B8_PACKED(jam_q4k_packed_band8_dotprod, JAM_Q4_K, JAM_B8_MINS)
JAM_B8_PACKED(jam_q5k_packed_band8_dotprod, JAM_Q5_K, JAM_B8_MINS)
JAM_B8_PACKED(jam_q6k_packed_band8_dotprod, JAM_Q6_K, JAM_B8_HALVES)
