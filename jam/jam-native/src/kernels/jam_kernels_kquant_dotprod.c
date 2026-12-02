/* ARM DOTPROD K-quant kernels (built -mcpu=generic+dotprod), all @ F32 -> F32: the Q4_K/Q5_K/Q6_K row
 * kernels (jam_kquant_engine.inc, same decode as the NEON baseline) and their 4-row decode GEMVs, the
 * packed Q4_K/Q5_K/Q6_K GEMVs and the packed Q4_0/MXFP4/Q4_K/Q5_K/Q6_K prefill kernels (jam.h
 * JAM_PACK_ABI). The int8 dot uses the dot-product extension (vdotq_s32 / sdot): one instruction does a
 * 16-wide int8 dot into 4 i32 lanes, so 32-wide = two sdots. i8mm cores reuse this (sdot is available
 * there too); an smmla 2x2 variant would be a further step but barely helps the decode-bound K-quants. */
#include "jam_internal.h"
#include <arm_neon.h>
#include "jam_decode_neon.h"   /* jam_kquant.h, jam_mxfp4.h, the unaligned loads, jam_dot16_dotprod, jam_mxfp4_rows4 */

/* 32-wide signed int8 dot via two sdots (Σ activations is precomputed in requant). */
static inline int jam_kdot32_dotprod(uint8x16_t w0u, uint8x16_t w1u, const int8_t* a) {
    int8x16_t w0 = vreinterpretq_s8_u8(w0u), w1 = vreinterpretq_s8_u8(w1u);
    int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
    int32x4_t d = vdotq_s32(vdupq_n_s32(0), w0, a0);
    d = vdotq_s32(d, w1, a1);
    return (int) vaddvq_s32(d);
}

#define JAM_KDOT32         jam_kdot32_dotprod
#define JAM_KDOT16(w, a)   jam_dot16_dotprod((w), vld1q_s8(a))   /* Q6_K; weight already holds qv-32 */
#define JAM_Q4K_NAME       jam_mm_q4k_dotprod
#define JAM_Q5K_NAME       jam_mm_q5k_dotprod
#define JAM_Q6K_NAME       jam_mm_q6k_dotprod
#include "jam_kquant_engine.inc"

/* ---- 4-row decode (n==1) GEMVs ----
 * The engine above amortizes decode across KTN activation columns; at n==1 that is 1x1 with a
 * serial vaddvq per dot. These process FOUR weight rows against the one activation column: four
 * independent decode+sdot chains, activation chunks loaded once, and the per-row sums packed into
 * one float32x4 lane-per-row via a vpaddq tree. Leftover rows delegate to the engine kernel. */

static inline uint32_t jam_neon_u32_at(const void* p) { uint32_t x; memcpy(&x, p, 4); return x; }

/* 4 rows' bytes [0, 16) as lane = row: t[i] holds byte 4i..4i+3 of each row, row-interleaved */
static inline void jam_krows_zip(uint8x16_t r0, uint8x16_t r1, uint8x16_t r2, uint8x16_t r3, uint8x16_t t[4]) {
    const uint16x8_t a = vreinterpretq_u16_u8(vzip1q_u8(r0, r1)), b = vreinterpretq_u16_u8(vzip1q_u8(r2, r3));
    const uint16x8_t c = vreinterpretq_u16_u8(vzip2q_u8(r0, r1)), d = vreinterpretq_u16_u8(vzip2q_u8(r2, r3));
    t[0] = vreinterpretq_u8_u16(vzip1q_u16(a, b)); t[1] = vreinterpretq_u8_u16(vzip2q_u16(a, b));
    t[2] = vreinterpretq_u8_u16(vzip1q_u16(c, d)); t[3] = vreinterpretq_u8_u16(vzip2q_u16(c, d));
}

/* Q6_K's decode is bound by its SIMD ops on M3 and A76 alike, most of them the 6-bit unpack, so the
 * unpack is cut to 3 per 16 codes: a code is built at the TOP of its byte, 4 * (q - 32) as an int8,
 *   SRI(qh << (6 - 2g), nibble << 4, 2) = hi2 << 6 | nibble << 2,   hi2 pre-flipped (qh ^ 0xAA)
 * since flipping a 6-bit code's top bit and reading the byte signed IS the -32 (no mask, no subtract).
 * The 4 goes into d. One 32-block (h = the super-block's half, g = its place in the half's bytes) of 4
 * rows against the column: a = its codes, s16 = the rows' two half scales, lane = row. */
static inline __attribute__((always_inline)) float32x4_t jam_q6k_block4(float32x4_t in, const uint8_t* const w[4],
        const uint8x16_t qx[4][4], const int8_t* a, int16x8_t s16, float ad, int h, int g) {
    const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
    const int8x16_t up = vdupq_n_s8((int8_t) (6 - 2 * g));   /* g is a constant here: an immediate shift */
    int32x4_t p0[4], p1[4];
    for (int r = 0; r < 4; ++r) {
        const uint8_t* ql = w[r] + h * 64 + (g & 1) * 32;
        const uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16);
        const uint8x16_t n0 = g < 2 ? vshlq_n_u8(l0, 4) : vandq_u8(l0, vdupq_n_u8(0xF0));   /* nibble << 4 */
        const uint8x16_t n1 = g < 2 ? vshlq_n_u8(l1, 4) : vandq_u8(l1, vdupq_n_u8(0xF0));
        const uint8x16_t c0 = vsriq_n_u8(vshlq_u8(qx[r][2 * h], up), n0, 2);
        const uint8x16_t c1 = vsriq_n_u8(vshlq_u8(qx[r][2 * h + 1], up), n1, 2);
        p0[r] = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(c0), a0);
        p1[r] = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(c1), a1);
    }
    /* integer scales: the two halves' dots times theirs, summed, one convert and one FMA for the block */
    const int32x4_t dot = vmlaq_s32(vmulq_s32(jam_krow4(p0[0], p0[1], p0[2], p0[3]), vmovl_s16(vget_low_s16(s16))),
                                    jam_krow4(p1[0], p1[1], p1[2], p1[3]), vmovl_high_s16(s16));
    return vfmaq_n_f32(in, vcvtq_f32_s32(dot), ad);
}

void jam_gemv_q6k_dotprod_4x1(void* arg, int rb, int re, int tid) {
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const char* W = (const char*) J->a;
    float* C = (float*) J->c;
    const int sblocks = J->k / JAM_QKK;
    const size_t ws = (size_t)(J->lda / JAM_QKK) * JAM_Q6K_BYTES;
    int i = rb;
    for (; i + 4 <= re; i += 4) {
        float32x4_t facc = vdupq_n_f32(0);
        for (int B = 0; B < sblocks; ++B) {
            const uint8_t* w[4];
            for (int r = 0; r < 4; ++r) w[r] = (const uint8_t*) W + (size_t)(i + r) * ws + (size_t) B * JAM_Q6K_BYTES;
            const float d[4] = { 0.25f * jam_neon_half_at(w[0] + 208), 0.25f * jam_neon_half_at(w[1] + 208),
                                 0.25f * jam_neon_half_at(w[2] + 208), 0.25f * jam_neon_half_at(w[3] + 208) };
            uint8x16_t qx[4][4], t[4];   /* qh with each code's top bit flipped; the 16 int8 scales, lane = row */
            for (int r = 0; r < 4; ++r)
                for (int v = 0; v < 4; ++v) qx[r][v] = veorq_u8(vld1q_u8(w[r] + 128 + 16 * v), vdupq_n_u8(0xAA));
            jam_krows_zip(vld1q_u8(w[0] + 192), vld1q_u8(w[1] + 192), vld1q_u8(w[2] + 192), vld1q_u8(w[3] + 192), t);
            const int8_t* a = J->aq + (size_t) B * 256;
            const float* ad = J->ad + (size_t) B * 8;
            float32x4_t in = vdupq_n_f32(0);
#define JAM_Q6K_PAIR(h, g, tv)   /* the half's blocks g and g + 1, whose 4 scales are t[tv] */                                \
            in = jam_q6k_block4(in, w, qx, a + (4 * (h) + (g)) * 32, vmovl_s8(vreinterpret_s8_u8(vget_low_u8(t[tv]))),       \
                                ad[4 * (h) + (g)], h, g);                                                                    \
            in = jam_q6k_block4(in, w, qx, a + (4 * (h) + (g) + 1) * 32, vmovl_s8(vreinterpret_s8_u8(vget_high_u8(t[tv]))),  \
                                ad[4 * (h) + (g) + 1], h, (g) + 1)
            JAM_Q6K_PAIR(0, 0, 0); JAM_Q6K_PAIR(0, 2, 1); JAM_Q6K_PAIR(1, 0, 2); JAM_Q6K_PAIR(1, 2, 3);
#undef JAM_Q6K_PAIR
            facc = vfmaq_f32(facc, in, vld1q_f32(d));
        }
        vst1q_f32(C + i, facc);
    }
    if (i < re) jam_mm_q6k_dotprod(arg, i, re, tid);
}

/* A super-block's 12 scale bytes as u8 sc[8] | mn[8] (jam_q4k_scales_mins, in one register). Reads
 * 16: the 4 bytes past the scales are the block's own nibbles. */
static inline uint8x16_t jam_q4k_scales_mins_neon(const uint8_t* b) {
    static const uint8_t pick[16] = {8,9,10,11, 8,9,10,11, 0,0,0,0, 0,0,0,0};
    static const uint8_t low[16]  = {255,255,255,255, 0,0,0,0, 0,0,0,0, 0,0,0,0};
    const uint8x16_t v = vld1q_u8(b), c = vqtbl1q_u8(v, vld1q_u8(pick));
    const uint8x16_t lo = vandq_u8(v, vdupq_n_u8(0x3F));           /* sc[0..3] | mn[0..3] */
    const uint8x16_t hi = vorrq_u8(vshlq_n_u8(vshrq_n_u8(v, 6), 4),  /* sc[4..7] | mn[4..7] */
                                   vbslq_u8(vld1q_u8(low), vandq_u8(c, vdupq_n_u8(0x0F)), vshrq_n_u8(c, 4)));
    return vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(lo), vreinterpretq_u32_u8(hi)));
}
/* Scales stay in registers and integer: four rows' sc/mn decode at once, zips turn them lane =
 * row, and each 32-block costs one integer multiply and two FMAs by the activation's scale; d and
 * dmin apply once per super-block. Through memory (scalar floats, then a vector load of them)
 * this kernel ran a third slower. Q5_K is Q4_K with a fifth bit per code, 32 bytes of them (qh)
 * ahead of the nibbles; its decode is bound by its SIMD ops, so the bit costs 2 per 16 codes: a
 * test of the INVERTED bit leaves 0xF0 where it is clear, which above the nibble reads as q - 16. */
static inline __attribute__((always_inline)) void jam_gemv_q45k_4x1(void* arg, int rb, int re, int tid, int q5) {
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const char* W = (const char*) J->a;
    const int8_t* AQ = J->aq; const float* AD = J->ad; const float* AS = J->asum;
    float* C = (float*) J->c;
    const int sblocks = J->k / JAM_QKK;
    const size_t bytes = q5 ? JAM_Q5K_BYTES : JAM_Q4K_BYTES, ws = (size_t)(J->lda / JAM_QKK) * bytes;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    int i = rb;
    for (; i + 4 <= re; i += 4) {
        const uint8_t* wr[4];
        for (int r = 0; r < 4; ++r) wr[r] = (const uint8_t*) (W + (size_t)(i + r) * ws);
        float32x4_t facc = vdupq_n_f32(0);
        for (int B = 0; B < sblocks; ++B) {
            const uint8_t* w[4];
            for (int r = 0; r < 4; ++r) w[r] = wr[r] + (size_t) B * bytes;
            uint32x4_t dd = vdupq_n_u32(jam_neon_u32_at(w[0]));    /* f16 d | f16 dmin per row */
            dd = vsetq_lane_u32(jam_neon_u32_at(w[1]), dd, 1);
            dd = vsetq_lane_u32(jam_neon_u32_at(w[2]), dd, 2);
            dd = vsetq_lane_u32(jam_neon_u32_at(w[3]), dd, 3);
            const float32x4_t d4 = vcvt_f32_f16(vreinterpret_f16_u16(vmovn_u32(dd)));
            const float32x4_t dmin4 = vcvt_f32_f16(vreinterpret_f16_u16(vshrn_n_u32(dd, 16)));
            const uint8x16_t R0 = jam_q4k_scales_mins_neon(w[0] + 4), R1 = jam_q4k_scales_mins_neon(w[1] + 4);
            const uint8x16_t R2 = jam_q4k_scales_mins_neon(w[2] + 4), R3 = jam_q4k_scales_mins_neon(w[3] + 4);
            const uint16x8_t s01 = vreinterpretq_u16_u8(vzip1q_u8(R0, R1)), s23 = vreinterpretq_u16_u8(vzip1q_u8(R2, R3));
            const uint16x8_t m01 = vreinterpretq_u16_u8(vzip2q_u8(R0, R1)), m23 = vreinterpretq_u16_u8(vzip2q_u8(R2, R3));
            const uint8x16_t sm8[4] = { vreinterpretq_u8_u16(vzip1q_u16(s01, s23)), vreinterpretq_u8_u16(vzip2q_u16(s01, s23)),
                                        vreinterpretq_u8_u16(vzip1q_u16(m01, m23)), vreinterpretq_u8_u16(vzip2q_u16(m01, m23)) };
            uint32x4_t sc32[8], mn32[8];
            for (int h = 0; h < 2; ++h) {
                const uint16x8_t sl = vmovl_u8(vget_low_u8(sm8[h])), sh = vmovl_high_u8(sm8[h]);
                const uint16x8_t ml = vmovl_u8(vget_low_u8(sm8[2 + h])), mh = vmovl_high_u8(sm8[2 + h]);
                sc32[4*h] = vmovl_u16(vget_low_u16(sl)); sc32[4*h + 1] = vmovl_high_u16(sl);
                sc32[4*h + 2] = vmovl_u16(vget_low_u16(sh)); sc32[4*h + 3] = vmovl_high_u16(sh);
                mn32[4*h] = vmovl_u16(vget_low_u16(ml)); mn32[4*h + 1] = vmovl_high_u16(ml);
                mn32[4*h + 2] = vmovl_u16(vget_low_u16(mh)); mn32[4*h + 3] = vmovl_high_u16(mh);
            }
            uint8x16_t hx[4][2];   /* Q5_K: the fifth bits (element e's 8 sub-block bits are byte e of qh), inverted */
            if (q5) for (int r = 0; r < 4; ++r) { hx[r][0] = vmvnq_u8(vld1q_u8(w[r] + 16)); hx[r][1] = vmvnq_u8(vld1q_u8(w[r] + 32)); }
            float32x4_t in = vdupq_n_f32(0), mi = in;
            for (int g = 0; g < 4; ++g) {
                int bl = B*8 + 2*g, bh = bl + 1;
                const int8_t* al = AQ + (size_t) bl * 32;
                const int8_t* ah = AQ + (size_t) bh * 32;
                const int8x16_t al0 = vld1q_s8(al), al1 = vld1q_s8(al + 16);
                const int8x16_t ah0 = vld1q_s8(ah), ah1 = vld1q_s8(ah + 16);
                const uint8x16_t bitl = vdupq_n_u8((uint8_t) (1 << 2*g)), bith = vdupq_n_u8((uint8_t) (2 << 2*g));
                int32x4_t plo[4], phi[4];
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* q = w[r] + (q5 ? 48 : 16) + g*32;
                    const uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
                    uint8x16_t wl0, wl1, wh0, wh1;
                    if (q5) {   /* SLI and SRI split the nibbles and take the test's 0xF0 above them: q - 16 */
                        wl0 = vsliq_n_u8(q0, vtstq_u8(hx[r][0], bitl), 4); wl1 = vsliq_n_u8(q1, vtstq_u8(hx[r][1], bitl), 4);
                        wh0 = vsriq_n_u8(vtstq_u8(hx[r][0], bith), q0, 4); wh1 = vsriq_n_u8(vtstq_u8(hx[r][1], bith), q1, 4);
                    } else {
                        wl0 = vandq_u8(q0, m4); wl1 = vandq_u8(q1, m4); wh0 = vshrq_n_u8(q0, 4); wh1 = vshrq_n_u8(q1, 4);
                    }
                    plo[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(wl0), al0), vreinterpretq_s8_u8(wl1), al1);
                    phi[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(wh0), ah0), vreinterpretq_s8_u8(wh1), ah1);
                }
                int32x4_t kl = jam_krow4(plo[0], plo[1], plo[2], plo[3]), kh = jam_krow4(phi[0], phi[1], phi[2], phi[3]);
                if (q5) {   /* the codes were q - 16: the 16 comes back times the column's code sum */
                    kl = vaddq_s32(kl, vdupq_n_s32(16 * (int32_t) AS[bl])); kh = vaddq_s32(kh, vdupq_n_s32(16 * (int32_t) AS[bh]));
                }
                in = vfmaq_n_f32(in, vcvtq_f32_s32(vmulq_s32(kl, vreinterpretq_s32_u32(sc32[2*g]))), AD[bl]);
                mi = vfmaq_n_f32(mi, vcvtq_f32_u32(mn32[2*g]), AD[bl] * AS[bl]);
                in = vfmaq_n_f32(in, vcvtq_f32_s32(vmulq_s32(kh, vreinterpretq_s32_u32(sc32[2*g + 1]))), AD[bh]);
                mi = vfmaq_n_f32(mi, vcvtq_f32_u32(mn32[2*g + 1]), AD[bh] * AS[bh]);
            }
            facc = vfmsq_f32(vfmaq_f32(facc, in, d4), mi, dmin4);
        }
        vst1q_f32(C + i, facc);
    }
    if (i < re) (q5 ? jam_mm_q5k_dotprod : jam_mm_q4k_dotprod)(arg, i, re, tid);
}
void jam_gemv_q4k_dotprod_4x1(void* arg, int rb, int re, int tid) { jam_gemv_q45k_4x1(arg, rb, re, tid, 0); }
void jam_gemv_q5k_dotprod_4x1(void* arg, int rb, int re, int tid) { jam_gemv_q45k_4x1(arg, rb, re, tid, 1); }



/* Q6_K packed GEMV (caller-packed per-group layout, jam.h JAM_PACK_ABI): int8 payload lines - the
 * 6-bit unpack is gone entirely - plus original int8 scale pairs and f32 d. Two SDOTs per row per
 * 32-block, scales widened 8-at-a-time. Handles arbitrary row ranges (partial groups per-row). */
void jam_gemv_q6k_packed_4x1(void* arg, int rb, int re, int tid) {
    (void) tid;
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const int nb = J->nb, sblocks = nb / 8;
    const size_t GB = (size_t) nb * 136 + (size_t) sblocks * 16;   /* jam.h JAM_PACK_ABI 1 */
    const int8_t* P = (const int8_t*) J->a;
    const int8_t* AQ = J->aq; const float* AD = J->ad;
    float* C = (float*) J->c;
    int i = rb;
    while (i < re) {
        const int g = i / 4;
        const int r0 = i - g * 4;
        const int r1 = re - g * 4 < 4 ? re - g * 4 : 4;
        const int8_t* pg = P + (size_t) g * GB;
        const int8_t* scg = pg + (size_t) nb * 128;
        const int8_t* dg = scg + (size_t) nb * 8;   /* f32 d[4] per super-block */
        if (r0 == 0 && r1 == 4) {
            float32x4_t facc = vdupq_n_f32(0);
            for (int B = 0; B < sblocks; ++B) {
                const float32x4_t d4 = jam_neon_f32x4_at(dg + (size_t) B * 16);
                for (int b8 = 0; b8 < 8; ++b8) {
                    int blk = B * 8 + b8;
                    const int8_t* p = pg + (size_t) blk * 128;
                    const int8_t* a = AQ + (size_t) blk * 32;
                    const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
                    int32x4_t p0[4], p1[4];
                    for (int r = 0; r < 4; ++r) {
                        p0[r] = vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + r * 32), a0);
                        p1[r] = vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + r * 32 + 16), a1);
                    }
                    const int16x8_t sw = vmovl_s8(vld1_s8(scg + (size_t) blk * 8));
                    const float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(sw))), d4);
                    const float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(sw))), d4);
                    const float adb = AD[blk];
                    facc = vfmaq_f32(facc, vcvtq_f32_s32(jam_krow4(p0[0], p0[1], p0[2], p0[3])),
                                     vmulq_n_f32(s0, adb));
                    facc = vfmaq_f32(facc, vcvtq_f32_s32(jam_krow4(p1[0], p1[1], p1[2], p1[3])),
                                     vmulq_n_f32(s1, adb));
                }
            }
            vst1q_f32(C + i, facc);
        } else {
            for (int r = r0; r < r1; ++r) {
                float32x4_t f = vdupq_n_f32(0);
                for (int B = 0; B < sblocks; ++B) {
                    const float dr = jam_neon_f32_at(dg + (size_t) B * 16 + (size_t) r * 4);
                    for (int b8 = 0; b8 < 8; ++b8) {
                        int blk = B * 8 + b8;
                        const int8_t* p = pg + (size_t) blk * 128 + (size_t) r * 32;
                        const int8_t* a = AQ + (size_t) blk * 32;
                        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(p), vld1q_s8(a));
                        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + 16), vld1q_s8(a + 16));
                        float s0 = dr * (float) scg[(size_t) blk * 8 + r];
                        float s1 = dr * (float) scg[(size_t) blk * 8 + 4 + r];
                        f = vfmaq_n_f32(f, vcvtq_f32_s32(d0), s0 * AD[blk]);
                        f = vfmaq_n_f32(f, vcvtq_f32_s32(d1), s1 * AD[blk]);
                    }
                }
                C[g * 4 + r] = vaddvq_f32(f);
            }
        }
        i = g * 4 + r1;
    }
}

/* Shared scale/min application for the split K-quant GEMVs: SM holds [4x sc | 4x mn] u8 per block,
 * DD [4x d | 4x dmin] f32 per super-block. acc += ad*(d*sc)*dot - (ad*asum)*(dmin*mn), vectorized
 * lane-per-row. */
static inline float32x4_t jam_ksplit_acc(float32x4_t facc, int32x4_t dots,
                                         const uint8_t* sm, float32x4_t d4, float32x4_t dmin4,
                                         float adb, float adas) {
    const uint16x8_t w16 = vmovl_u8(vld1_u8(sm));
    const float32x4_t scv = vcvtq_f32_u32(vmovl_u16(vget_low_u16(w16)));
    const float32x4_t mnv = vcvtq_f32_u32(vmovl_u16(vget_high_u16(w16)));
    facc = vfmaq_f32(facc, vcvtq_f32_s32(dots), vmulq_n_f32(vmulq_f32(scv, d4), adb));
    return vfmsq_f32(facc, vmulq_f32(mnv, dmin4), vdupq_n_f32(adas));
}

/* Q4_K packed GEMV (jam.h JAM_PACK_ABI layout): re-nibbled 4-bit payload, Q4_0-style decode,
 * per-32 sc/mn applied lane-per-row. */
void jam_gemv_q4k_packed_4x1(void* arg, int rb, int re, int tid) {
    (void) tid;
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const int nb = J->nb, sblocks = nb / 8;
    const size_t GB = (size_t) nb * 72 + (size_t) sblocks * 32;    /* jam.h JAM_PACK_ABI 1 */
    const uint8_t* P = (const uint8_t*) J->a;
    const int8_t* AQ = J->aq; const float* AD = J->ad; const float* AS = J->asum;
    float* C = (float*) J->c;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    int i = rb;
    while (i < re) {
        const int g = i / 4;
        const int r0 = i - g * 4;
        const int r1 = re - g * 4 < 4 ? re - g * 4 : 4;
        const uint8_t* pg = P + (size_t) g * GB;
        const uint8_t* smg = pg + (size_t) nb * 64;
        const uint8_t* ddg = smg + (size_t) nb * 8;   /* f32 d[4] | dmin[4] per super-block */
        if (r0 == 0 && r1 == 4) {
            float32x4_t facc = vdupq_n_f32(0);
            for (int B = 0; B < sblocks; ++B) {
                const float32x4_t d4 = jam_neon_f32x4_at(ddg + (size_t) B * 32);
                const float32x4_t dmin4 = jam_neon_f32x4_at(ddg + (size_t) B * 32 + 16);
                for (int b8 = 0; b8 < 8; ++b8) {
                    int blk = B * 8 + b8;
                    const uint8_t* p = pg + (size_t) blk * 64;
                    const int8_t* a = AQ + (size_t) blk * 32;
                    const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
                    int32x4_t pr[4];
                    for (int r = 0; r < 4; ++r) {
                        uint8x16_t q = vld1q_u8(p + r * 16);
                        int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(q, m4));
                        int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
                        pr[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, a0), hi, a1);
                    }
                    facc = jam_ksplit_acc(facc, jam_krow4(pr[0], pr[1], pr[2], pr[3]),
                                          smg + (size_t) blk * 8, d4, dmin4,
                                          AD[blk], AD[blk] * AS[blk]);
                }
            }
            vst1q_f32(C + i, facc);
        } else {
            for (int r = r0; r < r1; ++r) {
                float32x4_t f = vdupq_n_f32(0);
                float minsum = 0;
                for (int B = 0; B < sblocks; ++B) {
                    const float dr = jam_neon_f32_at(ddg + (size_t) B * 32 + (size_t) r * 4);
                    const float dm = jam_neon_f32_at(ddg + (size_t) B * 32 + 16 + (size_t) r * 4);
                    for (int b8 = 0; b8 < 8; ++b8) {
                        int blk = B * 8 + b8;
                        const uint8_t* p = pg + (size_t) blk * 64 + (size_t) r * 16;
                        const int8_t* a = AQ + (size_t) blk * 32;
                        uint8x16_t q = vld1q_u8(p);
                        int8x16_t lo = vreinterpretq_s8_u8(vandq_u8(q, m4));
                        int8x16_t hi = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
                        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(a)), hi, vld1q_s8(a + 16));
                        const uint8_t* sm = smg + (size_t) blk * 8;
                        f = vfmaq_n_f32(f, vcvtq_f32_s32(d0), dr * (float) sm[r] * AD[blk]);
                        minsum += dm * (float) sm[4 + r] * AD[blk] * AS[blk];
                    }
                }
                C[g * 4 + r] = vaddvq_f32(f) - minsum;
            }
        }
        i = g * 4 + r1;
    }
}

/* Q5_K packed GEMV (jam.h JAM_PACK_ABI layout): int8-expanded payload, zero decode. */
void jam_gemv_q5k_packed_4x1(void* arg, int rb, int re, int tid) {
    (void) tid;
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const int nb = J->nb, sblocks = nb / 8;
    const size_t GB = (size_t) nb * 136 + (size_t) sblocks * 32;   /* jam.h JAM_PACK_ABI 1 */
    const int8_t* P = (const int8_t*) J->a;
    const int8_t* AQ = J->aq; const float* AD = J->ad; const float* AS = J->asum;
    float* C = (float*) J->c;
    int i = rb;
    while (i < re) {
        const int g = i / 4;
        const int r0 = i - g * 4;
        const int r1 = re - g * 4 < 4 ? re - g * 4 : 4;
        const int8_t* pg = P + (size_t) g * GB;
        const uint8_t* smg = (const uint8_t*) pg + (size_t) nb * 128;
        const uint8_t* ddg = smg + (size_t) nb * 8;   /* f32 d[4] | dmin[4] per super-block */
        if (r0 == 0 && r1 == 4) {
            float32x4_t facc = vdupq_n_f32(0);
            for (int B = 0; B < sblocks; ++B) {
                const float32x4_t d4 = jam_neon_f32x4_at(ddg + (size_t) B * 32);
                const float32x4_t dmin4 = jam_neon_f32x4_at(ddg + (size_t) B * 32 + 16);
                for (int b8 = 0; b8 < 8; ++b8) {
                    int blk = B * 8 + b8;
                    const int8_t* p = pg + (size_t) blk * 128;
                    const int8_t* a = AQ + (size_t) blk * 32;
                    const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
                    int32x4_t pr[4];
                    for (int r = 0; r < 4; ++r)
                        pr[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p + r * 32), a0),
                                          vld1q_s8(p + r * 32 + 16), a1);
                    facc = jam_ksplit_acc(facc, jam_krow4(pr[0], pr[1], pr[2], pr[3]),
                                          smg + (size_t) blk * 8, d4, dmin4,
                                          AD[blk], AD[blk] * AS[blk]);
                }
            }
            vst1q_f32(C + i, facc);
        } else {
            for (int r = r0; r < r1; ++r) {
                float32x4_t f = vdupq_n_f32(0);
                float minsum = 0;
                for (int B = 0; B < sblocks; ++B) {
                    const float dr = jam_neon_f32_at(ddg + (size_t) B * 32 + (size_t) r * 4);
                    const float dm = jam_neon_f32_at(ddg + (size_t) B * 32 + 16 + (size_t) r * 4);
                    for (int b8 = 0; b8 < 8; ++b8) {
                        int blk = B * 8 + b8;
                        const int8_t* p = pg + (size_t) blk * 128 + (size_t) r * 32;
                        const int8_t* a = AQ + (size_t) blk * 32;
                        int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(p), vld1q_s8(a)),
                                                 vld1q_s8(p + 16), vld1q_s8(a + 16));
                        const uint8_t* sm = smg + (size_t) blk * 8;
                        f = vfmaq_n_f32(f, vcvtq_f32_s32(d0), dr * (float) sm[r] * AD[blk]);
                        minsum += dm * (float) sm[4 + r] * AD[blk] * AS[blk];
                    }
                }
                C[g * 4 + r] = vaddvq_f32(f) - minsum;
            }
        }
        i = g * 4 + r1;
    }
}

/* ---- packed prefill (n > 1) kernels ----
 * Row-GROUP ranges [gb, ge): jam.c fans whole 4-row groups, so no partial-group paths here
 * (m % 4 == 0 is the packed-layout contract). Structure = the split GEMVs above with the
 * engine's KTN=4 column tile: one weight pass feeds 4 requant'd activation columns, so the
 * payload streams n/4 times and the (already cheap) decode amortizes 4x on top. */

void jam_mm_q4_0_packed_dotprod(void* arg, int gb, int ge, int tid) {
    (void) tid;
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const int nb = J->nb, n = J->n, k = J->k, ldc = J->ldc;
    const size_t GB = (size_t) nb * 80;
    const uint8_t* base = (const uint8_t*) J->a;
    float* C = (float*) J->c;
    const int8x16_t e8 = vdupq_n_s8(8);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    for (int g = gb; g < ge; ++g) {
        const uint8_t* pg = base + (size_t) g * GB;
        const uint8_t* sg = pg + (size_t) nb * 64;   /* f32 scale[4] per block */
        const int i = g * 4;
        for (int j0 = 0; j0 < n; j0 += 4) {
            const int jn = n - j0 < 4 ? n - j0 : 4;
            float32x4_t facc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
            for (int b = 0; b < nb; ++b) {
                const uint8_t* p = pg + (size_t) b * 64;
                int8x16_t lo[4], hi[4];
                for (int r = 0; r < 4; ++r) {
                    uint8x16_t q = vld1q_u8(p + r * 16);
                    lo[r] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q, m4)), e8);
                    hi[r] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q, 4)), e8);
                }
                const float32x4_t s4 = jam_neon_f32x4_at(sg + (size_t) b * 16);
                for (int c = 0; c < jn; ++c) {
                    const int j = j0 + c;
                    const int8_t* a = J->aq + (size_t) j * k + (size_t) b * 32;
                    const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
                    int32x4_t pr[4];
                    for (int r = 0; r < 4; ++r)
                        pr[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo[r], a0), hi[r], a1);
                    facc[c] = vfmaq_f32(facc[c], vcvtq_f32_s32(jam_krow4(pr[0], pr[1], pr[2], pr[3])),
                                        vmulq_n_f32(s4, J->ad[(size_t) j * nb + b]));
                }
            }
            for (int c = 0; c < jn; ++c) vst1q_f32(C + (size_t) (j0 + c) * ldc + i, facc[c]);
        }
    }
}

void jam_mm_mxfp4_packed_dotprod(void* arg, int gb, int ge, int tid) {
    (void) tid;
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const int nb = J->nb, n = J->n, k = J->k, ldc = J->ldc;
    const size_t GB = (size_t) nb * 68;
    const uint8_t* base = (const uint8_t*) J->a;
    float* C = (float*) J->c;
    static const int8_t codes[16] = { JAM_MXFP4_CODES };
    const int8x16_t lut = vld1q_s8(codes);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    for (int g = gb; g < ge; ++g) {
        const uint8_t* pg = base + (size_t) g * GB;
        const int i = g * 4;
        for (int j0 = 0; j0 < n; j0 += 4) {
            const int jn = n - j0 < 4 ? n - j0 : 4;
            float32x4_t facc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
            for (int b = 0; b < nb; ++b) {
                const uint8_t* p = pg + (size_t) b * 68;
                int8x16_t lo[4], hi[4];
                for (int ch = 0; ch < 4; ++ch) {   /* k-chunk ch of the 4 rows */
                    const uint8x16_t w = vld1q_u8(p + 4 + ch * 16);
                    lo[ch] = vqtbl1q_s8(lut, vandq_u8(w, m4));
                    hi[ch] = vqtbl1q_s8(lut, vshrq_n_u8(w, 4));
                }
                const float32x4_t sw = { jam_mxfp4_dhalf(p[0]), jam_mxfp4_dhalf(p[1]),
                                         jam_mxfp4_dhalf(p[2]), jam_mxfp4_dhalf(p[3]) };
                for (int c = 0; c < jn; ++c) {
                    const int j = j0 + c;
                    const int8_t* a = J->aq + (size_t) j * k + (size_t) b * 32;
                    const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
                    const int32x4_t pr = jam_mxfp4_rows4(lo, hi, a0, a1);
                    facc[c] = vfmaq_f32(facc[c], vcvtq_f32_s32(pr),
                                        vmulq_n_f32(sw, J->ad[(size_t) j * nb + b]));
                }
            }
            for (int c = 0; c < jn; ++c) vst1q_f32(C + (size_t) (j0 + c) * ldc + i, facc[c]);
        }
    }
}

void jam_mm_q4k_packed_dotprod(void* arg, int gb, int ge, int tid) {
    (void) tid;
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const int nb = J->nb, sblocks = nb / 8, n = J->n, k = J->k, ldc = J->ldc;
    const size_t GB = (size_t) nb * 72 + (size_t) sblocks * 32;
    const uint8_t* base = (const uint8_t*) J->a;
    float* C = (float*) J->c;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    for (int g = gb; g < ge; ++g) {
        const uint8_t* pg = base + (size_t) g * GB;
        const uint8_t* smg = pg + (size_t) nb * 64;
        const uint8_t* ddg = smg + (size_t) nb * 8;   /* f32 d[4] | dmin[4] per super-block */
        const int i = g * 4;
        for (int j0 = 0; j0 < n; j0 += 4) {
            const int jn = n - j0 < 4 ? n - j0 : 4;
            float32x4_t facc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
            for (int B = 0; B < sblocks; ++B) {
                const float32x4_t d4 = jam_neon_f32x4_at(ddg + (size_t) B * 32);
                const float32x4_t dmin4 = jam_neon_f32x4_at(ddg + (size_t) B * 32 + 16);
                for (int b8 = 0; b8 < 8; ++b8) {
                    const int blk = B * 8 + b8;
                    const uint8_t* p = pg + (size_t) blk * 64;
                    int8x16_t lo[4], hi[4];
                    for (int r = 0; r < 4; ++r) {
                        uint8x16_t q = vld1q_u8(p + r * 16);
                        lo[r] = vreinterpretq_s8_u8(vandq_u8(q, m4));
                        hi[r] = vreinterpretq_s8_u8(vshrq_n_u8(q, 4));
                    }
                    const uint16x8_t w16 = vmovl_u8(vld1_u8(smg + (size_t) blk * 8));
                    const float32x4_t scd = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(w16))), d4);
                    const float32x4_t mnd = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(w16))), dmin4);
                    for (int c = 0; c < jn; ++c) {
                        const int j = j0 + c;
                        const int8_t* a = J->aq + (size_t) j * k + (size_t) blk * 32;
                        const float adb = J->ad[(size_t) j * nb + blk];
                        const float ads = adb * J->asum[(size_t) j * nb + blk];
                        const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
                        int32x4_t pr[4];
                        for (int r = 0; r < 4; ++r)
                            pr[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo[r], a0), hi[r], a1);
                        facc[c] = vfmaq_f32(facc[c], vcvtq_f32_s32(jam_krow4(pr[0], pr[1], pr[2], pr[3])),
                                            vmulq_n_f32(scd, adb));
                        facc[c] = vfmsq_f32(facc[c], mnd, vdupq_n_f32(ads));
                    }
                }
            }
            for (int c = 0; c < jn; ++c) vst1q_f32(C + (size_t) (j0 + c) * ldc + i, facc[c]);
        }
    }
}

void jam_mm_q5k_packed_dotprod(void* arg, int gb, int ge, int tid) {
    (void) tid;
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const int nb = J->nb, sblocks = nb / 8, n = J->n, k = J->k, ldc = J->ldc;
    const size_t GB = (size_t) nb * 136 + (size_t) sblocks * 32;
    const uint8_t* base = (const uint8_t*) J->a;
    float* C = (float*) J->c;
    for (int g = gb; g < ge; ++g) {
        const int8_t*  pg = (const int8_t*) (base + (size_t) g * GB);
        const uint8_t* smg = (const uint8_t*) pg + (size_t) nb * 128;
        const uint8_t* ddg = smg + (size_t) nb * 8;   /* f32 d[4] | dmin[4] per super-block */
        const int i = g * 4;
        for (int j0 = 0; j0 < n; j0 += 4) {
            const int jn = n - j0 < 4 ? n - j0 : 4;
            float32x4_t facc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
            for (int B = 0; B < sblocks; ++B) {
                const float32x4_t d4 = jam_neon_f32x4_at(ddg + (size_t) B * 32);
                const float32x4_t dmin4 = jam_neon_f32x4_at(ddg + (size_t) B * 32 + 16);
                for (int b8 = 0; b8 < 8; ++b8) {
                    const int blk = B * 8 + b8;
                    const int8_t* p = pg + (size_t) blk * 128;
                    int8x16_t w0[4], w1[4];
                    for (int r = 0; r < 4; ++r) {
                        w0[r] = vld1q_s8(p + r * 32);
                        w1[r] = vld1q_s8(p + r * 32 + 16);
                    }
                    const uint16x8_t w16 = vmovl_u8(vld1_u8(smg + (size_t) blk * 8));
                    const float32x4_t scd = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(w16))), d4);
                    const float32x4_t mnd = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(w16))), dmin4);
                    for (int c = 0; c < jn; ++c) {
                        const int j = j0 + c;
                        const int8_t* a = J->aq + (size_t) j * k + (size_t) blk * 32;
                        const float adb = J->ad[(size_t) j * nb + blk];
                        const float ads = adb * J->asum[(size_t) j * nb + blk];
                        const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
                        int32x4_t pr[4];
                        for (int r = 0; r < 4; ++r)
                            pr[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0[r], a0), w1[r], a1);
                        facc[c] = vfmaq_f32(facc[c], vcvtq_f32_s32(jam_krow4(pr[0], pr[1], pr[2], pr[3])),
                                            vmulq_n_f32(scd, adb));
                        facc[c] = vfmsq_f32(facc[c], mnd, vdupq_n_f32(ads));
                    }
                }
            }
            for (int c = 0; c < jn; ++c) vst1q_f32(C + (size_t) (j0 + c) * ldc + i, facc[c]);
        }
    }
}

void jam_mm_q6k_packed_dotprod(void* arg, int gb, int ge, int tid) {
    (void) tid;
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const int nb = J->nb, sblocks = nb / 8, n = J->n, k = J->k, ldc = J->ldc;
    const size_t GB = (size_t) nb * 136 + (size_t) sblocks * 16;
    const uint8_t* base = (const uint8_t*) J->a;
    float* C = (float*) J->c;
    for (int g = gb; g < ge; ++g) {
        const int8_t* pg = (const int8_t*) (base + (size_t) g * GB);
        const int8_t* scg = pg + (size_t) nb * 128;
        const int8_t* dg = scg + (size_t) nb * 8;   /* f32 d[4] per super-block */
        const int i = g * 4;
        for (int j0 = 0; j0 < n; j0 += 4) {
            const int jn = n - j0 < 4 ? n - j0 : 4;
            float32x4_t facc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
            for (int B = 0; B < sblocks; ++B) {
                const float32x4_t d4 = jam_neon_f32x4_at(dg + (size_t) B * 16);
                for (int b8 = 0; b8 < 8; ++b8) {
                    const int blk = B * 8 + b8;
                    const int8_t* p = pg + (size_t) blk * 128;
                    int8x16_t w0[4], w1[4];
                    for (int r = 0; r < 4; ++r) {
                        w0[r] = vld1q_s8(p + r * 32);
                        w1[r] = vld1q_s8(p + r * 32 + 16);
                    }
                    const int16x8_t sw = vmovl_s8(vld1_s8(scg + (size_t) blk * 8));
                    const float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(sw))), d4);
                    const float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(sw))), d4);
                    for (int c = 0; c < jn; ++c) {
                        const int j = j0 + c;
                        const int8_t* a = J->aq + (size_t) j * k + (size_t) blk * 32;
                        const float adb = J->ad[(size_t) j * nb + blk];
                        const int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16);
                        int32x4_t p0[4], p1[4];
                        for (int r = 0; r < 4; ++r) {
                            p0[r] = vdotq_s32(vdupq_n_s32(0), w0[r], a0);
                            p1[r] = vdotq_s32(vdupq_n_s32(0), w1[r], a1);
                        }
                        facc[c] = vfmaq_f32(facc[c], vcvtq_f32_s32(jam_krow4(p0[0], p0[1], p0[2], p0[3])),
                                            vmulq_n_f32(s0, adb));
                        facc[c] = vfmaq_f32(facc[c], vcvtq_f32_s32(jam_krow4(p1[0], p1[1], p1[2], p1[3])),
                                            vmulq_n_f32(s1, adb));
                    }
                }
            }
            for (int c = 0; c < jn; ++c) vst1q_f32(C + (size_t) (j0 + c) * ldc + i, facc[c]);
        }
    }
}
