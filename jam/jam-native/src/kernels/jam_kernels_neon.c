/* NEON-baseline simple-block kernels (Q8_0/Q4_0/Q5_0/MXFP4 @ F32 -> F32; built -mcpu=generic). The int8
 * block-dot uses widening multiply (vmull_s8) + pairwise-accumulate (vpadalq_s16) - the fallback for
 * ARMv8.0/8.1 cores without the dot-product extension. The decode (per quant) lives in jam_decode_neon.h;
 * the shared engine in jam_gemm_neon.inc. DOTPROD/I8MM cores get faster dots (jam_kernels_dotprod/i8mm.c). */
#include <assert.h>
#include "jam_internal.h"
#include <arm_neon.h>
#include "jam_decode_neon.h"

static inline int32x4_t jam_blkdot_neon(int8x16_t wlo, int8x16_t whi, int8x16_t blo, int8x16_t bhi) {
    int32x4_t d = vdupq_n_s32(0);
    d = vpadalq_s16(d, vmull_s8(vget_low_s8(wlo),  vget_low_s8(blo)));
    d = vpadalq_s16(d, vmull_s8(vget_high_s8(wlo), vget_high_s8(blo)));
    d = vpadalq_s16(d, vmull_s8(vget_low_s8(whi),  vget_low_s8(bhi)));
    d = vpadalq_s16(d, vmull_s8(vget_high_s8(whi), vget_high_s8(bhi)));
    return d;
}
#define JAM_BLKDOT(wlo,whi,blo,bhi) jam_blkdot_neon(wlo,whi,blo,bhi)

#define JAM_BLK     jam_q8_blk
#define JAM_DECODE  jam_decode_q8_0_neon
#define JAM_MM_NAME jam_mm_q8_0_neon
#include "jam_gemm_neon.inc"
#undef JAM_BLK
#undef JAM_DECODE
#undef JAM_MM_NAME

#define JAM_BLK     jam_q4_0_blk
#define JAM_DECODE  jam_decode_q4_0_neon
#define JAM_MM_NAME jam_mm_q4_0_neon
#include "jam_gemm_neon.inc"
#undef JAM_BLK
#undef JAM_DECODE
#undef JAM_MM_NAME

#define JAM_BLK     jam_q5_0_blk
#define JAM_DECODE  jam_decode_q5_0_neon
#define JAM_MM_NAME jam_mm_q5_0_neon
#include "jam_gemm_neon.inc"
#undef JAM_BLK
#undef JAM_DECODE
#undef JAM_MM_NAME

#define JAM_BLK     jam_mxfp4_blk
#define JAM_DECODE  jam_decode_mxfp4_neon
#define JAM_MM_NAME jam_mm_mxfp4_neon
#include "jam_gemm_neon.inc"
#undef JAM_BLK
#undef JAM_DECODE
#undef JAM_MM_NAME

/* ---- F16 / BF16 dense @ F32 (ARMv8.0 baseline NEON) ----
 * Widen the weight row to f32 in registers and FMA against the f32 activations; k % 16 == 0
 * (gate in jam.c). n==1 is a 4-row shared-activation GEMV (four independent widen+fma chains);
 * n>1 tiles one row x two columns so each widened weight chunk is reused. */
static inline float32x4_t jam_f16w_lo(uint16x8_t w) { return vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(w))); }
static inline float32x4_t jam_f16w_hi(uint16x8_t w) { return vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(w))); }
static inline float32x4_t jam_bf16w_lo(uint16x8_t w) { return vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w), 16)); }
static inline float32x4_t jam_bf16w_hi(uint16x8_t w) { return vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(w), 16)); }

#define JAM_DENSE16_BODY(NAME, WLO, WHI)                                                              \
void NAME(void* arg, int rb, int re, int tid) {                                                       \
    (void) tid;                                                                                       \
    const jam_mm_job* J = (const jam_mm_job*) arg;                                                    \
    const uint16_t* W = (const uint16_t*) J->a;                                                       \
    const float* A = (const float*) J->b;                                                             \
    float* C = (float*) J->c;                                                                         \
    assert(J->k % 16 == 0);   /* whole vectors, no tail */                                           \
    const int n = J->n, k = J->k, ldw = J->lda, ldb = J->ldb, ldc = J->ldc;                           \
    int i = rb;                                                                                       \
    if (n == 1) {                                                                                     \
        for (; i + 4 <= re; i += 4) {                                                                 \
            const uint16_t* w0 = W + (size_t)(i + 0) * ldw;                                           \
            const uint16_t* w1 = W + (size_t)(i + 1) * ldw;                                           \
            const uint16_t* w2 = W + (size_t)(i + 2) * ldw;                                           \
            const uint16_t* w3 = W + (size_t)(i + 3) * ldw;                                           \
            float32x4_t f0 = vdupq_n_f32(0), f1 = vdupq_n_f32(0);                                     \
            float32x4_t f2 = vdupq_n_f32(0), f3 = vdupq_n_f32(0);                                     \
            for (int e = 0; e < k; e += 8) {                                                          \
                const float32x4_t a0 = vld1q_f32(A + e), a1 = vld1q_f32(A + e + 4);                   \
                uint16x8_t u;                                                                         \
                u = vld1q_u16(w0 + e); f0 = vfmaq_f32(vfmaq_f32(f0, WLO(u), a0), WHI(u), a1);         \
                u = vld1q_u16(w1 + e); f1 = vfmaq_f32(vfmaq_f32(f1, WLO(u), a0), WHI(u), a1);         \
                u = vld1q_u16(w2 + e); f2 = vfmaq_f32(vfmaq_f32(f2, WLO(u), a0), WHI(u), a1);         \
                u = vld1q_u16(w3 + e); f3 = vfmaq_f32(vfmaq_f32(f3, WLO(u), a0), WHI(u), a1);         \
            }                                                                                         \
            C[i + 0] = vaddvq_f32(f0); C[i + 1] = vaddvq_f32(f1);                                     \
            C[i + 2] = vaddvq_f32(f2); C[i + 3] = vaddvq_f32(f3);                                     \
        }                                                                                             \
    }                                                                                                 \
    for (; i < re; ++i) {                                                                             \
        const uint16_t* w = W + (size_t) i * ldw;                                                     \
        int j = 0;                                                                                    \
        for (; j + 2 <= n; j += 2) {                                                                  \
            const float* b0 = A + (size_t) j * ldb;                                                   \
            const float* b1 = b0 + ldb;                                                               \
            float32x4_t f0 = vdupq_n_f32(0), f1 = vdupq_n_f32(0);                                     \
            for (int e = 0; e < k; e += 8) {                                                          \
                uint16x8_t u = vld1q_u16(w + e);                                                      \
                const float32x4_t wl = WLO(u), wh = WHI(u);                                           \
                f0 = vfmaq_f32(vfmaq_f32(f0, wl, vld1q_f32(b0 + e)), wh, vld1q_f32(b0 + e + 4));      \
                f1 = vfmaq_f32(vfmaq_f32(f1, wl, vld1q_f32(b1 + e)), wh, vld1q_f32(b1 + e + 4));      \
            }                                                                                         \
            C[(size_t)(j + 0) * ldc + i] = vaddvq_f32(f0);                                            \
            C[(size_t)(j + 1) * ldc + i] = vaddvq_f32(f1);                                            \
        }                                                                                             \
        for (; j < n; ++j) {                                                                          \
            const float* b0 = A + (size_t) j * ldb;                                                   \
            float32x4_t f = vdupq_n_f32(0);                                                           \
            for (int e = 0; e < k; e += 8) {                                                          \
                uint16x8_t u = vld1q_u16(w + e);                                                      \
                f = vfmaq_f32(vfmaq_f32(f, WLO(u), vld1q_f32(b0 + e)), WHI(u), vld1q_f32(b0 + e + 4)); \
            }                                                                                         \
            C[(size_t) j * ldc + i] = vaddvq_f32(f);                                                  \
        }                                                                                             \
    }                                                                                                 \
}

JAM_DENSE16_BODY(jam_mm_f16_neon, jam_f16w_lo, jam_f16w_hi)
JAM_DENSE16_BODY(jam_mm_bf16_neon, jam_bf16w_lo, jam_bf16w_hi)
