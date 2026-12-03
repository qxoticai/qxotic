/* AVX-512 float kernels - this TU only, built with -mavx512f -mavx512bw -mavx512dq -mavx512vl -mfma
 * -mf16c and never -mavx512vnni: bound at create when ctx->active >= JAM_ISA_AVX512, which includes
 * AVX-512 CPUs without VNNI (Skylake-X): F32 mnpack and packed panels, dense F16/BF16 (the Q8_0 VNNI
 * kernels live in jam_kernels_kquant_avx512.c). C = A @ Bᵀ, F32 (== tinyBLAS's C = Aᵀ·B: k is
 * contiguous on both, each output is a dot of two contiguous k-vectors).
 *
 * Design follows llamafile's tinyBLAS: register-tiled kernels + `mnpack` recursive tile selection so
 * the whole region is covered by register tiles down to 1×1 - no scalar edges. Tiles pre-load the RM
 * A-rows and RN B-rows once per k-step (optimal RM+RN loads), and a 4×4 tile holds 16 acc + 4 + 4 =
 * 24/32 zmm, spill-free. Threading is handled by the engine (it hands each thread a row range); each
 * thread mnpacks [row_begin,row_end) × [0,n). */
#include <assert.h>
#include "jam_internal.h"
#include <stddef.h>
#include <stdint.h>
#include <immintrin.h>

/* Generate gemm_<RM>x<RN>: process every full RM×RN tile in [i0,iend) × [j0,jend). */
#define JAM_GEMM_TILE(RM, RN)                                                                       \
static void gemm_##RM##x##RN(const float* A, long lda, const float* B, long ldb,                   \
                             float* C, long ldc, long i0, long iend, long j0, long jend, long k) {  \
    for (long i = i0; i + RM <= iend; i += RM) {                                                    \
        for (long j = j0; j + RN <= jend; j += RN) {                                                \
            __m512 acc[RN][RM];                                                                     \
            for (int b = 0; b < RN; ++b) for (int a = 0; a < RM; ++a) acc[b][a] = _mm512_setzero_ps(); \
            long t = 0;                                                                             \
            for (; t + 16 <= k; t += 16) {                                                          \
                __m512 av[RM], bv[RN];                                                              \
                for (int a = 0; a < RM; ++a) av[a] = _mm512_loadu_ps(A + (i + a) * lda + t);        \
                for (int b = 0; b < RN; ++b) bv[b] = _mm512_loadu_ps(B + (j + b) * ldb + t);        \
                for (int b = 0; b < RN; ++b) for (int a = 0; a < RM; ++a)                           \
                    acc[b][a] = _mm512_fmadd_ps(av[a], bv[b], acc[b][a]);                           \
            }                                                                                       \
            if (t < k) {                                                                            \
                __mmask16 mk = (__mmask16) ((1u << (k - t)) - 1);                                   \
                __m512 av[RM], bv[RN];                                                              \
                for (int a = 0; a < RM; ++a) av[a] = _mm512_maskz_loadu_ps(mk, A + (i + a) * lda + t); \
                for (int b = 0; b < RN; ++b) bv[b] = _mm512_maskz_loadu_ps(mk, B + (j + b) * ldb + t); \
                for (int b = 0; b < RN; ++b) for (int a = 0; a < RM; ++a)                           \
                    acc[b][a] = _mm512_fmadd_ps(av[a], bv[b], acc[b][a]);                           \
            }                                                                                       \
            for (int b = 0; b < RN; ++b) for (int a = 0; a < RM; ++a)                               \
                C[(size_t)(j + b) * ldc + (i + a)] = _mm512_reduce_add_ps(acc[b][a]);               \
        }                                                                                           \
    }                                                                                               \
}

/* 5x5: 25 acc + 5 A-rows + 1 live B-row = 31 zmm. Per k-step: 10 loads for 25 FMAs - higher
 * flops-per-L2-byte than 4x4 (16 FMAs per 8 loads), which is the difference on Zen 5 where the
 * 4x4 shape sits exactly at the L2 load-bandwidth limit. Mirrors tinyBLAS's AVX-512 tile. */
static void gemm_5x5(const float* A, long lda, const float* B, long ldb,
                     float* C, long ldc, long i0, long iend, long j0, long jend, long k) {
    for (long i = i0; i + 5 <= iend; i += 5) {
        for (long j = j0; j + 5 <= jend; j += 5) {
            __m512 c00 = _mm512_setzero_ps();
            __m512 c01 = c00;
            __m512 c02 = c00;
            __m512 c03 = c00;
            __m512 c04 = c00;
            __m512 c10 = c00;
            __m512 c11 = c00;
            __m512 c12 = c00;
            __m512 c13 = c00;
            __m512 c14 = c00;
            __m512 c20 = c00;
            __m512 c21 = c00;
            __m512 c22 = c00;
            __m512 c23 = c00;
            __m512 c24 = c00;
            __m512 c30 = c00;
            __m512 c31 = c00;
            __m512 c32 = c00;
            __m512 c33 = c00;
            __m512 c34 = c00;
            __m512 c40 = c00;
            __m512 c41 = c00;
            __m512 c42 = c00;
            __m512 c43 = c00;
            __m512 c44 = c00;
            long t = 0;
            for (; t + 16 <= k; t += 16) {
                __m512 a0 = _mm512_loadu_ps(A + (i + 0) * lda + t);
                __m512 a1 = _mm512_loadu_ps(A + (i + 1) * lda + t);
                __m512 a2 = _mm512_loadu_ps(A + (i + 2) * lda + t);
                __m512 a3 = _mm512_loadu_ps(A + (i + 3) * lda + t);
                __m512 a4 = _mm512_loadu_ps(A + (i + 4) * lda + t);
                __m512 b0 = _mm512_loadu_ps(B + (j + 0) * ldb + t);
                c00 = _mm512_fmadd_ps(a0, b0, c00);
                c01 = _mm512_fmadd_ps(a1, b0, c01);
                c02 = _mm512_fmadd_ps(a2, b0, c02);
                c03 = _mm512_fmadd_ps(a3, b0, c03);
                c04 = _mm512_fmadd_ps(a4, b0, c04);
                __m512 b1 = _mm512_loadu_ps(B + (j + 1) * ldb + t);
                c10 = _mm512_fmadd_ps(a0, b1, c10);
                c11 = _mm512_fmadd_ps(a1, b1, c11);
                c12 = _mm512_fmadd_ps(a2, b1, c12);
                c13 = _mm512_fmadd_ps(a3, b1, c13);
                c14 = _mm512_fmadd_ps(a4, b1, c14);
                __m512 b2 = _mm512_loadu_ps(B + (j + 2) * ldb + t);
                c20 = _mm512_fmadd_ps(a0, b2, c20);
                c21 = _mm512_fmadd_ps(a1, b2, c21);
                c22 = _mm512_fmadd_ps(a2, b2, c22);
                c23 = _mm512_fmadd_ps(a3, b2, c23);
                c24 = _mm512_fmadd_ps(a4, b2, c24);
                __m512 b3 = _mm512_loadu_ps(B + (j + 3) * ldb + t);
                c30 = _mm512_fmadd_ps(a0, b3, c30);
                c31 = _mm512_fmadd_ps(a1, b3, c31);
                c32 = _mm512_fmadd_ps(a2, b3, c32);
                c33 = _mm512_fmadd_ps(a3, b3, c33);
                c34 = _mm512_fmadd_ps(a4, b3, c34);
                __m512 b4 = _mm512_loadu_ps(B + (j + 4) * ldb + t);
                c40 = _mm512_fmadd_ps(a0, b4, c40);
                c41 = _mm512_fmadd_ps(a1, b4, c41);
                c42 = _mm512_fmadd_ps(a2, b4, c42);
                c43 = _mm512_fmadd_ps(a3, b4, c43);
                c44 = _mm512_fmadd_ps(a4, b4, c44);
            }
            if (t < k) {
                __mmask16 mk = (__mmask16) ((1u << (k - t)) - 1);
                __m512 a0 = _mm512_maskz_loadu_ps(mk, A + (i + 0) * lda + t);
                __m512 a1 = _mm512_maskz_loadu_ps(mk, A + (i + 1) * lda + t);
                __m512 a2 = _mm512_maskz_loadu_ps(mk, A + (i + 2) * lda + t);
                __m512 a3 = _mm512_maskz_loadu_ps(mk, A + (i + 3) * lda + t);
                __m512 a4 = _mm512_maskz_loadu_ps(mk, A + (i + 4) * lda + t);
                __m512 b0 = _mm512_maskz_loadu_ps(mk, B + (j + 0) * ldb + t);
                c00 = _mm512_fmadd_ps(a0, b0, c00);
                c01 = _mm512_fmadd_ps(a1, b0, c01);
                c02 = _mm512_fmadd_ps(a2, b0, c02);
                c03 = _mm512_fmadd_ps(a3, b0, c03);
                c04 = _mm512_fmadd_ps(a4, b0, c04);
                __m512 b1 = _mm512_maskz_loadu_ps(mk, B + (j + 1) * ldb + t);
                c10 = _mm512_fmadd_ps(a0, b1, c10);
                c11 = _mm512_fmadd_ps(a1, b1, c11);
                c12 = _mm512_fmadd_ps(a2, b1, c12);
                c13 = _mm512_fmadd_ps(a3, b1, c13);
                c14 = _mm512_fmadd_ps(a4, b1, c14);
                __m512 b2 = _mm512_maskz_loadu_ps(mk, B + (j + 2) * ldb + t);
                c20 = _mm512_fmadd_ps(a0, b2, c20);
                c21 = _mm512_fmadd_ps(a1, b2, c21);
                c22 = _mm512_fmadd_ps(a2, b2, c22);
                c23 = _mm512_fmadd_ps(a3, b2, c23);
                c24 = _mm512_fmadd_ps(a4, b2, c24);
                __m512 b3 = _mm512_maskz_loadu_ps(mk, B + (j + 3) * ldb + t);
                c30 = _mm512_fmadd_ps(a0, b3, c30);
                c31 = _mm512_fmadd_ps(a1, b3, c31);
                c32 = _mm512_fmadd_ps(a2, b3, c32);
                c33 = _mm512_fmadd_ps(a3, b3, c33);
                c34 = _mm512_fmadd_ps(a4, b3, c34);
                __m512 b4 = _mm512_maskz_loadu_ps(mk, B + (j + 4) * ldb + t);
                c40 = _mm512_fmadd_ps(a0, b4, c40);
                c41 = _mm512_fmadd_ps(a1, b4, c41);
                c42 = _mm512_fmadd_ps(a2, b4, c42);
                c43 = _mm512_fmadd_ps(a3, b4, c43);
                c44 = _mm512_fmadd_ps(a4, b4, c44);
            }
            C[(size_t)(j + 0) * ldc + (i + 0)] = _mm512_reduce_add_ps(c00);
            C[(size_t)(j + 0) * ldc + (i + 1)] = _mm512_reduce_add_ps(c01);
            C[(size_t)(j + 0) * ldc + (i + 2)] = _mm512_reduce_add_ps(c02);
            C[(size_t)(j + 0) * ldc + (i + 3)] = _mm512_reduce_add_ps(c03);
            C[(size_t)(j + 0) * ldc + (i + 4)] = _mm512_reduce_add_ps(c04);
            C[(size_t)(j + 1) * ldc + (i + 0)] = _mm512_reduce_add_ps(c10);
            C[(size_t)(j + 1) * ldc + (i + 1)] = _mm512_reduce_add_ps(c11);
            C[(size_t)(j + 1) * ldc + (i + 2)] = _mm512_reduce_add_ps(c12);
            C[(size_t)(j + 1) * ldc + (i + 3)] = _mm512_reduce_add_ps(c13);
            C[(size_t)(j + 1) * ldc + (i + 4)] = _mm512_reduce_add_ps(c14);
            C[(size_t)(j + 2) * ldc + (i + 0)] = _mm512_reduce_add_ps(c20);
            C[(size_t)(j + 2) * ldc + (i + 1)] = _mm512_reduce_add_ps(c21);
            C[(size_t)(j + 2) * ldc + (i + 2)] = _mm512_reduce_add_ps(c22);
            C[(size_t)(j + 2) * ldc + (i + 3)] = _mm512_reduce_add_ps(c23);
            C[(size_t)(j + 2) * ldc + (i + 4)] = _mm512_reduce_add_ps(c24);
            C[(size_t)(j + 3) * ldc + (i + 0)] = _mm512_reduce_add_ps(c30);
            C[(size_t)(j + 3) * ldc + (i + 1)] = _mm512_reduce_add_ps(c31);
            C[(size_t)(j + 3) * ldc + (i + 2)] = _mm512_reduce_add_ps(c32);
            C[(size_t)(j + 3) * ldc + (i + 3)] = _mm512_reduce_add_ps(c33);
            C[(size_t)(j + 3) * ldc + (i + 4)] = _mm512_reduce_add_ps(c34);
            C[(size_t)(j + 4) * ldc + (i + 0)] = _mm512_reduce_add_ps(c40);
            C[(size_t)(j + 4) * ldc + (i + 1)] = _mm512_reduce_add_ps(c41);
            C[(size_t)(j + 4) * ldc + (i + 2)] = _mm512_reduce_add_ps(c42);
            C[(size_t)(j + 4) * ldc + (i + 3)] = _mm512_reduce_add_ps(c43);
            C[(size_t)(j + 4) * ldc + (i + 4)] = _mm512_reduce_add_ps(c44);
        }
    }
}

JAM_GEMM_TILE(4,4) JAM_GEMM_TILE(4,2) JAM_GEMM_TILE(4,1)
JAM_GEMM_TILE(2,4) JAM_GEMM_TILE(2,2) JAM_GEMM_TILE(2,1)
JAM_GEMM_TILE(1,4) JAM_GEMM_TILE(1,2) JAM_GEMM_TILE(1,1)

/* tinyBLAS-style mnpack: pick the largest tile (5x5, else from {4,2,1}²) that fits the remaining M,N; process
 * its full-tile block; recurse on the row remainder then the column remainder. Bottoms out at 1×1. */
static void mnpack(const float* A, long lda, const float* B, long ldb, float* C, long ldc,
                   long i0, long iend, long j0, long jend, long k) {
    long mrem = iend - i0, nrem = jend - j0;
    if (mrem <= 0 || nrem <= 0) return;
    long mc = mrem >= 5 ? 5 : mrem >= 4 ? 4 : mrem >= 2 ? 2 : 1;
    long nc = nrem >= 5 ? 5 : nrem >= 4 ? 4 : nrem >= 2 ? 2 : 1;
    if (mc == 5 && nc != 5) mc = 4;   /* only the 5x5 pairing exists; degrade to the 4-ladder */
    if (nc == 5 && mc != 5) nc = 4;

    switch (mc * 10 + nc) {
        case 55: gemm_5x5(A,lda,B,ldb,C,ldc,i0,iend,j0,jend,k); break;
        case 44: gemm_4x4(A,lda,B,ldb,C,ldc,i0,iend,j0,jend,k); break;
        case 42: gemm_4x2(A,lda,B,ldb,C,ldc,i0,iend,j0,jend,k); break;
        case 41: gemm_4x1(A,lda,B,ldb,C,ldc,i0,iend,j0,jend,k); break;
        case 24: gemm_2x4(A,lda,B,ldb,C,ldc,i0,iend,j0,jend,k); break;
        case 22: gemm_2x2(A,lda,B,ldb,C,ldc,i0,iend,j0,jend,k); break;
        case 21: gemm_2x1(A,lda,B,ldb,C,ldc,i0,iend,j0,jend,k); break;
        case 14: gemm_1x4(A,lda,B,ldb,C,ldc,i0,iend,j0,jend,k); break;
        case 12: gemm_1x2(A,lda,B,ldb,C,ldc,i0,iend,j0,jend,k); break;
        default: gemm_1x1(A,lda,B,ldb,C,ldc,i0,iend,j0,jend,k); break;
    }
    long mp = i0 + mrem / mc * mc;   /* last full-tile row boundary */
    long np = j0 + nrem / nc * nc;   /* last full-tile col boundary */
    mnpack(A,lda,B,ldb,C,ldc, mp, iend, j0, np,  k);   /* remainder rows × done cols */
    mnpack(A,lda,B,ldb,C,ldc, i0, iend, np, jend, k);  /* remainder cols × all rows */
}

/* Row-range kernel (jam_job_fn): the engine pool hands each thread output rows [row_begin,row_end).
 * We block the N (activation-column) loop into panels whose k-vectors fit most of L3: B (activations)
 * stays L3-resident and is re-read per M-tile from there, while A (the WEIGHTS - the far larger
 * operand in LLM shapes) streams from DRAM exactly once per panel. The old ~half-L2 panel had that
 * backwards: with ~10 panels the whole multi-GB weight matrix was re-streamed 10x, which is why F32
 * prefill sat at ~half of llama.cpp. Panel width stays a multiple of the 4-wide register tile. */
void jam_mm_f32_avx512(void* arg, int row_begin, int row_end, int tid) {
    (void) tid;
    const jam_mm_job* J = (const jam_mm_job*) arg;
    long k = J->k;
    /* ponytail: one 24 MiB panel for every CPU, about 3/4 of a desktop Zen or Intel L3; derive it
     * from the cache size if a CPU with a much smaller L3 measures slower */
    const long panel_bytes = 24576 * 1024L;
    long nc = panel_bytes / (k * (long) sizeof(float));    /* cols whose k-vectors fill the panel */
    nc &= ~3L;                                             /* align to the register-tile width */
    if (nc < 4) nc = 4;
    for (long jc = 0; jc < J->n; jc += nc) {
        long jend = jc + nc < J->n ? jc + nc : J->n;
        mnpack((const float*) J->a, J->lda, (const float*) J->b, J->ldb, (float*) J->c, J->ldc,
               row_begin, row_end, jc, jend, k);
    }
}


/* ======================= packed-panel F32 (BLIS-style microkernel) =======================
 * The vector-along-k tiles above are load-bound: every FMA consumes two fresh k-vectors, so the
 * shape saturates L2/L3 long before the FMA ports. This path restructures F32 into the classic
 * GEMM form: activations are TRANSPOSED once into token-major panels (xp[panel][t][32 tokens]),
 * and the microkernel broadcasts 8 weight scalars per k-element against 2 panel vectors -
 * 16 FMAs per ~10 load-uops, all panel traffic L2-resident (32 tokens x k x 4B <= 256KB @ k=2048).
 * Weights stream row-major (8 sequential streams, prefetcher-friendly). Output goes through a
 * small stack tile then scalar stores (amortized over the whole k loop). */

/* phase 1: transpose activation token-panels of 32 into xp. One task per panel. */
void jam_f32_pack_avx512(void* arg, int pb, int pe, int tid) {
    (void) tid;
    const jam_f32p_job* J = (const jam_f32p_job*) arg;
    const float* X = J->x;
    const long k = J->k, ldx = J->ldx;
    const int n = J->n;
    for (int p = pb; p < pe; p++) {
        float* out = J->xp + (size_t) p * 32 * k;   /* panel layout: [t][32] */
        int j0 = p * 32;
        int cols = n - j0 < 32 ? n - j0 : 32;
        /* column-at-a-time scatter: each source row is read sequentially (streams well); the
         * strided stores land in the L2-resident panel. The pack touches n*k floats ONCE against
         * a k-deep reuse in phase 2 - not worth an in-register transpose. */
        for (int j = 0; j < cols; j++) {
            const float* xs = X + (size_t)(j0 + j) * ldx;
            float* o = out + j;
            for (long t = 0; t < k; t++) o[(size_t) t * 32] = xs[t];
        }
        for (int j = cols; j < 32; j++) {
            float* o = out + j;
            for (long t = 0; t < k; t++) o[(size_t) t * 32] = 0.f;
        }
    }
}

/* phase 2: 8 weight rows x one 32-token panel; 16 accumulators, broadcast-FMA at full port rate.
 * WT is the weight element type; W(a, t) reads row a's element t as a float, after STAGE(t). */
#define JAM_PACKED8(NAME, WT, STAGE, W)                                                               \
void NAME(void* arg, int rb, int re, int tid) {                                                       \
    (void) tid;                                                                                        \
    const jam_f32p_job* J = (const jam_f32p_job*) arg;                                                 \
    const WT* Wm = (const WT*) J->w;                                                                   \
    float* C = (float*) J->c;                                                                          \
    const long ldw = J->ldw, ldc = J->ldc, k = J->k;                                                   \
    const int n = J->n, npanels = (n + 31) / 32;                                                       \
    float wt[8][16] __attribute__((aligned(64))); (void) wt;                                           \
    for (int p = 0; p < npanels; p++) {                                                                \
        const float* xp = J->xp + (size_t) p * 32 * k;                                                 \
        int j0 = p * 32;                                                                               \
        int cols = n - j0 < 32 ? n - j0 : 32;                                                          \
        int r = rb;                                                                                    \
        for (; r + 8 <= re; r += 8) {                                                                  \
            const WT* w[8];                                                                            \
            for (int a = 0; a < 8; ++a) w[a] = Wm + (size_t)(r + a) * ldw;                             \
            __m512 c0a = _mm512_setzero_ps(), c0b = c0a, c1a = c0a, c1b = c0a,                         \
                   c2a = c0a, c2b = c0a, c3a = c0a, c3b = c0a,                                         \
                   c4a = c0a, c4b = c0a, c5a = c0a, c5b = c0a,                                         \
                   c6a = c0a, c6b = c0a, c7a = c0a, c7b = c0a;                                         \
            for (long t = 0; t < k; t++) {                                                             \
                STAGE(t);                                                                              \
                __m512 xa = _mm512_loadu_ps(xp + (size_t) t * 32);                                     \
                __m512 xb = _mm512_loadu_ps(xp + (size_t) t * 32 + 16);                                \
                __m512 b0 = _mm512_set1_ps(W(0, t)), b1 = _mm512_set1_ps(W(1, t));                     \
                c0a = _mm512_fmadd_ps(b0, xa, c0a); c0b = _mm512_fmadd_ps(b0, xb, c0b);                \
                c1a = _mm512_fmadd_ps(b1, xa, c1a); c1b = _mm512_fmadd_ps(b1, xb, c1b);                \
                __m512 b2 = _mm512_set1_ps(W(2, t)), b3 = _mm512_set1_ps(W(3, t));                     \
                c2a = _mm512_fmadd_ps(b2, xa, c2a); c2b = _mm512_fmadd_ps(b2, xb, c2b);                \
                c3a = _mm512_fmadd_ps(b3, xa, c3a); c3b = _mm512_fmadd_ps(b3, xb, c3b);                \
                __m512 b4 = _mm512_set1_ps(W(4, t)), b5 = _mm512_set1_ps(W(5, t));                     \
                c4a = _mm512_fmadd_ps(b4, xa, c4a); c4b = _mm512_fmadd_ps(b4, xb, c4b);                \
                c5a = _mm512_fmadd_ps(b5, xa, c5a); c5b = _mm512_fmadd_ps(b5, xb, c5b);                \
                __m512 b6 = _mm512_set1_ps(W(6, t)), b7 = _mm512_set1_ps(W(7, t));                     \
                c6a = _mm512_fmadd_ps(b6, xa, c6a); c6b = _mm512_fmadd_ps(b6, xb, c6b);                \
                c7a = _mm512_fmadd_ps(b7, xa, c7a); c7b = _mm512_fmadd_ps(b7, xb, c7b);                \
            }                                                                                          \
            float tile[8][32] __attribute__((aligned(64)));                                            \
            _mm512_store_ps(tile[0], c0a); _mm512_store_ps(tile[0] + 16, c0b);                         \
            _mm512_store_ps(tile[1], c1a); _mm512_store_ps(tile[1] + 16, c1b);                         \
            _mm512_store_ps(tile[2], c2a); _mm512_store_ps(tile[2] + 16, c2b);                         \
            _mm512_store_ps(tile[3], c3a); _mm512_store_ps(tile[3] + 16, c3b);                         \
            _mm512_store_ps(tile[4], c4a); _mm512_store_ps(tile[4] + 16, c4b);                         \
            _mm512_store_ps(tile[5], c5a); _mm512_store_ps(tile[5] + 16, c5b);                         \
            _mm512_store_ps(tile[6], c6a); _mm512_store_ps(tile[6] + 16, c6b);                         \
            _mm512_store_ps(tile[7], c7a); _mm512_store_ps(tile[7] + 16, c7b);                         \
            for (int j = 0; j < cols; j++) {                                                           \
                float* o = C + (size_t)(j0 + j) * ldc + r;                                             \
                for (int a = 0; a < 8; ++a) o[a] = tile[a][j];                                         \
            }                                                                                          \
        }                                                                                              \
        for (; r < re; r++) {           /* row tail: 1 x 32, all 8 row slots on the one row */      \
            const WT* w[8];                                                                            \
            for (int a = 0; a < 8; ++a) w[a] = Wm + (size_t) r * ldw;                                  \
            __m512 ca = _mm512_setzero_ps(), cb = ca;                                                  \
            for (long t = 0; t < k; t++) {                                                             \
                STAGE(t);                                                                              \
                __m512 b = _mm512_set1_ps(W(0, t));                                                    \
                ca = _mm512_fmadd_ps(b, _mm512_loadu_ps(xp + (size_t) t * 32), ca);                    \
                cb = _mm512_fmadd_ps(b, _mm512_loadu_ps(xp + (size_t) t * 32 + 16), cb);               \
            }                                                                                          \
            float tile[32] __attribute__((aligned(64)));                                               \
            _mm512_store_ps(tile, ca); _mm512_store_ps(tile + 16, cb);                                 \
            for (int j = 0; j < cols; j++) C[(size_t)(j0 + j) * ldc + r] = tile[j];                    \
        }                                                                                              \
    }                                                                                                  \
}
#define JAM_F32_STAGE(t) ((void) 0)
#define JAM_F32_W(a, t)  w[a][t]
JAM_PACKED8(jam_mm_f32p_avx512, float, JAM_F32_STAGE, JAM_F32_W)

/* ---- F16 / BF16 DENSE weight @ F32 -> F32. 4×4 register
 * tile, 16-wide; the weight is converted to f32 on the fly (cvtph for F16, <<16 for BF16). Output is
 * token-major C[s*ldc + r] - already jam's layout. k must be a multiple of 16 (else the generic floor). */
static inline __m512 jam_loadw_f16(const uint16_t* p)  { return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) p)); }
static inline __m512 jam_loadw_bf16(const uint16_t* p) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) p)), 16)); }

#define JAM_DENSE(NAME, LOADW)                                                                         \
void NAME(void* arg, int rb, int re, int tid) {                                                       \
    (void) tid;                                                                                        \
    const jam_mm_job* J = (const jam_mm_job*) arg;                                                     \
    const uint16_t* W = (const uint16_t*) J->a;                                                        \
    const float* X = (const float*) J->b;                                                              \
    float* C = (float*) J->c;                                                                          \
    assert(J->k % 16 == 0);   /* whole vectors, no tail */                                            \
    const int ldw = J->lda, ldx = J->ldb, ldc = J->ldc, n = J->n, k = J->k;                           \
    int r = rb;                                                                                        \
    for (; r + 4 <= re; r += 4) {                                                                      \
        const uint16_t *w0=W+(int64_t)r*ldw,*w1=w0+ldw,*w2=w1+ldw,*w3=w2+ldw;                          \
        int s = 0;                                                                                     \
        for (; s + 4 <= n; s += 4) {                                                                   \
            const float *x0=X+(int64_t)s*ldx,*x1=x0+ldx,*x2=x1+ldx,*x3=x2+ldx;                         \
            __m512 a00=_mm512_setzero_ps(),a01=a00,a02=a00,a03=a00, a10=a00,a11=a00,a12=a00,a13=a00,   \
                   a20=a00,a21=a00,a22=a00,a23=a00, a30=a00,a31=a00,a32=a00,a33=a00;                   \
            for (int t = 0; t < k; t += 16) {                                                          \
                __m512 wv0=LOADW(w0+t),wv1=LOADW(w1+t),wv2=LOADW(w2+t),wv3=LOADW(w3+t);                \
                __m512 xv0=_mm512_loadu_ps(x0+t),xv1=_mm512_loadu_ps(x1+t),xv2=_mm512_loadu_ps(x2+t),xv3=_mm512_loadu_ps(x3+t); \
                a00=_mm512_fmadd_ps(wv0,xv0,a00);a01=_mm512_fmadd_ps(wv1,xv0,a01);a02=_mm512_fmadd_ps(wv2,xv0,a02);a03=_mm512_fmadd_ps(wv3,xv0,a03); \
                a10=_mm512_fmadd_ps(wv0,xv1,a10);a11=_mm512_fmadd_ps(wv1,xv1,a11);a12=_mm512_fmadd_ps(wv2,xv1,a12);a13=_mm512_fmadd_ps(wv3,xv1,a13); \
                a20=_mm512_fmadd_ps(wv0,xv2,a20);a21=_mm512_fmadd_ps(wv1,xv2,a21);a22=_mm512_fmadd_ps(wv2,xv2,a22);a23=_mm512_fmadd_ps(wv3,xv2,a23); \
                a30=_mm512_fmadd_ps(wv0,xv3,a30);a31=_mm512_fmadd_ps(wv1,xv3,a31);a32=_mm512_fmadd_ps(wv2,xv3,a32);a33=_mm512_fmadd_ps(wv3,xv3,a33); \
            }                                                                                          \
            float *o0=C+(int64_t)s*ldc+r,*o1=o0+ldc,*o2=o1+ldc,*o3=o2+ldc;                             \
            o0[0]=_mm512_reduce_add_ps(a00);o0[1]=_mm512_reduce_add_ps(a01);o0[2]=_mm512_reduce_add_ps(a02);o0[3]=_mm512_reduce_add_ps(a03); \
            o1[0]=_mm512_reduce_add_ps(a10);o1[1]=_mm512_reduce_add_ps(a11);o1[2]=_mm512_reduce_add_ps(a12);o1[3]=_mm512_reduce_add_ps(a13); \
            o2[0]=_mm512_reduce_add_ps(a20);o2[1]=_mm512_reduce_add_ps(a21);o2[2]=_mm512_reduce_add_ps(a22);o2[3]=_mm512_reduce_add_ps(a23); \
            o3[0]=_mm512_reduce_add_ps(a30);o3[1]=_mm512_reduce_add_ps(a31);o3[2]=_mm512_reduce_add_ps(a32);o3[3]=_mm512_reduce_add_ps(a33); \
        }                                                                                              \
        for (; s < n; s++) {                                                                           \
            const float* xs = X+(int64_t)s*ldx;                                                        \
            __m512 b0=_mm512_setzero_ps(),b1=b0,b2=b0,b3=b0;                                           \
            for (int t=0;t<k;t+=16){ __m512 xv=_mm512_loadu_ps(xs+t);                                  \
                b0=_mm512_fmadd_ps(LOADW(w0+t),xv,b0);b1=_mm512_fmadd_ps(LOADW(w1+t),xv,b1);           \
                b2=_mm512_fmadd_ps(LOADW(w2+t),xv,b2);b3=_mm512_fmadd_ps(LOADW(w3+t),xv,b3); }         \
            float* o=C+(int64_t)s*ldc+r;                                                               \
            o[0]=_mm512_reduce_add_ps(b0);o[1]=_mm512_reduce_add_ps(b1);o[2]=_mm512_reduce_add_ps(b2);o[3]=_mm512_reduce_add_ps(b3); \
        }                                                                                              \
    }                                                                                                  \
    for (; r < re; r++) {                                                                              \
        const uint16_t* w = W+(int64_t)r*ldw;                                                          \
        for (int s = 0; s < n; s++) {                                                                  \
            const float* xs = X+(int64_t)s*ldx;                                                        \
            __m512 acc=_mm512_setzero_ps();                                                            \
            for (int t=0;t<k;t+=16) acc=_mm512_fmadd_ps(LOADW(w+t), _mm512_loadu_ps(xs+t), acc);       \
            C[(int64_t)s*ldc+r]=_mm512_reduce_add_ps(acc);                                             \
        }                                                                                              \
    }                                                                                                  \
}
JAM_DENSE(jam_mm_f16_avx512,  jam_loadw_f16)
JAM_DENSE(jam_mm_bf16_avx512, jam_loadw_bf16)

/* packed-panel F16 over the F32 panels: every 16 k-elements, the 8 rows widen into a stack tile
 * (vcvtph2ps is exact) that the broadcasts read. k must be a multiple of 16. */
#define JAM_F16_STAGE(t) if (((t) & 15) == 0) for (int a = 0; a < 8; ++a) \
                             _mm512_store_ps(wt[a], jam_loadw_f16(w[a] + (t)))
#define JAM_F16_W(a, t)  wt[a][(t) & 15]
JAM_PACKED8(jam_mm_f16p_avx512, uint16_t, JAM_F16_STAGE, JAM_F16_W)
