#ifndef JAM_INTERNAL_H
#define JAM_INTERNAL_H

#include "jam.h"
#include <float.h>    /* FLT_MAX */
#include <stddef.h>   /* size_t */
#include <stdint.h>   /* int8_t / int32_t */
#include <stdlib.h>
#include <string.h>

/* Below this, 127/amax or 1/(amax/127) overflows float to +INF; treat the block as zero. */
#define JAM_Q8_AMAX_MIN (128.0f / FLT_MAX)

/* Internal names for the int32_t values jam.h passes, saying what each one holds. */
typedef int32_t jam_status;   /* JAM_OK or a JAM_E* code */
typedef int32_t jam_dtype;    /* a JAM_F32 ... type, possibly | JAM_PACKED */
typedef int32_t jam_isa;      /* a JAM_ISA_* level */

/* A row-range kernel: rows [begin, end) of the job on participant tid. jam's own pool runs it
 * directly; a host's jam_parallel_fn runs it through an adapter in jam.c. */
typedef void (*jam_job_fn)(void* job, int begin, int end, int tid);

/* Sets this thread's jam_last_error and returns code (jam.c). */
jam_status jam_fail(jam_status code, const char* fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

/* A 32-bit read at any alignment: GGUF blocks put their payload at odd offsets. One mov either way. */
static inline int32_t jam_load32(const void* p) { int32_t v; memcpy(&v, p, 4); return v; }

/* Portable 64-byte-aligned alloc/free. POSIX uses C11 aligned_alloc (size rounded up to a multiple of the
 * alignment, as C11 requires) freed with free(); Windows uses _aligned_malloc, which MUST pair with
 * _aligned_free (never free()). Only the VNNI repack scratch (qs/dw/mw) needs alignment. */
#if defined(_WIN32)
#  include <malloc.h>
static inline void* jam_aligned_alloc(size_t align, size_t size) { return _aligned_malloc(size, align); }
static inline void  jam_aligned_free(void* p) { _aligned_free(p); }
#else
static inline void* jam_aligned_alloc(size_t align, size_t size) {
    return aligned_alloc(align, (size + align - 1) & ~(align - 1));
}
static inline void  jam_aligned_free(void* p) { free(p); }
#endif

/* ---- internal thread pool (used when the host supplies no parallel callback) ---- */
typedef struct jam_pool jam_pool;
jam_pool* jam_pool_create(int nthreads);   /* nthreads participants including the submitter */
void      jam_pool_destroy(jam_pool* pool);
void      jam_pool_parallel_for(jam_pool* pool, int n, jam_job_fn fn, void* arg);  /* blocks till done */

/* Per-worker weight-repack scratch of the prefill bands. One per pool worker, indexed by jam tid.
 * qs holds the repacked codes (the AVX-512 band keeps its scales there too: JAM_BAND32_BLOB bytes per
 * 16-row group per 256 elements); dw / mw are the 8-row bands' float scales and corrections. */
typedef struct { uint8_t* qs; float* dw; float* mw; int cap_blocks; } jam_repack;

/* For asserts: no code is -128. The x86 int8 kernels negate an activation code where the weight is negative (psignb, the
 * abs/sign fold), and -128 has no negation: a requant maps [-amax, amax] onto -127..127 and never emits it. */
static inline int jam_codes_negatable(const int8_t* q, int n) {
    for (int i = 0; i < n; ++i) if (q[i] == -128) return 0;
    return 1;
}
#define JAM_BAND32_BLOB 5568

/* Per-4-row-group byte size of the packed weight layouts (jam.h JAM_PACK_ABI); 0 = not packable.
 * The ONE C-side source for these formulas (jam.c dispatch + the Metal router both use it). */
#ifdef __cplusplus
extern "C" size_t jam_pack_group_bytes(jam_dtype dt, int k);
#else
size_t jam_pack_group_bytes(jam_dtype dt, int k);
#endif

/* The 256-element K-quants share one dispatch path (dispatch_kquant); they differ only in a few values.
 * The ISA-bound int8 kernel (set per ISA at create) lives in ctx->kq[], indexed by jam_kq; the
 * compile-time ones (band kernel, block bytes, float floor) are jam.c's kquant_info[]. */
enum jam_kq { JAM_KQ_Q4K, JAM_KQ_Q5K, JAM_KQ_Q6K, JAM_KQ_N };

struct jam_context {
    jam_parallel_fn  parallel;       /* host executor; if set, takes precedence over ipool */
    void*            parallel_user;  /* passed back to parallel */
    unsigned         fork_gen;       /* the fork generation it was made in: a forked child refuses it */
    jam_pool*        ipool;          /* jam-owned pool (NULL if a host executor was supplied) */
    int              threads;        /* participants; with a host executor, the number of slot values it may pass */
    _Atomic int      bad_slot;       /* a host task arrived with a slot >= threads: the call fails with EINVAL */
    jam_isa          active;         /* the bound ISA level (reported by jam_context_isa) */
    _Atomic int      busy;           /* serial-stream guard: jam_mm try-acquires (1 exchange); else EBUSY */
    jam_job_fn       f32_kernel;     /* best F32 row-range kernel for `active`, resolved at create */
    jam_job_fn       q8_kernel;      /* best Q8_0 matmul (phase 2); NULL -> generic. Resolved at create
                                       * by explicit feature check - AVX-VNNI is orthogonal to the ladder. */
    jam_job_fn       q8_decode_kernel; /* Q8_0 n==1 override. On i8mm ARM this stays single-stream SDOT:
                                         * SMMLA's two-dimensional tile cannot help a one-column GEMV. */
    jam_job_fn       mxfp4_kernel;   /* best MXFP4 matmul; NULL -> generic (float). Same int8 pipeline. */
    jam_job_fn       mxfp4_decode_kernel; /* MXFP4 n==1 override; direct-layout 4x1 SDOT on ARM. */
    jam_job_fn       nvfp4_kernel;   /* best NVFP4 matmul; NULL -> generic (float). Same int8 pipeline. */
    jam_job_fn       q1_0_kernel;    /* best Q1_0 (1-bit sign) matmul; NULL -> q1_0_floor (float). Int8 pipeline. */
    jam_job_fn       q1_0_floor;     /* Q1_0 float floor (generic, or the SSE3 tile with the same results) */
    jam_job_fn       lowbit_kernel;  /* best Q2_0/PQ2_0/PTQ1_0 matmul; NULL -> the generic float floor. Int8 pipeline. */
    jam_job_fn       q4_0_kernel;    /* best Q4_0 matmul; NULL -> generic. Same int8 pipeline. */
    jam_job_fn       q5_0_kernel;    /* best Q5_0 matmul; NULL -> generic. Same int8 pipeline. */
    jam_job_fn       q5_0_decode_kernel; /* Q5_0 n==1 override (ARM keeps SDOT where I8MM tiles prefill) */
    jam_job_fn       q4_0_decode_kernel; /* Q4_0 n==1 override; direct-layout 4x1 SDOT on ARM. */
    jam_job_fn       band8[JAM_Q1_0 + 1]; /* the ARM prefill band by weight dtype (n >= JAM_VNNI_MIN_SEQ),
                                           * jam_band8_neon.inc; NULL -> the row kernels above */
    jam_job_fn       kq[JAM_KQ_N];   /* Q4_K/Q5_K/Q6_K ISA-bound int8 kernel; consts in kquant_info[] */
    jam_job_fn       kq_decode[JAM_KQ_N]; /* n==1 overrides: 4-row shared-activation GEMVs on ARM */
    jam_job_fn       dense_f16_kernel;   /* F16 dense (k%16==0); NULL -> generic floor */
    jam_job_fn       dense_f32_kernel;   /* row-blocked dense F32 (avx2, k%8==0); NULL where mnpack wins (avx512) */
    jam_job_fn       dense_bf16_kernel;  /* BF16 dense (k%16==0); NULL -> generic floor */
    jam_job_fn       bf16z_kernel;       /* AVX512-BF16 vdpbf16ps tile (k%32==0); NULL -> dense_bf16 */
    jam_job_fn       bf16z_cvt;          /* its phase 1: F32 activations -> bf16 scratch */
    jam_job_fn       bf16zp_kernel;      /* packed-panel vdpbf16ps microkernel (k%2==0, n>=8) */
    jam_job_fn       bf16zp_pack;        /* its phase 1: convert+transpose into token panels */

    /* Q8_0 VNNI activation-requant scratch (context-owned, grown lazily). The busy guard makes one
     * jam_mm at a time its only user. The generic path needs none of it. */
    void*  q_aq;   size_t q_aq_cap;   /* int8 [n*k] requantized activations */
    void*  q_ad;   size_t q_d_cap;   /* float [n*nb] per-block scales (q_asum shares this cap) */
    void*  q_asum;                    /* float [n*nb] per-block Σ int8 acts (K-quant min term) */

    /* BF16 activation-conversion scratch (vdpbf16ps path) - same serial-stream contract as q_aq. */
    void*  bf_x;   size_t bf_x_cap;   /* bf16 [n*k] converted activations */
    void*  f32_xp; size_t f32_xp_cap; /* f32 [npanels*32*k] transposed activation panels */
    jam_job_fn f32p_kernel, f32p_pack;  /* packed-panel F32 path (avx512); NULL -> mnpack */
    jam_job_fn f16p_kernel;             /* packed-panel F16 over the F32 panels (avx512) */

    void*  metal;                    /* jam_metal* GPU backend, or NULL. Routes before the CPU. */

    /* K-quant scratch (Q4_K...): s8 activations (xq/dx/xsum) + per-worker weight repack. Context-owned,
     * grown lazily; serial-stream only (same contract as the Q8 requant scratch). */
    int8_t* kq_xq;  size_t kq_xq_cap;
    float*  kq_dx;  size_t kq_dx_cap;     /* xsum cap = 2*kq_dx_cap */
    float*  kq_xsum;
    jam_repack* kq_repack; int kq_repack_n;
    int     avx512_vnni;                  /* the CPU runs the AVX-512-VNNI kernels */
};

/* A matmul job handed to the row-range kernels. The kernel computes output rows [begin, end).
 * Matches jam_job_fn, so the pool runs it directly. */
typedef struct {
    const void* a; int at; int lda;
    const void* b; int bt; int ldb;
    void*       c; int ct; int ldc;
    int n, k;
} jam_mm_job;

/* Portable-C floor - always built, always available. Per-ISA kernels (jam_kernels_avx2.c,
 * jam_kernels_avx512.c, jam_kernels_neon.c, ...) live in their own TUs compiled
 * with their -m flags and bound at create; this scalar one is the fallback and the reference. */
void jam_mm_f32_generic(void* job, int row_begin, int row_end, int tid);

#ifdef JAM_HAVE_AVX2
void jam_mm_f32_avx2(void* job, int row_begin, int row_end, int tid);
void jam_mm_f32d_avx2(void* job, int row_begin, int row_end, int tid);       /* F32 dense, row-blocked 3x4 tile */
void jam_mm_f16_avx2(void* job, int row_begin, int row_end, int tid);       /* F16 dense, avx2 2×4 tile */
void jam_mm_bf16_avx2(void* job, int row_begin, int row_end, int tid);      /* BF16 dense, avx2 2×4 tile */
#endif
/* The packed-panel F32/BF16 kernels' row tile: slices start on these bounds (jam_run_tiles). */
#define JAM_PACKED_ROWS 8
#ifdef JAM_HAVE_AVX512
void jam_mm_f32_avx512(void* job, int row_begin, int row_end, int tid);
void jam_mm_f16_avx512(void* job, int row_begin, int row_end, int tid);     /* F16 dense, 4×4 tile */
void jam_mm_bf16_avx512(void* job, int row_begin, int row_end, int tid);    /* BF16 dense, 4×4 tile */
void jam_f32_pack_avx512(void* job, int p_begin, int p_end, int tid);       /* token-panel transpose */
void jam_mm_f32p_avx512(void* job, int row_begin, int row_end, int tid);    /* packed broadcast 8x32 */
void jam_mm_f16p_avx512(void* job, int row_begin, int row_end, int tid);    /* the same, F16 weights */
#endif

/* ---- packed-panel F32: phase 1 transposes activations into xp, phase 2 broadcast-FMAs ---- */
typedef struct {
    const void*  w; long ldw;    /* F32 or F16 rows */
    const float* x; long ldx;
    float*       xp;             /* [ceil(n/32)*32*k] token-major panels */
    void*        c; long ldc;
    int n; long k;
} jam_f32p_job;
#ifdef JAM_HAVE_AVX512BF16
void jam_bf16_cvt_avx512bf16(void* job, int row_begin, int row_end, int tid);  /* F32 -> bf16 scratch */
void jam_mm_bf16_avx512bf16(void* job, int row_begin, int row_end, int tid);   /* vdpbf16ps 4×4 tile */
void jam_bf16_pack_avx512bf16(void* job, int p_begin, int p_end, int tid);     /* panel convert+transpose */
void jam_mm_bf16p_avx512bf16(void* job, int row_begin, int row_end, int tid);  /* packed broadcast 8x32 */
#endif

/* ---- BF16 (weight) @ F32 (activation) via vdpbf16ps: phase 1 converts activations into xb ---- */
typedef struct {
    const uint16_t* w; long ldw;    /* BF16 weight [m×k] */
    const float*    x; long ldx;    /* F32 activation [n×k] */
    uint16_t*       xb;             /* [n*k] bf16-converted activations (phase-1 output) */
    void*           c; long ldc;    /* F32 output, token-major */
    int n; long k;
} jam_bf16_job;

/* ---- quantized weight @ F32 activation -> F32, every block type ----
 * aq/ad/asum are the requantized-activation scratch of the int8 kernels (the requant phase fills them,
 * the matmul phase reads them). The float floors dequantize the weight on the fly and ignore them. */
typedef struct {
    const void* a; int lda;     /* quantized weight [m x k] (k, lda whole blocks) */
    const void* b; int ldb;     /* F32 activation [n x k] */
    void*       c; int ldc;     /* F32 output [n x m], token-major */
    int n, k, nb;               /* nb = k/32 */
    int8_t*  aq;                /* [n*k]  requantized activations (VNNI) */
    float*   ad;                /* [n*nb] per-block activation scales */
    float*   asum;              /* [n*nb] per-block Σ(int8 activations) - K-quant dmin·min term (or NULL) */
    int      m;                 /* #output rows (features); the ARM bands' tile claim reads this, NOT ldc
                                 * (the API permits ldc > m, so ldc must not be reused as the row count) */
    jam_repack* repack;         /* [ctx->threads] per-worker scratch, the ARM bands' repacked rows (else NULL) */
    _Atomic int next_tile;      /* the ARM bands claim their row tiles here, not from their range */
    jam_dtype wt;               /* the low-bit kernels: Q2_0, PQ2_0 or PTQ1_0 (see jam_lowbit.h) */
} jam_q8_job;

void jam_mm_q8_0_f32_generic(void* job, int row_begin, int row_end, int tid);  /* portable floor */
void jam_mm_mxfp4_f32_generic(void* job, int row_begin, int row_end, int tid); /* portable floor */
void jam_mm_nvfp4_f32_generic(void* job, int row_begin, int row_end, int tid); /* portable floor (NVFP4) */
void jam_mm_q1_0_f32_generic(void* job, int row_begin, int row_end, int tid);  /* portable floor (Q1_0) */
void jam_mm_q4_0_f32_generic(void* job, int row_begin, int row_end, int tid);  /* portable floor (q8_job) */
void jam_mm_q5_0_f32_generic(void* job, int row_begin, int row_end, int tid);  /* portable floor (q8_job) */
void jam_mm_lowbit_f32_generic(void* job, int row_begin, int row_end, int tid); /* portable floor (Q2_0/PQ2_0/PTQ1_0) */
void jam_mm_q4k_f32_generic(void* job, int row_begin, int row_end, int tid);   /* portable floor (q8_job) */
void jam_mm_q5k_f32_generic(void* job, int row_begin, int row_end, int tid);   /* portable floor (q8_job) */
void jam_mm_q6k_f32_generic(void* job, int row_begin, int row_end, int tid);   /* portable floor (q8_job) */
void jam_mm_f16_f32_generic(void* job, int row_begin, int row_end, int tid);   /* F16 dense portable floor */
void jam_mm_bf16_f32_generic(void* job, int row_begin, int row_end, int tid);  /* BF16 dense portable floor */
void jam_q8_0_requant(void* job, int b_begin, int b_end, int tid);            /* phase 1: A -> int8 (shared) */

/* ---- the prefill band job: phase 1 quantizes the activations into the shared scratch, phase 2 runs
 * the band kernel over 32-row tiles with PER WORKER (jam tid) repack scratch ---- */
typedef struct {
    const uint8_t* w; int64_t w_stride;   /* weights [dim0 x dim1], bytes per row */
    const float* rhs; int rhs_stride;     /* F32 activations [seq x dim1], stride in elements */
    int8_t* xq; float* dx; float* xsum;   /* phase-1 output, per band family:
                                           *  AVX2 8-row (jam_band8_quant_avx2): s8 codes, dx per 32, xsum float
                                           *   [n][k/16] raw sums of the unquantized activations;
                                           *  AVX-VNNI (jam_q8_0_requant_256): s8 codes, dx per 32, xsum float
                                           *   [n][k/16] scaled code sums dx * sum(xq), read by Q4_0 only;
                                           *  AVX-512 band32 (NC=6 panels): u8 codes biased +128 as
                                           *   xq [k/4][nc] u32, dx [k/256 or k/32][nc] f32, and
                                           *   xsum [k/256][4][nc] i32 pairs of per-32 i16 sums (K-quants) */
    float* out; int out_stride;           /* token-major C[seq][dim0], ldc = out_stride */
    int dim0, dim1, seq, kblocks;         /* m, k, n, k / 32 */
    jam_repack* repack;                   /* [ctx->threads] */
    _Atomic int next_tile;                /* the AVX-512 band claims its tiles here, not from its range */
} jam_band_job;
#ifdef JAM_HAVE_AVX512
#define JAM_BAND32_NC 6
static inline int jam_band32_npanels(int n) { return (n + JAM_BAND32_NC - 1) / JAM_BAND32_NC; }
/* The 32x6 VNNI band (jam_kernels_band32_avx512.c). Phase 1 per family: the K-quants quantize the
 * activations per 256 elements into nc-column panels, the 32-block quants per 32. */
void jam_band32_quant256_avx512(void* job, int p0, int p1, int tid);
void jam_band32_quant32_avx512(void* job, int p0, int p1, int tid);
void jam_q4k_band32_avx512(void* job, int t0, int t1, int tid);
void jam_q5k_band32_avx512(void* job, int t0, int t1, int tid);
void jam_q6k_band32_avx512(void* job, int t0, int t1, int tid);
void jam_q8_0_band32_avx512(void* job, int t0, int t1, int tid);
void jam_q4_0_band32_avx512(void* job, int t0, int t1, int tid);
void jam_q5_0_band32_avx512(void* job, int t0, int t1, int tid);
void jam_mxfp4_band32_avx512(void* job, int t0, int t1, int tid);
void jam_q1_0_band32_avx512(void* job, int t0, int t1, int tid);
void jam_q2_0_band32_avx512(void* job, int t0, int t1, int tid);
void jam_pq2_0_band32_avx512(void* job, int t0, int t1, int tid);
void jam_ptq1_0_band32_avx512(void* job, int t0, int t1, int tid);
/* K-quant rows against one s8 column, no repack (jam_kernels_kquant_avx512.c): decode and n < 8. */
void jam_mm_q4k_avx512vnni(void* job, int rb, int re, int tid);
void jam_mm_q5k_avx512vnni(void* job, int rb, int re, int tid);
void jam_mm_q6k_avx512vnni(void* job, int rb, int re, int tid);
#endif
#ifdef JAM_HAVE_AVXVNNI
/* 256-bit AVX-VNNI Q8_0 band (8-row groups) - the no-AVX-512 client path. Defined in the avxvnni TU;
 * shares the jam_band_job + per-worker repack scratch with the AVX-512 band. */
void jam_q8_0_repack_band_avxvnni(void* job, int t0, int t1, int tid);
void jam_q8_0_requant_256(void* job, int s0, int s1, int tid);   /* pure-256 phase-1 requant for the band */
void jam_q4_0_repack_band_avxvnni(void* job, int t0, int t1, int tid);
void jam_q5_0_repack_band_avxvnni(void* job, int t0, int t1, int tid);
#endif
#ifdef JAM_HAVE_AVX2
void jam_mm_mxfp4_avx2(void* job, int a_begin, int a_end, int tid);        /* maddubs + FP4 decode */
/* 8-row K-quant repack bands (ymm + maddubs; jam_kernels_band8_avx2.c) - the K-quant prefill
 * fast path below avx512-vnni. Same jam_band_job/jam_repack machinery as the VNNI bands. */
void jam_band8_quant_avx2(void* job, int s0, int s1, int tid);   /* every 8-row band's phase 1: s8 + per-16 sums */
void jam_q4k_band8_avx2(void* job, int t0, int t1, int tid);
void jam_q5k_band8_avx2(void* job, int t0, int t1, int tid);
void jam_q6k_band8_avx2(void* job, int t0, int t1, int tid);
void jam_q8_0_band8_avx2(void* job, int t0, int t1, int tid);  /* sign-trick maddubs */
void jam_q4_0_band8_avx2(void* job, int t0, int t1, int tid);  /* unsigned nibble + 8d*sum(x) */
void jam_q5_0_band8_avx2(void* job, int t0, int t1, int tid);  /* Q8_0's sign-trick band over Q5_0 */
void jam_mxfp4_band8_avx2(void* job, int t0, int t1, int tid); /* a+128 scheme (|code| <= 12) */
void jam_mm_q4_0_avx2(void* job, int a_begin, int a_end, int tid);         /* maddubs + nibble-8 decode */
void jam_mm_q5_0_avx2(void* job, int a_begin, int a_end, int tid);         /* maddubs + nibble|qh-16 decode */
void jam_mm_nvfp4_avx2(void* job, int rb, int re, int tid);                /* NVFP4: FP4 LUT + per-16 E4M3 */
void jam_mm_q1_0_avx2(void* job, int rb, int re, int tid);                 /* Q1_0: sign-mask xor-negate maddubs */
void jam_mm_lowbit_avx2(void* job, int rb, int re, int tid);               /* Q2_0/PQ2_0/PTQ1_0: row to codes, sign-trick maddubs */
/* K-quant rows against s8 columns, no repack (jam_kquant_q256.inc): decode and short calls */
void jam_mm_q4k_avx2(void* job, int rb, int re, int tid);
void jam_mm_q5k_avx2(void* job, int rb, int re, int tid);
void jam_mm_q6k_avx2(void* job, int rb, int re, int tid);
#endif
#ifdef JAM_HAVE_AVXVNNI
void jam_mm_mxfp4_avxvnni(void* job, int a_begin, int a_end, int tid);     /* vpdpbusd + FP4 decode */
void jam_mm_q4_0_avxvnni(void* job, int a_begin, int a_end, int tid);      /* vpdpbusd + nibble-8 decode */
void jam_mm_q5_0_avxvnni(void* job, int a_begin, int a_end, int tid);      /* vpdpbusd + nibble|qh-16 decode */
void jam_q4k_band8_avxvnni(void* job, int t0, int t1, int tid);            /* the 8-row bands with vpdpbusd */
void jam_q5k_band8_avxvnni(void* job, int t0, int t1, int tid);            /*   (jam_kernels_band8_avxvnni.c) */
void jam_q6k_band8_avxvnni(void* job, int t0, int t1, int tid);
void jam_mxfp4_band8_avxvnni(void* job, int t0, int t1, int tid);
void jam_mm_q4k_avxvnni(void* job, int rb, int re, int tid);               /* K-quant rows, vpdpbusd */
void jam_mm_q5k_avxvnni(void* job, int rb, int re, int tid);
void jam_mm_q6k_avxvnni(void* job, int rb, int re, int tid);
#endif

#ifdef JAM_HAVE_SSE3
void jam_mm_q8_0_sse3(void* job, int rb, int re, int tid);                 /* 128-bit sign-extend+madd (pre-AVX2 floor) */
void jam_mm_q4_0_sse3(void* job, int rb, int re, int tid);                 /* + arithmetic nibble decode */
void jam_mm_q5_0_sse3(void* job, int rb, int re, int tid);                 /* + unpack-spread 5-bit decode */
void jam_mm_mxfp4_sse3(void* job, int rb, int re, int tid);               /* + arithmetic FP4 decode (no pshufb) */
void jam_mm_q4k_sse3(void* job, int rb, int re, int tid);                 /* K-quant int8 dot (sign-extend+madd, SSE3 floor) */
void jam_mm_q5k_sse3(void* job, int rb, int re, int tid);
void jam_mm_q6k_sse3(void* job, int rb, int re, int tid);
void jam_mm_f32_sse3(void* job, int rb, int re, int tid);                  /* dense float 4x4 tile, rows in lanes */
void jam_mm_f16_sse3(void* job, int rb, int re, int tid);
void jam_mm_bf16_sse3(void* job, int rb, int re, int tid);
void jam_mm_q1_0_sse3(void* job, int rb, int re, int tid);                 /* Q1_0 float floor, 4x4 tile */
#endif
#ifdef JAM_HAVE_SSSE3
void jam_mm_q8_0_ssse3(void* job, int rb, int re, int tid);               /* 128-bit maddubs sign-trick (Core 2 floor) */
void jam_mm_q4_0_ssse3(void* job, int rb, int re, int tid);              /* + arithmetic nibble decode */
void jam_mm_q5_0_ssse3(void* job, int rb, int re, int tid);              /* + unpack-spread 5-bit decode */
#endif
#ifdef JAM_HAVE_AVX2
void jam_mm_q8_0_avx2(void* job, int a_begin, int a_end, int tid);         /* phase 2: maddubs matmul */
#endif
#ifdef JAM_HAVE_AVXVNNI
void jam_mm_q8_0_avxvnni(void* job, int a_begin, int a_end, int tid);      /* phase 2: 256-bit vpdpbusd */
#endif
#ifdef JAM_HAVE_AVX512BW
void jam_mm_q8_0_avx512bw(void* job, int a_begin, int a_end, int tid);     /* phase 2: 512-bit maddubs (no VNNI) */
void jam_mm_nvfp4_avx512(void* job, int rb, int re, int tid);              /* NVFP4 512-bit (in the avx512bw TU) */
#endif
#ifdef JAM_HAVE_AVX512
/* the two Q8_0 VNNI kernels live in the VNNI TU (jam_kernels_kquant_avx512.c), apart from the plain AVX-512 ones */
void jam_mm_q8_0_avx512(void* job, int a_begin, int a_end, int tid);       /* phase 2: 512-bit VNNI matmul */
void jam_mm_q8_0_gemv_avx512(void* job, int row_begin, int row_end, int tid);     /* n==1 matvec (decode) + prefetch */
#endif
#ifdef JAM_HAVE_NEON
void jam_mm_q8_0_neon(void* job, int a_begin, int a_end, int tid);         /* vmull+vpadal (ARMv8 floor) */
void jam_mm_q4_0_neon(void* job, int rb, int re, int tid);                 /* + nibble decode */
void jam_mm_q5_0_neon(void* job, int rb, int re, int tid);                 /* + nibble|qh decode */
void jam_mm_mxfp4_neon(void* job, int rb, int re, int tid);                /* + FP4 table-lookup decode */
void jam_mm_q4k_neon(void* job, int rb, int re, int tid);                 /* K-quant int8 dot (vmull+vpadal) */
void jam_mm_q5k_neon(void* job, int rb, int re, int tid);
void jam_mm_q6k_neon(void* job, int rb, int re, int tid);
void jam_mm_nvfp4_neon(void* job, int rb, int re, int tid);               /* NVFP4: FP4 LUT + per-16 E4M3 */
void jam_mm_q1_0_neon(void* job, int rb, int re, int tid);                /* Q1_0: b2b sign expand, vmull dot */
void jam_mm_lowbit_neon(void* job, int rb, int re, int tid);              /* Q2_0/PQ2_0/PTQ1_0: row to codes, vmull dot */
void jam_mm_f16_neon(void* job, int rb, int re, int tid);                 /* F16/BF16 dense, widen + FMA */
void jam_mm_bf16_neon(void* job, int rb, int re, int tid);
#endif
#ifdef JAM_HAVE_DOTPROD
void jam_mm_q8_0_dotprod(void* job, int a_begin, int a_end, int tid);      /* vdotq_s32 (sdot) */
void jam_mm_q4_0_dotprod(void* job, int rb, int re, int tid);
void jam_mm_q5_0_dotprod(void* job, int rb, int re, int tid);
void jam_gemv_q4_0_dotprod_4x1(void* job, int rb, int re, int tid);
void jam_gemv_mxfp4_dotprod_4x1(void* job, int rb, int re, int tid);
void jam_gemv_q4_0_packed_4x1(void* job, int rb, int re, int tid);          /* packed layout (jam.h JAM_PACK_ABI) */
void jam_gemv_mxfp4_packed_4x1(void* job, int rb, int re, int tid);
void jam_gemv_q4k_dotprod_4x1(void* job, int rb, int re, int tid);         /* K-quant 4-row decode GEMVs */
void jam_gemv_q5k_dotprod_4x1(void* job, int rb, int re, int tid);
void jam_gemv_q6k_dotprod_4x1(void* job, int rb, int re, int tid);
void jam_gemv_q6k_packed_4x1(void* job, int rb, int re, int tid);           /* packed layouts (jam.h JAM_PACK_ABI): */
void jam_gemv_q4k_packed_4x1(void* job, int rb, int re, int tid);           /*   int8-expanded / re-nibbled decode */
void jam_gemv_q5k_packed_4x1(void* job, int rb, int re, int tid);
void jam_mm_q4_0_packed_dotprod(void* job, int gb, int ge, int tid);       /* packed prefill (n>1): 4-row GROUP */
void jam_mm_mxfp4_packed_dotprod(void* job, int gb, int ge, int tid);
void jam_mm_q4k_packed_dotprod(void* job, int gb, int ge, int tid);        /*   ranges, KTN=4 column tile */
void jam_mm_q5k_packed_dotprod(void* job, int gb, int ge, int tid);
void jam_mm_q6k_packed_dotprod(void* job, int gb, int ge, int tid);
void jam_mm_nvfp4_dotprod(void* job, int rb, int re, int tid);            /* NVFP4 sdot */
void jam_mm_q1_0_dotprod(void* job, int rb, int re, int tid);             /* Q1_0 sdot */
void jam_mm_lowbit_dotprod(void* job, int rb, int re, int tid);           /* Q2_0/PQ2_0/PTQ1_0 sdot */
void jam_mm_mxfp4_dotprod(void* job, int rb, int re, int tid);
void jam_mm_q4k_dotprod(void* job, int rb, int re, int tid);              /* K-quant sdot */
void jam_mm_q5k_dotprod(void* job, int rb, int re, int tid);
void jam_mm_q6k_dotprod(void* job, int rb, int re, int tid);
void jam_q8_0_requant_x4(void* job, int gb, int ge, int tid);             /* the 8x4 band (jam_band8_neon.inc): */
void jam_q8_0_band8_dotprod(void* job, int rb, int re, int tid);          /*   column groups requant, then tiles */
void jam_q4_0_band8_dotprod(void* job, int rb, int re, int tid);
void jam_q5_0_band8_dotprod(void* job, int rb, int re, int tid);
void jam_mxfp4_band8_dotprod(void* job, int rb, int re, int tid);
void jam_nvfp4_band8_dotprod(void* job, int rb, int re, int tid);
void jam_q1_0_band8_dotprod(void* job, int rb, int re, int tid);
void jam_q4k_band8_dotprod(void* job, int rb, int re, int tid);
void jam_q5k_band8_dotprod(void* job, int rb, int re, int tid);
void jam_q6k_band8_dotprod(void* job, int rb, int re, int tid);
void jam_q4_0_packed_band8_dotprod(void* job, int rb, int re, int tid);
void jam_mxfp4_packed_band8_dotprod(void* job, int rb, int re, int tid);
void jam_q4k_packed_band8_dotprod(void* job, int rb, int re, int tid);
void jam_q5k_packed_band8_dotprod(void* job, int rb, int re, int tid);
void jam_q6k_packed_band8_dotprod(void* job, int rb, int re, int tid);
#endif
#ifdef JAM_HAVE_I8MM
void jam_mm_q8_0_i8mm_4x4(void* job, int rb, int re, int tid);             /* direct-layout 4x4 (smmla) */
void jam_mm_q4_0_i8mm_4x4(void* job, int rb, int re, int tid);             /* nibble decode + 4x4 */
void jam_mm_q5_0_i8mm_4x4(void* job, int rb, int re, int tid);             /* nibble|qh decode + 4x4 */
void jam_mm_lowbit_i8mm(void* job, int rb, int re, int tid);               /* low-bit -> Q8_0 per 4 rows + 4x4 */
#endif

/* ---- Metal GPU backend (Apple aarch64, chosen by JAM_ISA_AUTO). A different executor, not a CPU
 * row-range kernel: jam_mm routes supported types to it before the pool path. In jam_metal.mm. ---- */
/* Internal context constructor allowing the JNI binding to pass metal_resident without a global. */
jam_context* jam_context_new_with(const jam_context_options* options, int metal_resident);

#ifdef JAM_HAVE_METAL
typedef struct jam_metal jam_metal;
#ifdef __cplusplus
extern "C" {              /* jam_metal.mm is Objective-C++: match the extern "C" on its definitions */
#endif
extern int jam_debug;            /* JAM_DEBUG, read as the library loads (jam.c): Metal's failures on stderr */
extern int jam_metal_profile;    /* JAM_METAL_PROFILE, read with it: per-call timings at context free and exit */
jam_metal* jam_metal_create(int resident);
void       jam_metal_destroy(jam_metal* m);
jam_status jam_metal_mm(jam_metal* m, const void* a, jam_dtype at, int lda,
                        const void* b, jam_dtype bt, int ldb, void* c, jam_dtype ct, int ldc,
                        int M, int N, int K);
jam_status jam_metal_share(jam_metal* m, const void* p, size_t bytes);
void       jam_metal_unshare(jam_metal* m, const void* p);
#ifdef __cplusplus
}
#endif
#endif

#endif /* JAM_INTERNAL_H */
