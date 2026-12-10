/* Comprehensive correctness: exercises EVERY kernel the current CPU supports by creating one context
 * per ISA level (capped via max_isa), at 1 and 3 threads. Each output
 * is checked against double-precision references computed ONCE per size (each suite documents its own
 * reference set). Levels the hardware can't provide are simply absent from the context list
 * (jam_context_isa != requested cap -> skipped). */
#include "jam.h"
#include "jam_ref.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__GLIBC__)
#include <malloc.h>   /* mallinfo2: sanitizer-free heap-in-use accounting for the leak gate */
#endif

static int g_fail = 0, g_checks = 0;

/* Per-dtype precision tracker: the pass/fail tolerance is a loose floor, so we ALSO record the actual worst
 * abs/rel error vs the nearest reference (max over every context + size). Reported at the end so a precision
 * regression - a kernel that drifts but stays under the gate - shows up as the number creeping. */
static struct { const char* nm; double maxrel, maxabs; } g_prec[64];
static int g_prec_n = 0;
static void track_prec(const char* nm, double abserr, double ref) {
    int i; for (i = 0; i < g_prec_n; i++) if (!strcmp(g_prec[i].nm, nm)) break;
    if (i == (int) (sizeof g_prec / sizeof *g_prec)) { fprintf(stderr, "g_prec full at %s\n", nm); abort(); }
    if (i == g_prec_n) { g_prec[i].nm = nm; g_prec[i].maxrel = g_prec[i].maxabs = 0; ++g_prec_n; }
    if (abserr > g_prec[i].maxabs) g_prec[i].maxabs = abserr;
    /* rel only for outputs of meaningful magnitude - near-zero refs (catastrophic cancellation) make rel
     * explode (e.g. a 3e-6 abs error on a ~0 dot) without indicating any real precision loss. */
    if (fabs(ref) > 1.0) { double rel = abserr / fabs(ref); if (rel > g_prec[i].maxrel) g_prec[i].maxrel = rel; }
}

/* Extra reference consulted ONLY for Metal prefill contexts (half-staged MMA tier). Kept out of
 * the shared refs[] so a CPU kernel drifting to half precision cannot hide behind it. Suites that
 * provide one set it around their check_all_ctxs call; NULL means no half tier exists. */
static const double* g_metal_half_ref = NULL;

typedef struct { jam_context* c; char lbl[40]; } jctx;
static jctx CTX[48];
static int  NCTX = 0;

static void add_ctx(int32_t cap, int nth) {
    jam_context_options cfg; memset(&cfg, 0, sizeof cfg);
    cfg.max_isa = cap; cfg.threads = nth;
    jam_context* c = jam_context_new(&cfg);
    if (!c) return;
    if (cap != JAM_ISA_AUTO && jam_context_isa(c) != cap) { jam_context_free(c); return; }  /* hw lacks it */
    snprintf(CTX[NCTX].lbl, sizeof CTX[NCTX].lbl, "%s/%dt", jam_isa_name(jam_context_isa(c)), nth);
    CTX[NCTX++].c = c;
}

/* Shared suite tail: run jam_mm on EVERY context and check the token-major output against the
 * NEAREST of `nrefs` feature-major double references (each a valid rounding of the same dot -
 * the kernel matches whichever path it took), with tolerance |err| <= at + rt*|ref|. */
static void check_all_ctxs(const void* W, int dtype, const char* name,
                           const float* A, float* C, int m, int n, int k,
                           const double* const* refs, int nrefs, double at, double rt) {
    const int bdt = dtype & ~JAM_PACKED;   /* base dtype for the precision-bucket mapping */
    /* Every call follows one on other activations of the same shape: a kernel that converts or
     * requantizes them into context scratch and skips an element would otherwise find the right value
     * still there from the last call. */
    float* other = malloc(4 * (size_t) n * k);
    for (size_t e = 0; e < (size_t) n * k; e++) other[e] = 1.5f - 2.0f * A[e];
    for (int c = 0; c < NCTX; c++) {
        /* Packed weights exist only where the ctx advertised the layout; elsewhere the call would
         * be EUNSUPPORTED by design, so it is not a check. */
        if ((dtype & JAM_PACKED) && jam_pack_size(CTX[c].c, (int32_t) bdt, m, k) == 0) continue;
        ++g_checks;
        jam_mm(CTX[c].c, W, dtype, k, other, JAM_F32, k, C, JAM_F32, m, m, n, k);
        memset(C, 0, 4*(size_t)m*n);
        int st = jam_mm(CTX[c].c, W, dtype, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k);
        int bad = 0;
        for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
            double kr = C[(size_t)j*m+i];   /* C token-major; refs feature-major */
            double best = fabs(kr - refs[0][(size_t)i*n+j]), ref = refs[0][(size_t)i*n+j];
            for (int r = 1; r < nrefs; r++) {
                double d = fabs(kr - refs[r][(size_t)i*n+j]);
                if (d < best) { best = d; ref = refs[r][(size_t)i*n+j]; }
            }
            /* Fast Metal prefill deliberately stages half MMA operands (with float accumulation), while
             * CPU kernels and Metal decode retain their exact/requant reference tiers. Keep the MMA
             * sentinels separate so accepting format noise cannot hide a CPU or scalar-GPU regression. */
            const int metal_mma = n >= 16 && jam_context_isa(CTX[c].c) == JAM_ISA_METAL;
            if (metal_mma && g_metal_half_ref) {
                double d = fabs(kr - g_metal_half_ref[(size_t)i*n+j]);
                if (d < best) { best = d; ref = g_metal_half_ref[(size_t)i*n+j]; }
            }
            const char* prec_name = metal_mma && bdt == JAM_Q8_0 ? "Q8_0h"
                                  : metal_mma && bdt == JAM_Q4_0 ? "Q4_0h"
                                  : metal_mma && bdt == JAM_MXFP4 ? "MXFP4h"
                                  : metal_mma && bdt == JAM_Q4_K ? "Q4_Kh"
                                  : metal_mma && bdt == JAM_Q5_K ? "Q5_Kh"
                                  : metal_mma && bdt == JAM_Q6_K ? "Q6_Kh"
                                  : metal_mma && bdt == JAM_Q2_0 ? "Q2_0h"
                                  : metal_mma && bdt == JAM_PQ2_0 ? "PQ2_0h"
                                  : metal_mma && bdt == JAM_PTQ1_0 ? "PTQ1_0h" : name;
            track_prec(prec_name, best, ref);
            if (best > at + rt*fabs(ref)) ++bad;
        }
        if (st||bad){ printf("  [FAIL] %-5s %-15s %4dx%4dx%4d  bad=%d st=%d\n",name,CTX[c].lbl,m,n,k,bad,st); ++g_fail; }
    }
    free(other);
}

static void suite_f32(int m, int n, int k) {
    float* A = malloc(4*(size_t)m*k); float* B = malloc(4*(size_t)n*k); float* C = malloc(4*(size_t)m*n);
    double* R = malloc(8*(size_t)m*n);
    jam_ref_fill(A, (size_t)m*k, 1); jam_ref_fill(B, (size_t)n*k, 2);
    for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
        double s=0; for (int t=0;t<k;t++) s += (double)A[(size_t)i*k+t]*B[(size_t)j*k+t];
        R[(size_t)i*n+j]=s;
    }
    const double* refs[] = { R };
    check_all_ctxs(A, JAM_F32, "F32", B, C, m, n, k, refs, 1, 1e-3, 1e-2);
    free(A);free(B);free(C);free(R);
}

static void suite_q8(int m, int n, int k) {        /* k a multiple of 32 */
    int nb=k/32;
    float* W = malloc(4*(size_t)m*k); float* B = malloc(4*(size_t)n*k); float* C = malloc(4*(size_t)m*n);
    double* RE = malloc(8*(size_t)m*n); double* RR = malloc(8*(size_t)m*n);
    jam_ref_fill(W,(size_t)m*k,3); jam_ref_fill(B,(size_t)n*k,4);
    jam_ref_blk* WQ = jam_ref_quant_q8_0(W,m,k);
    for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
        double se=0, sr=0;
        for (int b=0;b<nb;b++) {
            jam_ref_blk* w=&WQ[(size_t)i*nb+b]; float dA=jam_ref_h2f(w->d); const float* bb=B+(size_t)j*k+b*32;
            for (int e=0;e<32;e++) se += (double)(dA*w->qs[e])*bb[e];           /* exact B */
            float amax=0; for (int e=0;e<32;e++){ float a=fabsf(bb[e]); if(a>amax)amax=a; }
            float dB=amax/127.f, id=dB>0?1.f/dB:0.f; int dot=0;
            for (int e=0;e<32;e++){ int qb=(int)lrintf(bb[e]*id); if(qb>127)qb=127; else if(qb<-128)qb=-128; dot+=w->qs[e]*qb; }
            sr += (double)dA*dB*dot;                                            /* requant B */
        }
        RE[(size_t)i*n+j]=se; RR[(size_t)i*n+j]=sr;
    }
    const double* refs[] = { RE, RR };
    check_all_ctxs(WQ, JAM_Q8_0, "Q8_0", B, C, m, n, k, refs, 2, 1e-2, 1e-3);
    free(W);free(B);free(C);free(RE);free(RR);free(WQ);
}

static void suite_mxfp4(int m, int n, int k) {     /* k a multiple of 32 */
    int nb = k/32;
    float* W = malloc(4*(size_t)m*k); float* A = malloc(4*(size_t)n*k); float* C = malloc(4*(size_t)m*n);
    double* RE = malloc(8*(size_t)m*n); double* RR = malloc(8*(size_t)m*n);
    jam_ref_fill(W,(size_t)m*k,5); jam_ref_fill(A,(size_t)n*k,6);
    jam_ref_mxfp4_blk* WQ = jam_ref_quant_mxfp4(W,m,k);
    for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
        double se=0, sr=0;
        for (int b=0;b<nb;b++) {
            jam_ref_mxfp4_blk* w=&WQ[(size_t)i*nb+b]; float dh=jam_ref_mxfp4_dhalf(w->e);
            const float* aa=A+(size_t)j*k+b*32;
            float amax=0; for (int e=0;e<32;e++){ float v=fabsf(aa[e]); if(v>amax)amax=v; }
            float dA=amax/127.f, id=dA>0?1.f/dA:0.f;
            for (int t=0;t<32;t++) {
                uint8_t nib = (t<16) ? (w->qs[t]&0x0F) : (w->qs[t-16]>>4);
                float wv = jam_ref_mxfp4_decode(nib, dh);
                se += (double)wv * aa[t];                                    /* exact A */
                int qa=(int)lrintf(aa[t]*id); if(qa>127)qa=127; else if(qa<-128)qa=-128;
                sr += (double)wv * ((float)qa*dA);                          /* requant A */
            }
        }
        RE[(size_t)i*n+j]=se; RR[(size_t)i*n+j]=sr;
    }
    const double* refs[] = { RE, RR };
    check_all_ctxs(WQ, JAM_MXFP4, "MXFP4", A, C, m, n, k, refs, 2, 1e-2, 1e-3);
    if (m % 4 == 0) {
        uint8_t* WP = malloc((size_t) (m / 4) * jam_ref_pack_group_bytes(JAM_MXFP4, k));
        jam_ref_pack(JAM_MXFP4, WP, (const uint8_t*) WQ, m, k);
        check_all_ctxs(WP, JAM_MXFP4 | JAM_PACKED, "MXFP4p", A, C, m, n, k, refs, 2, 1e-2, 1e-3);
        free(WP);
    }
    free(W);free(A);free(C);free(RE);free(RR);free(WQ);
}

static void suite_nvfp4(int m, int n, int k) {     /* k a multiple of 64; GGUF block_nvfp4 {d[4];qs[32]} */
    int nblk = k/64;
    static const int8_t kv[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
    float* W = malloc(4*(size_t)m*k); float* A = malloc(4*(size_t)n*k); float* C = malloc(4*(size_t)m*n);
    double* RE = malloc(8*(size_t)m*n); double* RR = malloc(8*(size_t)m*n);
    jam_ref_fill(W,(size_t)m*k,5); jam_ref_fill(A,(size_t)n*k,6);
    jam_ref_nvfp4_blk* WQ = (jam_ref_nvfp4_blk*) jam_ref_quant_nvfp4(W,m,k);
    for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
        double se=0, sr=0;
        for (int blk32=0; blk32<k/32; blk32++) {       /* per-32 activation block = 2 NVFP4 sub-blocks */
            int bb = blk32/2, sp = blk32%2;
            jam_ref_nvfp4_blk* w = &WQ[(size_t)i*nblk + bb];
            const float* aa32 = A + (size_t)j*k + (size_t)blk32*32;
            float amax=0; for (int e=0;e<32;e++){ float v=fabsf(aa32[e]); if(v>amax)amax=v; }
            float dA=amax/127.f, id=dA>0?1.f/dA:0.f;
            for (int half=0; half<2; half++) {         /* 2 sub-blocks of 16 */
                int s = 2*sp + half;
                float d = jam_ref_ue4m3_to_float(w->d[s]);
                const uint8_t* q = w->qs + s*8;
                const float* aa = aa32 + half*16;
                for (int jj=0;jj<8;jj++) {
                    float vlo = (float)kv[q[jj]&0x0F] * d;     /* elem jj     */
                    float vhi = (float)kv[q[jj]>>4]   * d;     /* elem jj + 8 */
                    se += (double)vlo*aa[jj] + (double)vhi*aa[jj+8];
                    int ql=(int)lrintf(aa[jj]*id);   if(ql>127)ql=127; else if(ql<-128)ql=-128;
                    int qh=(int)lrintf(aa[jj+8]*id); if(qh>127)qh=127; else if(qh<-128)qh=-128;
                    sr += (double)vlo*((float)ql*dA) + (double)vhi*((float)qh*dA);
                }
            }
        }
        RE[(size_t)i*n+j]=se; RR[(size_t)i*n+j]=sr;
    }
    const double* refs[] = { RE, RR };
    check_all_ctxs(WQ, JAM_NVFP4, "NVFP4", A, C, m, n, k, refs, 2, 1e-2, 1e-3);
    free(W);free(A);free(C);free(RE);free(RR);free(WQ);
}

static void suite_q1_0(int m, int n, int k) {     /* k a multiple of 128; GGML block_q1_0 {fp16 d; qs[16]} */
    int nblk = k/128;
    float* W = malloc(4*(size_t)m*k); float* A = malloc(4*(size_t)n*k); float* C = malloc(4*(size_t)m*n);
    double* RE = malloc(8*(size_t)m*n); double* RR = malloc(8*(size_t)m*n); double* RB = malloc(8*(size_t)m*n);
    jam_ref_fill(W,(size_t)m*k,11); jam_ref_fill(A,(size_t)n*k,12);
    jam_ref_q1_0_blk* WQ = (jam_ref_q1_0_blk*) jam_ref_quant_q1_0(W,m,k);
    /* THREE references, all valid roundings of the same dot (the check is vs the NEAREST):
     *   RE - exact float;  RR - the vec_dot int path (per-32 int8 acts through the products);
     *   RB - the VNNI band's deferred-offset math: d·(2·dA·Σ bit·q − Σx_float) per 32-block, the
     *        Q4_0-style scheme where the −Σx term uses the exact float sums, not dA·Σq. */
    for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
        double se=0, sr=0, sb=0;
        for (int blk32=0; blk32<k/32; blk32++) {       /* per-32 activation block = quarter Q1_0 block */
            int bb = blk32/4, K = blk32%4;
            jam_ref_q1_0_blk* w = &WQ[(size_t)i*nblk + bb];
            float d = jam_ref_h2f(w->d);
            const float* aa = A + (size_t)j*k + (size_t)blk32*32;
            float amax=0; for (int e=0;e<32;e++){ float v=fabsf(aa[e]); if(v>amax)amax=v; }
            float dA=amax/127.f, id=dA>0?1.f/dA:0.f;
            double sum_bq=0, sum_a=0;
            for (int e=0;e<32;e++) {
                int bit = (w->qs[K*4 + e/8] >> (e%8)) & 1;
                float wv = bit ? d : -d;
                se += (double)wv*aa[e];
                int q=(int)lrintf(aa[e]*id); if(q>127)q=127; else if(q<-128)q=-128;
                sr += (double)wv*((float)q*dA);
                if (bit) sum_bq += q;
                sum_a += aa[e];
            }
            sb += (double)d * (2.0*(double)dA*sum_bq - sum_a);
        }
        RE[(size_t)i*n+j]=se; RR[(size_t)i*n+j]=sr; RB[(size_t)i*n+j]=sb;
    }
    const double* refs[] = { RE, RR, RB };
    check_all_ctxs(WQ, JAM_Q1_0, "Q1_0", A, C, m, n, k, refs, 3, 1e-2, 1e-3);
    free(W);free(A);free(C);free(RE);free(RR);free(RB);free(WQ);
}

/* The low-bit codes formats: Q2_0 (k%64), PQ2_0 and PTQ1_0 (k%128). */
static void* lowbit_quant(int dt, const float* W, int m, int k) {
    return dt == JAM_PTQ1_0 ? jam_ref_quant_ptq1_0(W, m, k) : jam_ref_quant_q2(W, m, k, dt == JAM_Q2_0 ? 64 : 128);
}
static void suite_lowbit(int dt, const char* name, int m, int n, int k) {
    const int qk = dt == JAM_Q2_0 ? 64 : 128, bytes = dt == JAM_Q2_0 ? 18 : dt == JAM_PQ2_0 ? 34 : 28, nblk = k/qk;
    float* W = malloc(4*(size_t)m*k); float* A = malloc(4*(size_t)n*k); float* C = malloc(4*(size_t)m*n);
    double* RE = malloc(8*(size_t)m*n); double* RR = malloc(8*(size_t)m*n);
    double* RH = malloc(8*(size_t)m*n);   /* half-staged (Metal MMA): w and a rounded RTN to f16 */
    jam_ref_fill(W,(size_t)m*k,13); jam_ref_fill(A,(size_t)n*k,14);
    uint8_t* WQ = lowbit_quant(dt, W, m, k);
    int* code = malloc(sizeof(int)*(size_t)m*k); float* d = malloc(4*(size_t)m*nblk);
    for (int i=0;i<m;i++) for (int bb=0;bb<nblk;bb++) {   /* the reference decode, per block */
        const uint8_t* blk = WQ + ((size_t)i*nblk + bb)*bytes;
        int* cb = code + (size_t)i*k + (size_t)bb*qk;
        if (dt == JAM_PTQ1_0) jam_ref_ptq1_0_codes(blk, cb);
        else for (int e=0;e<qk;e++) cb[e] = ((blk[2 + e/4] >> (2*(e%4))) & 3) - 1;
        uint16_t h; memcpy(&h, dt == JAM_PTQ1_0 ? blk + 26 : blk, 2); d[(size_t)i*nblk + bb] = jam_ref_h2f(h);
    }
    /* RE - exact float; RR - the int8 path (per-32 int8 acts), which the VNNI band computes exactly too */
    for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
        double se=0, sr=0, sh=0;
        for (int blk32=0; blk32<k/32; blk32++) {
            const float* aa = A + (size_t)j*k + (size_t)blk32*32;
            float amax=0; for (int e=0;e<32;e++){ float v=fabsf(aa[e]); if(v>amax)amax=v; }
            float dA=amax/127.f, id=dA>0?1.f/dA:0.f, dw = d[(size_t)i*nblk + blk32*32/qk];
            for (int e=0;e<32;e++) {
                float wv = (float)code[(size_t)i*k + (size_t)blk32*32 + e] * dw;
                se += (double)wv*aa[e];
                int q=(int)lrintf(aa[e]*id); if(q>127)q=127; else if(q<-128)q=-128;
                sr += (double)wv*((float)q*dA);
                sh += (double)jam_ref_h2f(jam_ref_f2h_rtn(wv)) * (double)jam_ref_h2f(jam_ref_f2h_rtn(aa[e]));
            }
        }
        RE[(size_t)i*n+j]=se; RR[(size_t)i*n+j]=sr; RH[(size_t)i*n+j]=sh;
    }
    const double* refs[] = { RE, RR };
    g_metal_half_ref = RH;
    check_all_ctxs(WQ, dt, name, A, C, m, n, k, refs, 2, 1e-2, 1e-3);
    g_metal_half_ref = NULL;
    free(W);free(A);free(C);free(RE);free(RR);free(RH);free(WQ);free(code);free(d);
}

typedef uint8_t* (*kq_build)(int, int, unsigned, float*, float*);
static void suite_kquant(kq_build build, int dtype, const char* name, int m, int n, int k) {  /* k%256 */
    float* Wdq = malloc(4*(size_t)m*k); float* Wmin = malloc(4*(size_t)m*k);
    uint8_t* WQ = build(m, k, 7, Wdq, Wmin);
    float* A = malloc(4*(size_t)n*k); float* C = malloc(4*(size_t)m*n);
    double* RE = malloc(8*(size_t)m*n); double* RR = malloc(8*(size_t)m*n); double* RF = malloc(8*(size_t)m*n);
    double* RP = malloc(8*(size_t)m*n);   /* per-256 (Q8_K) requant reference for the avx2 int-scale path */
    double* RH = malloc(8*(size_t)m*n);   /* half-staged (Metal MMA): w and a rounded RTN to f16 */
    jam_ref_fill(A,(size_t)n*k,8);
    for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
        double se=0, sr=0, sf=0, sh=0;
        for (int b=0;b<k/32;b++) {
            const float* aa=A+(size_t)j*k+b*32;
            float amax=0; for (int e=0;e<32;e++){ float v=fabsf(aa[e]); if(v>amax)amax=v; }
            float dA=amax/127.f, id=dA>0?1.f/dA:0.f;
            for (int e=0;e<32;e++) {
                size_t idx=(size_t)i*k+b*32+e;
                float wv=Wdq[idx], wmn=Wmin[idx], wsc=wv+wmn;   /* scale·nibble = full + min */
                se += (double)wv*aa[e];                          /* exact (generic floor) */
                int qa=(int)lrintf(aa[e]*id); if(qa>127)qa=127; else if(qa<-128)qa=-128;
                sr += (double)wsc*((float)qa*dA) - (double)wmn*aa[e];  /* requant scale, EXACT min (repack) */
                sf += (double)wv*((float)qa*dA);                 /* fully-requant (Q4_0 256-bit engine) */
                sh += (double)jam_ref_h2f(jam_ref_f2h_rtn(wv))
                    * (double)jam_ref_h2f(jam_ref_f2h_rtn(aa[e]));
            }
        }
        double sp=0;                                       /* per-256 requant: value × (qa256·dA256) */
        for (int sb=0; sb<k/256; sb++) {
            const float* a256 = A+(size_t)j*k+sb*256;
            float amax=0; for (int e=0;e<256;e++){ float v=fabsf(a256[e]); if(v>amax)amax=v; }
            float dA=amax/127.f, id=dA>0?1.f/dA:0.f;
            for (int e=0;e<256;e++) {
                int qa=(int)lrintf(a256[e]*id); if(qa>127)qa=127; else if(qa<-128)qa=-128;
                sp += (double)Wdq[(size_t)i*k+sb*256+e]*((float)qa*dA);
            }
        }
        RE[(size_t)i*n+j]=se; RR[(size_t)i*n+j]=sr; RF[(size_t)i*n+j]=sf; RP[(size_t)i*n+j]=sp;
        RH[(size_t)i*n+j]=sh;
    }
    const double* refs[] = { RE, RR, RF, RP };
    g_metal_half_ref = RH;
    check_all_ctxs(WQ, dtype, name, A, C, m, n, k, refs, 4, 2e-2, 2e-2);
    /* Packed layout (jam.h JAM_PACK_ABI): same values, reordered bytes - the SAME references
     * must hold. Contexts that never advertise the layout are skipped inside. */
    size_t pgb = jam_ref_pack_group_bytes(dtype, k);
    if (pgb && m % 4 == 0) {
        uint8_t* WP = malloc((size_t) (m / 4) * pgb);
        jam_ref_pack(dtype, WP, WQ, m, k);
        const char* pname = dtype == JAM_Q4_0 ? "Q4_0p" : dtype == JAM_Q4_K ? "Q4_Kp"
                          : dtype == JAM_Q5_K ? "Q5_Kp" : "Q6_Kp";   /* static: track_prec keeps the ptr */
        check_all_ctxs(WP, dtype | JAM_PACKED, pname, A, C, m, n, k, refs, 4, 2e-2, 2e-2);
        free(WP);
    }
    g_metal_half_ref = NULL;
    free(Wdq); free(Wmin); free(WQ); free(A); free(C); free(RE); free(RR); free(RF); free(RP);
    free(RH);
}

/* F16 / BF16 DENSE weight @ F32. Build random half/bf16 weights, dot vs a reference that decodes the
 * SAME stored bits (so the only slack is float accumulation order). Token-major output C[s*m + r]. */
static uint16_t f2bf16(float v) { union { float f; uint32_t u; } x; x.f = v; return (uint16_t)(x.u >> 16); }
static float bf162f(uint16_t h) { union { uint32_t u; float f; } x; x.u = (uint32_t) h << 16; return x.f; }
static void suite_dense(int dtype, const char* name, int m, int n, int k) {
    uint16_t* W = malloc(2*(size_t)m*k); float* X = malloc(4*(size_t)n*k); float* C = malloc(4*(size_t)m*n);
    double* R = malloc(8*(size_t)m*n);
    float* tmp = malloc(4*(size_t)m*k); jam_ref_fill(tmp,(size_t)m*k,11); jam_ref_fill(X,(size_t)n*k,12);
    for (size_t i=0;i<(size_t)m*k;i++) W[i] = (dtype==JAM_F16) ? jam_ref_f2h(tmp[i]) : f2bf16(tmp[i]);
    for (int r=0;r<m;r++) for (int s=0;s<n;s++) {
        double acc=0;
        for (int t=0;t<k;t++) { float wv=(dtype==JAM_F16)?jam_ref_h2f(W[(size_t)r*k+t]):bf162f(W[(size_t)r*k+t]);
            acc += (double)wv * X[(size_t)s*k+t]; }
        R[(size_t)r*n+s]=acc;
    }
    /* BF16's vdpbf16ps path rounds activations to bf16 (see PREC_MAX note): both operands at
     * ~8 mantissa bits puts unlucky dots past 1e-2 relative - that is the format, not a bug. */
    const double* refs[] = { R };
    check_all_ctxs(W, dtype, name, X, C, m, n, k, refs, 1,
                   dtype==JAM_BF16 ? 5e-2 : 1e-3, dtype==JAM_BF16 ? 2e-2 : 1e-2);
    free(W); free(X); free(C); free(R); free(tmp);
}

/* ---- layout contract: ldw > k (strided/padded weight view) and ldc > m (padded output) ----
 * The numeric suites above ALWAYS pass ldw==k and ldc==m, so they can't see a kernel that derives the
 * weight row stride from k instead of ldw, or one that overwrites the [m,ldc) output gap (the two bugs
 * that drifted in: K-quant ignored ldw while Q8_0 honored it; group kernels used ldc as the row count).
 * These are metamorphic checks - strided/padded MUST equal the tight call bit-for-bit, on the same ctx. */

/* Build the contiguous weight for a dtype + report its block geometry (elems, bytes) for the strided copy. */
static void* build_weight(int dtype, int m, int k, int* be, int* bb) {
    float* W = malloc(4llu*(size_t)m*k); jam_ref_fill(W,(size_t)m*k,7);
    void* WQ = NULL;
    switch (dtype) {
        case JAM_F32:   *be=1;  *bb=4; WQ=malloc(4llu*(size_t)m*k); memcpy(WQ,W,4llu*(size_t)m*k); break;
        case JAM_F16:   *be=1;  *bb=2; { uint16_t* H=malloc(2llu*(size_t)m*k); for(size_t i=0;i<(size_t)m*k;i++) H[i]=jam_ref_f2h(W[i]); WQ=H; } break;
        case JAM_BF16:  *be=1;  *bb=2; { uint16_t* H=malloc(2llu*(size_t)m*k); for(size_t i=0;i<(size_t)m*k;i++) H[i]=f2bf16(W[i]);    WQ=H; } break;
        case JAM_Q8_0:  *be=32; *bb=(int)sizeof(jam_ref_blk);       WQ=jam_ref_quant_q8_0(W,m,k);  break;
        case JAM_MXFP4: *be=32; *bb=(int)sizeof(jam_ref_mxfp4_blk); WQ=jam_ref_quant_mxfp4(W,m,k); break;
        case JAM_NVFP4: *be=64; *bb=(int)sizeof(jam_ref_nvfp4_blk); WQ=jam_ref_quant_nvfp4(W,m,k); break;
        case JAM_Q1_0:  *be=128; *bb=(int)sizeof(jam_ref_q1_0_blk); WQ=jam_ref_quant_q1_0(W,m,k);  break;
        case JAM_Q2_0:   *be=64;  *bb=18; WQ=lowbit_quant(dtype,W,m,k); break;
        case JAM_PQ2_0:  *be=128; *bb=34; WQ=lowbit_quant(dtype,W,m,k); break;
        case JAM_PTQ1_0: *be=128; *bb=28; WQ=lowbit_quant(dtype,W,m,k); break;
        default: {   /* GGUF block builders: Q4_K/Q5_K/Q6_K (k%256, 256-elem) and Q4_0 (k%32) */
            float* dq=malloc(4llu*(size_t)m*k); float* mn=malloc(4llu*(size_t)m*k);
            if      (dtype==JAM_Q4_K) { *be=256; *bb=144; WQ=jam_ref_make_q4k(m,k,7,dq,mn); }
            else if (dtype==JAM_Q5_K) { *be=256; *bb=176; WQ=jam_ref_make_q5k(m,k,7,dq,mn); }
            else if (dtype==JAM_Q6_K) { *be=256; *bb=210; WQ=jam_ref_make_q6k(m,k,7,dq,mn); }
            else if (dtype==JAM_Q5_0) { *be=32;  *bb=22;  WQ=jam_ref_make_q5_0(m,k,7,dq,mn); }
            else                      { *be=32;  *bb=18;  WQ=jam_ref_make_q4_0(m,k,7,dq,mn); }
            free(dq); free(mn);
        }
    }
    free(W); return WQ;
}

/* Copy a row-major block weight into a wider row stride (ldw = k+pad), with 0xA5 garbage in the padding  -
 * which the kernel MUST ignore (it only reads the first k/be blocks per row). */
static void* stride_weight(const void* W, int m, int k, int pad, int be, int bb) {
    size_t real=(size_t)(k/be)*bb, str=(size_t)((k+pad)/be)*bb;
    uint8_t* S = malloc((size_t)m*str);
    for (int r=0;r<m;r++) {
        memcpy(S+(size_t)r*str, (const uint8_t*)W+(size_t)r*real, real);
        memset(S+(size_t)r*str+real, 0xA5, str-real);
    }
    return S;
}

static void suite_layout(int dtype, const char* name, int m, int n, int k) {
    int be, bb;
    void* WQ = build_weight(dtype, m, k, &be, &bb);
    int pad = be;                                  /* one extra (garbage) block per row -> ldw = k+pad */
    void* WS = stride_weight(WQ, m, k, pad, be, bb);
    int ldc2 = m + 3;                              /* padded output: 3 gap columns per token */
    int lda2 = k + 7;                              /* strided activations: 7 poisoned gap floats per token */
    float* B  = malloc(4llu*(size_t)n*k); jam_ref_fill(B,(size_t)n*k,9);
    float* BS = malloc(4llu*(size_t)n*lda2);
    for (int t=0;t<n;t++) {
        memcpy(BS+(size_t)t*lda2, B+(size_t)t*k, 4llu*(size_t)k);
        for (int g=k;g<lda2;g++) BS[(size_t)t*lda2+g] = NAN;
    }
    float* Cc = malloc(4llu*(size_t)m*n);          /* tight reference (per context) */
    float* Cs = malloc(4llu*(size_t)m*n);
    float* Cp = malloc(4llu*(size_t)ldc2*n);
    for (int c=0;c<NCTX;c++) {
        memset(Cc,0,4llu*(size_t)m*n);
        jam_mm(CTX[c].c, WQ, dtype, k, B, JAM_F32, k, Cc, JAM_F32, m, m, n, k);

        /* (1) strided weight (ldw>k) must reproduce the tight result bit-for-bit */
        ++g_checks; memset(Cs,0,4llu*(size_t)m*n);
        int st1 = jam_mm(CTX[c].c, WS, dtype, k+pad, B, JAM_F32, k, Cs, JAM_F32, m, m, n, k);
        int bad1=0; for (size_t i=0;i<(size_t)m*n;i++) if (Cc[i]!=Cs[i]) ++bad1;
        if (st1||bad1){ printf("  [FAIL] %-5s ldw>k  %-15s %dx%dx%d bad=%d st=%d\n",name,CTX[c].lbl,m,n,k,bad1,st1); ++g_fail; }

        /* (2) padded output (ldc>m): features match the tight result AND the gap [m,ldc) stays untouched */
        ++g_checks;
        for (size_t i=0;i<(size_t)ldc2*n;i++) Cp[i] = -123456.0f;     /* sentinel */
        int st2 = jam_mm(CTX[c].c, WQ, dtype, k, B, JAM_F32, k, Cp, JAM_F32, ldc2, m, n, k);
        int bad2=0;
        for (int t=0;t<n;t++) {
            for (int f=0;f<m;f++)    if (Cp[(size_t)t*ldc2+f] != Cc[(size_t)t*m+f])  ++bad2;   /* result */
            for (int f=m;f<ldc2;f++) if (Cp[(size_t)t*ldc2+f] != -123456.0f)          ++bad2;   /* gap untouched */
        }
        if (st2||bad2){ printf("  [FAIL] %-5s ldc>m  %-15s %dx%dx%d bad=%d st=%d\n",name,CTX[c].lbl,m,n,k,bad2,st2); ++g_fail; }

        /* (3) a re-run must be bit-identical (kernels are stateless - no weight-keyed caching) */
        ++g_checks;
        memset(Cs,0,4llu*(size_t)m*n);
        int st3 = jam_mm(CTX[c].c, WQ, dtype, k, B, JAM_F32, k, Cs, JAM_F32, m, m, n, k);
        int bad3=0; for (size_t i=0;i<(size_t)m*n;i++) if (Cc[i]!=Cs[i]) ++bad3;
        if (st3||bad3){ printf("  [FAIL] %-5s re-run %-15s %dx%dx%d bad=%d st=%d\n",name,CTX[c].lbl,m,n,k,bad3,st3); ++g_fail; }

        /* (4) strided activations (lda>k): poisoned NaN gap [k,lda) must be ignored */
        ++g_checks; memset(Cs,0,4llu*(size_t)m*n);
        int st4 = jam_mm(CTX[c].c, WQ, dtype, k, BS, JAM_F32, lda2, Cs, JAM_F32, m, m, n, k);
        int bad4=0; for (size_t i=0;i<(size_t)m*n;i++) if (Cc[i]!=Cs[i]) ++bad4;
        if (st4||bad4){ printf("  [FAIL] %-5s lda>k  %-15s %dx%dx%d bad=%d st=%d\n",name,CTX[c].lbl,m,n,k,bad4,st4); ++g_fail; }
    }
    free(WQ); free(WS); free(B); free(BS); free(Cc); free(Cs); free(Cp);
}

/* Packed twin of suite_layout. Packed rows are always dense (the layout contract fixes ldw == k),
 * so the live hazards are the OUTPUT stride and statelessness - and the packed kernels are exactly
 * the "group kernels" whose ldc-as-row-count confusion this suite exists to catch. suite_layout's
 * m=37 can never pack (m % 4), which is how the packed dtypes went uncovered here; m=36 also keeps
 * the metal MMA M-edge (tile-unaligned) in play. Skips contexts that never advertise the layout. */
static void suite_layout_packed(int dtype, const char* name, int m, int n, int k) {
    int be, bb;
    void* WQ = build_weight(dtype, m, k, &be, &bb);
    uint8_t* WP = malloc((size_t)(m/4) * jam_ref_pack_group_bytes(dtype, k));
    jam_ref_pack(dtype, WP, WQ, m, k);
    int ldc2 = m + 3;
    float* B  = malloc(4llu*(size_t)n*k); jam_ref_fill(B,(size_t)n*k,9);
    float* Cc = malloc(4llu*(size_t)m*n);
    float* Cs = malloc(4llu*(size_t)m*n);
    float* Cp = malloc(4llu*(size_t)ldc2*n);
    for (int c=0;c<NCTX;c++) {
        if (jam_pack_size(CTX[c].c, (int32_t)dtype, m, k) == 0) continue;
        ++g_checks; memset(Cc,0,4llu*(size_t)m*n);
        int st0 = jam_mm(CTX[c].c, WP, dtype|JAM_PACKED, k, B, JAM_F32, k, Cc, JAM_F32, m, m, n, k);
        if (st0){ printf("  [FAIL] %-5s tight  %-15s %dx%dx%d st=%d\n",name,CTX[c].lbl,m,n,k,st0); ++g_fail; continue; }

        /* (1) padded output (ldc>m): matches the tight result AND the gap [m,ldc) stays untouched */
        ++g_checks;
        for (size_t i=0;i<(size_t)ldc2*n;i++) Cp[i] = -123456.0f;     /* sentinel */
        int st1 = jam_mm(CTX[c].c, WP, dtype|JAM_PACKED, k, B, JAM_F32, k, Cp, JAM_F32, ldc2, m, n, k);
        int bad1=0;
        for (int t=0;t<n;t++) {
            for (int f=0;f<m;f++)    if (Cp[(size_t)t*ldc2+f] != Cc[(size_t)t*m+f])  ++bad1;   /* result */
            for (int f=m;f<ldc2;f++) if (Cp[(size_t)t*ldc2+f] != -123456.0f)          ++bad1;   /* gap */
        }
        if (st1||bad1){ printf("  [FAIL] %-5s ldc>m  %-15s %dx%dx%d bad=%d st=%d\n",name,CTX[c].lbl,m,n,k,bad1,st1); ++g_fail; }

        /* (2) a re-run must be bit-identical (kernels are stateless) */
        ++g_checks; memset(Cs,0,4llu*(size_t)m*n);
        int st2 = jam_mm(CTX[c].c, WP, dtype|JAM_PACKED, k, B, JAM_F32, k, Cs, JAM_F32, m, m, n, k);
        int bad2=0; for (size_t i=0;i<(size_t)m*n;i++) if (Cc[i]!=Cs[i]) ++bad2;
        if (st2||bad2){ printf("  [FAIL] %-5s re-run %-15s %dx%dx%d bad=%d st=%d\n",name,CTX[c].lbl,m,n,k,bad2,st2); ++g_fail; }
    }
    free(WQ); free(WP); free(B); free(Cc); free(Cs); free(Cp);
}

/* Saturation / extreme inputs for the Q8_0 int8 dot - the one place a real accumulator cliff lives. Weights
 * AND activations at constant magnitude so EVERY value quantizes to ±127: this maximizes the maddubs int16
 * intermediate to 127·127·2 = 32258 (just under 32767 - the exact margin the sign-trick |a|·sign(w) buys vs
 * the naive (a+128) path, which would overflow to 64770), and maxes the vpdpbusd int32 accumulation. mode 1
 * is a huge-dynamic-range block (one ±max, rest ~0) that drives the requant clamp. Random data never sits
 * here. Reference = the requant-B dot (== exact for these inputs); an int16 wrap shows as a huge error or NaN. */
static void suite_extreme(int m, int n, int k, int mode) {
    int nb=k/32;
    float* W=malloc(4llu*(size_t)m*k); float* B=malloc(4llu*(size_t)n*k); float* C=malloc(4llu*(size_t)m*n);
    double* R=malloc(8llu*(size_t)m*n);
    for (size_t i=0;i<(size_t)m*k;i++) W[i] = (((i ^ (i>>3)) & 1) ? -8.0f : 8.0f);            /* |W|=8 -> qs=±127 */
    if (mode==1) for (size_t i=0;i<(size_t)n*k;i++) B[i] = (i%32==0) ? 1.0e4f : 1.0e-3f;        /* dyn range */
    else         for (size_t i=0;i<(size_t)n*k;i++) B[i] = (((i ^ (i>>2)) & 1) ? -8.0f : 8.0f); /* qa=±127 */
    jam_ref_blk* WQ = jam_ref_quant_q8_0(W,m,k);
    /* mode 2: every negative weight byte becomes -128, the sign-trick edge (|-128| must read as u8 128;
     * sign() cannot negate it). Symmetric quantizers never emit it, other GGUF writers may. */
    if (mode==2) for (size_t i=0;i<(size_t)m*nb;i++) for (int e=0;e<32;e++) if (WQ[i].qs[e]<0) WQ[i].qs[e]=-128;
    for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
        double s=0;
        for (int b=0;b<nb;b++) {
            jam_ref_blk* w=&WQ[(size_t)i*nb+b]; float d=jam_ref_h2f(w->d); const float* bb=B+(size_t)j*k+b*32;
            float amax=0; for (int e=0;e<32;e++){ float a=fabsf(bb[e]); if(a>amax)amax=a; }
            float dB=amax/127.f, id=dB>0?1.f/dB:0.f;
            for (int e=0;e<32;e++){ int qb=(int)lrintf(bb[e]*id); if(qb>127)qb=127; else if(qb<-128)qb=-128; s += (double)d*dB*w->qs[e]*qb; }
        }
        R[(size_t)i*n+j]=s;
    }
    for (int c=0;c<NCTX;c++) {
        ++g_checks; memset(C,0,4llu*(size_t)m*n);
        int st=jam_mm(CTX[c].c, WQ, JAM_Q8_0, k, B, JAM_F32, k, C, JAM_F32, m, m, n, k);
        int bad=0;
        for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
            double kr=C[(size_t)j*m+i], ref=R[(size_t)i*n+j];
            if (!(kr==kr) || fabs(kr-ref) > 1e-2 + 1e-3*fabs(ref)) ++bad;   /* NaN or int16-wrap -> huge error */
        }
        if (st||bad){ printf("  [FAIL] Q8x%d  %-15s %dx%dx%d bad=%d st=%d\n",mode,CTX[c].lbl,m,n,k,bad,st); ++g_fail; }
    }
    free(W);free(B);free(C);free(R);free(WQ);
}

/* Adversarial activations: degenerate scales + rounding edges the RUNTIME requant must survive. Token 0 is
 * all-zero (amax=0 -> the 1/dA divide cliff: an unguarded kernel yields Inf/NaN), token 1 all-equal (every
 * requant pinned to ±127), token 2 a tiny but nonzero scale, the rest a mix of large / negative / half-integer
 * values (round-to-nearest ties). The output must be FINITE everywhere, and the all-zero token must give a
 * zero output column on every kernel (Sum w*0 == 0). Metamorphic - no per-dtype reference needed. */
static void suite_adversarial(int dtype, const char* name, int m, int n, int k) {
    int be, bb; void* WQ = build_weight(dtype, m, k, &be, &bb);
    float* B = malloc(4llu*(size_t)n*k); float* C = malloc(4llu*(size_t)m*n);
    for (int j=0;j<n;j++) for (int e=0;e<k;e++) {
        float v;
        if      (j==0) v = 0.0f;                                         /* amax=0 -> divide guard */
        else if (j==1) v = 3.0f;                                         /* all equal -> requant ±127 */
        else if (j==2) v = 1e-6f;                                        /* tiny but nonzero scale */
        else v = (e%32==0) ? 127.0f : (float)(((e+j)%32)-16) + 0.5f;     /* pinned dA=1 -> exact .5 ties */
        B[(size_t)j*k+e] = v;
    }
    for (int c=0;c<NCTX;c++) {
        ++g_checks; memset(C,0,4llu*(size_t)m*n);
        jam_mm(CTX[c].c, WQ, dtype, k, B, JAM_F32, k, C, JAM_F32, m, m, n, k);
        int nan=0, zc=0;
        for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
            float v = C[(size_t)j*m+i];
            if (!isfinite(v)) ++nan;
            if (j==0 && v != 0.0f) ++zc;
        }
        if (nan||zc){ printf("  [FAIL] %-5s adversarial %-14s nan=%d zerocol=%d\n",name,CTX[c].lbl,nan,zc); ++g_fail; }
    }
    /* Packed twin: the same degenerate activations through the packed gemv (n==1) / group prefill
     * kernels - they share the requant fan but consume ad/asum through different code. */
    size_t pgb = jam_ref_pack_group_bytes(dtype, k);
    if (pgb && m % 4 == 0) {
        uint8_t* WP = malloc((size_t)(m/4)*pgb);
        jam_ref_pack(dtype, WP, WQ, m, k);
        for (int c=0;c<NCTX;c++) {
            if (jam_pack_size(CTX[c].c, (int32_t)dtype, m, k) == 0) continue;
            ++g_checks; memset(C,0,4llu*(size_t)m*n);
            jam_mm(CTX[c].c, WP, dtype|JAM_PACKED, k, B, JAM_F32, k, C, JAM_F32, m, m, n, k);
            int nan=0, zc=0;
            for (int i=0;i<m;i++) for (int j=0;j<n;j++) {
                float v = C[(size_t)j*m+i];
                if (!isfinite(v)) ++nan;
                if (j==0 && v != 0.0f) ++zc;
            }
            if (nan||zc){ printf("  [FAIL] %-4sp adversarial %-14s nan=%d zerocol=%d\n",name,CTX[c].lbl,nan,zc); ++g_fail; }
        }
        free(WP);
    }
    free(WQ); free(B); free(C);
}

/* ---- decode (n == 1): every kernel against the GGUF bytes themselves ----
 * The suites above check a kernel against the weights their builder meant to write, to a loose 2e-2.
 * Here a scalar decoder reads the BYTES (ggml's definitions, nothing shared with the kernels), which
 * makes any byte pattern a test: random and saturated codes and scales, where a kernel's shortcuts
 * (codes left biased and corrected through the column's code sum, bit fields inserted unmasked, int8
 * dots) would overflow or read a neighbour's bits. */
static float half_at(const uint8_t* p) { uint16_t h; memcpy(&h, p, 2); return jam_ref_h2f(h); }

/* One row of k weights, as doubles, from its GGUF bytes. Returns a row's bytes. With c, also each weight's
 * constant part, what code 0 decodes to: a kernel that leaves the codes unsigned takes it out separately. */
static size_t decode_row(int dt, const uint8_t* b, int k, double* w, double* c) {
    static double unused[8192];   /* ponytail: the longest test row is 4608 */
    if (!c) c = unused;
    for (int e = 0; e < k; ++e) c[e] = 0;
    switch (dt) {
        case JAM_Q8_0:
            for (int i = 0; i < k / 32; ++i, b += 34, w += 32)
                for (int e = 0; e < 32; ++e) w[e] = (double) half_at(b) * (int8_t) b[2 + e];
            return (size_t) k / 32 * 34;
        case JAM_Q4_0:
            for (int i = 0; i < k / 32; ++i, b += 18, w += 32)
                for (int e = 0; e < 16; ++e) {
                    w[e] = (double) half_at(b) * ((b[2 + e] & 15) - 8); w[e + 16] = (double) half_at(b) * ((b[2 + e] >> 4) - 8);
                    c[i * 32 + e] = c[i * 32 + e + 16] = -8.0 * half_at(b);
                }
            return (size_t) k / 32 * 18;
        case JAM_Q5_0:
            for (int i = 0; i < k / 32; ++i, b += 22, w += 32) {
                uint32_t qh; memcpy(&qh, b + 2, 4);
                for (int e = 0; e < 16; ++e) {
                    w[e]      = (double) half_at(b) * ((int) ((b[6 + e] & 15) | ((qh >> e) & 1) << 4) - 16);
                    w[e + 16] = (double) half_at(b) * ((int) ((b[6 + e] >> 4) | ((qh >> (e + 16)) & 1) << 4) - 16);
                    c[i * 32 + e] = c[i * 32 + e + 16] = -16.0 * half_at(b);
                }
            }
            return (size_t) k / 32 * 22;
        case JAM_MXFP4:
            for (int i = 0; i < k / 32; ++i, b += 17, w += 32)
                for (int e = 0; e < 16; ++e) {
                    w[e]      = jam_ref_mxfp4_decode(b[1 + e] & 15, jam_ref_mxfp4_dhalf(b[0]));
                    w[e + 16] = jam_ref_mxfp4_decode(b[1 + e] >> 4, jam_ref_mxfp4_dhalf(b[0]));
                }
            return (size_t) k / 32 * 17;
        case JAM_Q4_K: case JAM_Q5_K: {
            const int q5 = dt == JAM_Q5_K;
            for (int i = 0; i < k / 256; ++i, b += q5 ? 176 : 144, w += 256) {
                uint8_t sc[8], mn[8]; jam_ref_scales_mins(b + 4, sc, mn);
                const uint8_t* qh = b + 16; const uint8_t* ql = b + (q5 ? 48 : 16);
                for (int g = 0; g < 4; ++g) for (int e = 0; e < 32; ++e) {
                    const int lo = (ql[g * 32 + e] & 15) + (q5 && (qh[e] & (1 << 2 * g)) ? 16 : 0);
                    const int hi = (ql[g * 32 + e] >> 4) + (q5 && (qh[e] & (2 << 2 * g)) ? 16 : 0);
                    w[g * 64 + e]      = (double) half_at(b) * sc[2 * g] * lo - (double) half_at(b + 2) * mn[2 * g];
                    w[g * 64 + 32 + e] = (double) half_at(b) * sc[2 * g + 1] * hi - (double) half_at(b + 2) * mn[2 * g + 1];
                    c[i * 256 + g * 64 + e]      = -(double) half_at(b + 2) * mn[2 * g];
                    c[i * 256 + g * 64 + 32 + e] = -(double) half_at(b + 2) * mn[2 * g + 1];
                }
            }
            return (size_t) k / 256 * (q5 ? 176 : 144);
        }
        default:   /* JAM_Q6_K */
            for (int i = 0; i < k / 256; ++i, b += 210, w += 256)
                for (int h = 0; h < 2; ++h) for (int e = 0; e < 32; ++e) {
                    const uint8_t* ql = b + h * 64; const uint8_t qh = b[128 + h * 32 + e];
                    const int8_t* sc = (const int8_t*) b + 192 + h * 8 + e / 16;
                    const int q[4] = { (ql[e] & 15) | (qh & 3) << 4, (ql[e + 32] & 15) | ((qh >> 2) & 3) << 4,
                                       (ql[e] >> 4) | ((qh >> 4) & 3) << 4, (ql[e + 32] >> 4) | (qh >> 6) << 4 };
                    for (int g = 0; g < 4; ++g) {
                        w[h * 128 + g * 32 + e] = (double) half_at(b + 208) * sc[2 * g] * (q[g] - 32);
                        c[i * 256 + h * 128 + g * 32 + e] = (double) half_at(b + 208) * sc[2 * g] * -32;
                    }
                }
            return (size_t) k / 256 * 210;
    }
}

/* The decoder above is this suite's oracle, so it is checked too: against the values the block builders
 * say they wrote (their own arithmetic, in float), over every row of a small weight. */
static void suite_decode_oracle(void) {
    static const struct { int dt; const char* nm; kq_build build; } D[] = { {JAM_Q4_0, "Q4_0", jam_ref_make_q4_0},
        {JAM_Q5_0, "Q5_0", jam_ref_make_q5_0}, {JAM_Q4_K, "Q4_K", jam_ref_make_q4k}, {JAM_Q5_K, "Q5_K", jam_ref_make_q5k},
        {JAM_Q6_K, "Q6_K", jam_ref_make_q6k} };
    enum { M = 5, K = 768 };
    static float dq[M * K], mn[M * K]; static double w[K];
    for (unsigned d = 0; d < sizeof D / sizeof *D; ++d) {
        uint8_t* W = D[d].build(M, K, 3, dq, mn);
        int bad = 0; size_t rowb = 0;
        for (int i = 0; i < M; ++i) {
            rowb = decode_row(D[d].dt, W + (size_t) i * rowb, K, w, NULL);
            for (int e = 0; e < K; ++e) if (!(fabs(w[e] - dq[i * K + e]) <= 1e-6 * fabs(w[e]) + 1e-9)) ++bad;
        }
        ++g_checks;
        if (bad) { printf("  [FAIL] %-5s decode oracle: %d of %d weights differ from the builder's\n", D[d].nm, bad, M * K); ++g_fail; }
        free(W);
    }
}

/* Weight bytes for fill f: 0 the builder's, 1 random bytes, 2.. one byte everywhere (codes and integer
 * scales at their extremes). The float scales stay sane: an fp16 NaN is not a weight. */
static uint8_t* decode_fill(int dt, int m, int k, int f) {
    static const uint8_t same[] = { 0xFF, 0x7F, 0x80, 0x00 };
    int be, bb; uint8_t* W = build_weight(dt, m, k, &be, &bb);
    const size_t blocks = (size_t) m * (k / be);
    if (f == 0) return W;
    unsigned r = 12345u + (unsigned) dt;
    for (size_t i = 0; i < blocks * bb; ++i) { r = r * 1664525u + 1013904223u; W[i] = f == 1 ? (uint8_t) (r >> 24) : same[f - 2]; }
    for (size_t i = 0; i < blocks; ++i) {
        uint8_t* b = W + i * bb;
        const uint16_t d = jam_ref_f2h(0.01f + 0.001f * (float) (i % 7)), dmin = jam_ref_f2h(0.02f + 0.001f * (float) (i % 5));
        if (dt == JAM_MXFP4) b[0] = (uint8_t) (118 + i % 12);
        else memcpy(b + (dt == JAM_Q6_K ? 208 : 0), &d, 2);
        if (dt == JAM_Q4_K || dt == JAM_Q5_K) memcpy(b + 2, &dmin, 2);
    }
    return W;
}

/* A decode's error in units of its |w|.|a|: the int8 kernels are exact up to the float sum over the
 * blocks, 1.1e-6 at worst on every level of x86, the M3 and the A76. A wrong code, bias or scale is 1e-3
 * and up. */
#define DECODE_TOL 4e-6
static double g_decode_worst[JAM_Q1_0 + 1];   /* per dtype, over the int8 kernels */

static void suite_decode(int dt, const char* name, int k) {
    enum { M = 23 };   /* 5 groups of 4 rows + 3 rows of tail */
    float* A = malloc(4 * (size_t) k); double* w = malloc(8 * (size_t) k);
    double RQ[M], RX[M], L1[M]; float C[NCTX][M], C20[M];
    for (int f = 0; f < 6; ++f) for (int act = 0; act < 3; ++act) {
        uint8_t* W = decode_fill(dt, M, k, f);
        jam_ref_fill(A, (size_t) k, 31 + (unsigned) act);
        if (act == 1) for (int e = 0; e < k; ++e) A[e] = 3.0f;                 /* every code pinned to 127 */
        if (act == 2) {                                                        /* ... signed as row 0's weights: */
            decode_row(dt, W, k, w, NULL);                                     /* the largest dot there is */
            for (int e = 0; e < k; ++e) A[e] = w[e] < 0 ? -3.0f : 3.0f;
        }
        size_t rowb = 0;   /* a row's bytes, known after the first */
        for (int i = 0; i < M; ++i) {
            rowb = decode_row(dt, W + (size_t) i * rowb, k, w, NULL);
            RQ[i] = RX[i] = L1[i] = 0;
            for (int b = 0; b < k / 32; ++b) {   /* the kernels' activation: int8 codes, a scale per 32 */
                const float* a = A + b * 32;
                float amax = 0; for (int e = 0; e < 32; ++e) if (fabsf(a[e]) > amax) amax = fabsf(a[e]);
                const float dA = amax / 127.f, id = dA > 0 ? 1.f / dA : 0.f;
                for (int e = 0; e < 32; ++e) {
                    int qa = (int) lrintf(a[e] * id); if (qa > 127) qa = 127; else if (qa < -128) qa = -128;
                    RQ[i] += w[b * 32 + e] * ((double) qa * dA); RX[i] += w[b * 32 + e] * a[e];
                    L1[i] += fabs(w[b * 32 + e] * a[e]);
                }
            }
        }
        for (int c = 0; c < NCTX; ++c) {
            ++g_checks;
            int st = jam_mm(CTX[c].c, W, dt, k, A, JAM_F32, k, C[c], JAM_F32, M, M, 1, k), bad = 0;
            const int int8 = jam_context_isa(CTX[c].c) != JAM_ISA_GENERIC;   /* the floor is float32 all the way: 2.5e-5 */
            for (int i = 0; i < M; ++i) {   /* the requantized value, or the exact one on the float floor */
                double err = fabs(C[c][i] - RQ[i]); if (fabs(C[c][i] - RX[i]) < err) err = fabs(C[c][i] - RX[i]);
                if (L1[i] > 0) err /= L1[i];
                if (int8 && err > g_decode_worst[dt]) g_decode_worst[dt] = err;
                if (!(err <= (int8 ? DECODE_TOL : 1e-4))) ++bad;   /* !(<=): a NaN fails */
            }
            /* Bits: the first 20 rows alone give the 23's first 20 (whole 4-row groups either way), and
             * the same level at another thread count gives the same 23. */
            st |= jam_mm(CTX[c].c, W, dt, k, A, JAM_F32, k, C20, JAM_F32, 20, 20, 1, k);
            if (memcmp(C20, C[c], 20 * sizeof(float))) ++bad;
            for (int o = 0; o < c; ++o)
                if (jam_context_isa(CTX[o].c) == jam_context_isa(CTX[c].c) && memcmp(C[o], C[c], sizeof C[c])) ++bad;
            if (st || bad) {
                printf("  [FAIL] %-5s decode %-15s k=%d fill=%d act=%d bad=%d st=%d\n", name, CTX[c].lbl, k, f, act, bad, st);
                ++g_fail;
            }
        }
        free(W);
    }
    free(A); free(w);
}

/* ---- prefill (n > 1): the same bytes, fills and bound, on the tiles and bands ----
 * A kernel quantizes the activations to int8 with one scale per NG[g] elements, its own choice (32, or the
 * 256 of the AVX-512 K-quant band), so the reference is the nearest of those requantized dots. */
static const int NG[] = { 32, 256 };
enum { NNG = sizeof NG / sizeof *NG,
       NR = 2 * NNG + 1 };   /* per NG: every weight on the codes, or its constant part on the float activations; then exact */
static double g_mm_worst[JAM_Q1_0 + 1];

static void suite_mm(int dt, const char* name, int n, int k) {
    enum { M = 71 };   /* two 32-row bands and 7 rows: groups of 16, 8 and 4, and a tail of 3 */
    float* A = malloc(4 * (size_t) n * k); double* w = malloc(8 * (size_t) k); double* wc = malloc(8 * (size_t) k); double* aq = malloc(8 * (size_t) NNG * n * k);
    double* R = malloc(8 * (size_t) NR * M * n); double* L1 = malloc(8 * (size_t) M * n);
    float* C = malloc(4 * (size_t) NCTX * M * n);
    for (int f = 0; f < 6; ++f) for (int act = 0; act < 3; ++act) {
        uint8_t* W = decode_fill(dt, M, k, f);
        jam_ref_fill(A, (size_t) n * k, 41 + (unsigned) act);
        const size_t rowb = decode_row(dt, W, k, w, NULL);
        for (int j = 0; j < n && act; ++j) {   /* 1: every code pinned to 127; 2: signed as a row's weights */
            if (act == 2) decode_row(dt, W + (size_t) (j % M) * rowb, k, w, NULL);
            for (int e = 0; e < k; ++e) A[(size_t) j * k + e] = (act == 2 && w[e] < 0 ? -3.0f : 3.0f) * (float) (j + 1) / (float) n;
        }
        for (int g = 0; g < NNG; ++g) for (int j = 0; j < n; ++j) for (int b = 0; b < k / NG[g]; ++b) {
            const float* a = A + (size_t) j * k + b * NG[g]; double* q = aq + ((size_t) g * n + j) * k + b * NG[g];
            float amax = 0; for (int e = 0; e < NG[g]; ++e) if (fabsf(a[e]) > amax) amax = fabsf(a[e]);
            const float dA = amax / 127.f, id = dA > 0 ? 1.f / dA : 0.f;
            for (int e = 0; e < NG[g]; ++e) {
                int qa = (int) lrintf(a[e] * id); if (qa > 127) qa = 127; else if (qa < -128) qa = -128;
                q[e] = (double) qa * dA;
            }
        }
        for (int i = 0; i < M; ++i) {
            decode_row(dt, W + (size_t) i * rowb, k, w, wc);
            for (int j = 0; j < n; ++j) {
                double x = 0, l1 = 0;
                for (int e = 0; e < k; ++e) { x += w[e] * A[(size_t) j * k + e]; l1 += fabs(w[e] * A[(size_t) j * k + e]); }
                R[(size_t) (NR - 1) * M * n + (size_t) i * n + j] = x; L1[(size_t) i * n + j] = l1;
                for (int g = 0; g < NNG; ++g) {
                    const double* q = aq + ((size_t) g * n + j) * k; double s = 0, t = 0;
                    for (int e = 0; e < k; ++e) { s += w[e] * q[e]; t += (w[e] - wc[e]) * q[e] + wc[e] * A[(size_t) j * k + e]; }
                    R[((size_t) g * M + i) * n + j] = s; R[((size_t) (NNG + g) * M + i) * n + j] = t;
                }
            }
        }
        for (int c = 0; c < NCTX; ++c) {
            float* Cc = C + (size_t) c * M * n;
            ++g_checks;
            int st = jam_mm(CTX[c].c, W, dt, k, A, JAM_F32, k, Cc, JAM_F32, M, M, n, k), bad = 0;
            /* the float floor is 2.5e-5; Metal's prefill (n >= 16) stages its operands as halves, 8.4e-4 */
            const int isa = jam_context_isa(CTX[c].c);
            const double tol = isa == JAM_ISA_GENERIC ? 1e-4 : isa == JAM_ISA_METAL && n >= 16 ? 2e-3 : DECODE_TOL;
            for (int i = 0; i < M; ++i) for (int j = 0; j < n; ++j) {
                double err = INFINITY;
                for (int g = 0; g < NR; ++g) { const double d = fabs(Cc[(size_t) j * M + i] - R[((size_t) g * M + i) * n + j]); if (d < err) err = d; }
                if (L1[(size_t) i * n + j] > 0) err /= L1[(size_t) i * n + j];
                if (tol == DECODE_TOL && err > g_mm_worst[dt]) g_mm_worst[dt] = err;
                if (!(err <= tol)) ++bad;
            }
            for (int o = 0; o < c; ++o)   /* bits: the same level at another thread count */
                if (jam_context_isa(CTX[o].c) == jam_context_isa(CTX[c].c) && memcmp(C + (size_t) o * M * n, Cc, 4 * (size_t) M * n)) ++bad;
            if (st || bad) {
                printf("  [FAIL] %-5s mm %-15s n=%d k=%d fill=%d act=%d bad=%d st=%d\n", name, CTX[c].lbl, n, k, f, act, bad, st);
                ++g_fail;
            }
        }
        free(W);
    }
    free(A); free(w); free(wc); free(aq); free(R); free(L1); free(C);
}

/* ---- API surface: contexts, options, errors, dispatch codes, the concurrency guard ----
 * A host parallel callback that, the first time jam calls it (so we're INSIDE a jam_mm, busy=1),
 * re-enters jam_mm on the SAME context - which must return JAM_EBUSY (the serial-stream guard) - then
 * runs the real work. */
static jam_context* g_reentry_ctx; static int g_reentry_status;
/* A host executor that lies: every slice carries slot 5 on a 2-thread context. */
static void badtid_pfor(int32_t n, jam_task_fn task, void* task_user, void* user) {
    (void) user;
    for (int i = 0; i < n; i++) task(i, i+1, 5, task_user);
}

static void reentry_pfor(int32_t n, jam_task_fn task, void* task_user, void* user) {
    (void) user;
    if (g_reentry_status == 99) {
        float w[32] = {0}, a[32] = {0}, c[1];   /* never read: the guard refuses first */
        g_reentry_status = jam_mm(g_reentry_ctx, w, JAM_F32, 32, a, JAM_F32, 32, c, JAM_F32, 1, 1, 1, 32);
    }
    for (int i = 0; i < n; i++) task(i, i+1, 0, task_user);
}

/* A level of the OTHER architecture: a cap jam must refuse here. */
#if defined(__x86_64__) || defined(_M_X64)
#define FOREIGN_ISA JAM_ISA_NEON
#else
#define FOREIGN_ISA JAM_ISA_AVX2
#endif

#if defined(__aarch64__)
/* The ARM prefill band (jam_band8_neon.inc) runs for every
 * quantized format where they are bound, and only from 8 columns up. The correctness suites cannot
 * tell: a band that silently fell back to the row kernels would pass them. The fan-out widths can,
 * through the host executor: a band call fans the requant over groups of 4 columns and then one unit per worker (the tiles are claimed inside), where the row kernels fan the m
 * rows in 4-row tiles. The band also takes every packed layout. */
static int g_fan[4], g_nfan;
static void record_pfor(int32_t n, jam_task_fn task, void* task_user, void* user) {
    (void) user;
    if (g_nfan < 4) g_fan[g_nfan] = n;
    ++g_nfan;
    task(0, n, 0, task_user);
}
/* jam_ref_quant_mxfp4 in the K-quant builders' shape */
static uint8_t* make_mxfp4(int m, int k, unsigned seed, float* s1, float* s2) {
    (void) s2; jam_ref_fill(s1, (size_t) m * k, seed);
    return (uint8_t*) jam_ref_quant_mxfp4(s1, m, k);
}
static void suite_band_path(void) {
    #define OK(label, cond) do { ++g_checks; if (!(cond)) { printf("  [FAIL] band  %s\n", label); ++g_fail; } } while(0)
    enum { m = 64, n = 16, k = 256, threads = 3 };
    jam_context_options cfg; memset(&cfg, 0, sizeof cfg);
    cfg.parallel = record_pfor; cfg.threads = threads; cfg.max_isa = JAM_ISA_DOTPROD;
    jam_context* c = jam_context_new(&cfg);
    if (!c || jam_context_isa(c) != JAM_ISA_DOTPROD) { if (c) jam_context_free(c); return; }   /* no dotprod here */
    float* Wf = malloc(4ul * m * k); float* A = malloc(4ul * n * k); float* C = malloc(4ul * m * n);
    float* s1 = malloc(4ul * m * k); float* s2 = malloc(4ul * m * k);   /* the makers' dequant scratch */
    jam_ref_fill(Wf, (size_t) m * k, 1); jam_ref_fill(A, (size_t) n * k, 2);
    struct { int dt; const char* nm; void* w; } F[] = {
        { JAM_Q8_0, "Q8_0", jam_ref_quant_q8_0(Wf, m, k) },       { JAM_Q4_0, "Q4_0", jam_ref_make_q4_0(m, k, 1, s1, s2) },
        { JAM_Q5_0, "Q5_0", jam_ref_make_q5_0(m, k, 1, s1, s2) }, { JAM_MXFP4, "MXFP4", jam_ref_quant_mxfp4(Wf, m, k) },
        { JAM_NVFP4, "NVFP4", jam_ref_quant_nvfp4(Wf, m, k) },    { JAM_Q1_0, "Q1_0", jam_ref_quant_q1_0(Wf, m, k) },
        { JAM_Q4_K, "Q4_K", jam_ref_make_q4k(m, k, 1, s1, s2) },  { JAM_Q5_K, "Q5_K", jam_ref_make_q5k(m, k, 1, s1, s2) },
        { JAM_Q6_K, "Q6_K", jam_ref_make_q6k(m, k, 1, s1, s2) } };
    for (unsigned i = 0; i < sizeof F / sizeof *F; i++) {
        char lbl[128];
        g_nfan = 0;
        int st = jam_mm(c, F[i].w, F[i].dt, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k);
        const int units = (n + 3) / 4;   /* 4 columns per unit */
        snprintf(lbl, sizeof lbl, "%s at %d columns: the band (requant over %d column units, then a unit per worker)",
                 F[i].nm, n, units);
        OK(lbl, st == JAM_OK && g_nfan == 2 && g_fan[0] == units && g_fan[1] == threads);
        g_nfan = 0;
        st = jam_mm(c, F[i].w, F[i].dt, k, A, JAM_F32, k, C, JAM_F32, m, m, 4, k);
        snprintf(lbl, sizeof lbl, "%s at 4 columns: the row kernels (requant over n, then m in 4-row tiles)", F[i].nm);
        OK(lbl, st == JAM_OK && g_nfan == 2 && g_fan[0] == 4 && g_fan[1] == m / 4);
        free(F[i].w);
    }
    /* the packed layouts the 8x4 band reads take it, not the 4x4 group kernels (m / 4 units) */
    static const struct { int dt; const char* nm; uint8_t* (*make)(int, int, unsigned, float*, float*); } P[] = {
        { JAM_Q4_0, "Q4_0p", jam_ref_make_q4_0 }, { JAM_MXFP4, "MXFP4p", make_mxfp4 }, { JAM_Q4_K, "Q4_Kp", jam_ref_make_q4k },
        { JAM_Q5_K, "Q5_Kp", jam_ref_make_q5k }, { JAM_Q6_K, "Q6_Kp", jam_ref_make_q6k } };
    for (unsigned i = 0; i < sizeof P / sizeof *P; i++) {
        char lbl[128];
        uint8_t* w = P[i].make(m, k, 1, s1, s2);
        uint8_t* wp = malloc((size_t) (m / 4) * jam_ref_pack_group_bytes(P[i].dt, k));
        jam_ref_pack(P[i].dt, wp, w, m, k);
        g_nfan = 0;
        int st = jam_mm(c, wp, P[i].dt | JAM_PACKED, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k);
        snprintf(lbl, sizeof lbl, "%s at %d columns: the 8x4 band (requant over %d column units, then a unit per worker)",
                 P[i].nm, n, (n + 3) / 4);
        OK(lbl, st == JAM_OK && g_nfan == 2 && g_fan[0] == (n + 3) / 4 && g_fan[1] == threads);
        free(w); free(wp);
    }
    free(Wf); free(A); free(C); free(s1); free(s2);
    jam_context_free(c);
    #undef OK
}

/* The 8x4 band (jam_band8_neon.inc) converts through float bit patterns where the other kernels use SCVTF
 * and FCVTNS, so its bits are checked exactly, per format: m and n off the 8x4 tile, strided activations
 * and output, a zero block and a tie-heavy column; then every code at its extreme, the largest block dot
 * the bias trick must carry (Q8_0: 32 * 128 * 127). The packed formats against the same columns 4 at a
 * time, which run the 4x4 group kernels, and against their GGUF rows through the band. Q8_0's row kernels sum a block's 4 partial dots in float, so
 * its reference is the band's arithmetic in scalar C: per block, f = fma(dot, weight scale * column
 * scale, f) with the exact int dot of the requantized codes. */
static void band8_q8_0_model(const jam_ref_blk* w, const float* A, int lda, float* C, int ldc, int m, int n, int k) {
    for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) {
        float f = 0;
        for (int b = 0; b < k / 32; b++) {
            const float* a = A + (size_t) j * lda + b * 32;
            const jam_ref_blk* wb = &w[(size_t) i * (k / 32) + b];
            float amax = 0; for (int e = 0; e < 32; e++) if (fabsf(a[e]) > amax) amax = fabsf(a[e]);
            const float d = amax / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
            int dot = 0; for (int e = 0; e < 32; e++) dot += wb->qs[e] * (int) lrintf(a[e] * id);
            f = fmaf((float) dot, jam_ref_h2f(wb->d) * d, f);
        }
        C[(size_t) j * ldc + i] = f;
    }
}
static void suite_band8(void) {
    #define OK(label, cond) do { ++g_checks; if (!(cond)) { printf("  [FAIL] band8  %s\n", label); ++g_fail; } } while(0)
    enum { m = 44, n = 18, k = 512, lda = k + 7, ldc = m + 3, threads = 3 };
    jam_context_options cfg; memset(&cfg, 0, sizeof cfg);
    cfg.threads = threads; cfg.max_isa = JAM_ISA_DOTPROD;
    jam_context* c = jam_context_new(&cfg);
    if (!c || jam_context_isa(c) != JAM_ISA_DOTPROD) { if (c) jam_context_free(c); return; }   /* no dotprod here */
    float* Wf = malloc(4ul * m * k); float* s1 = malloc(4ul * m * k); float* s2 = malloc(4ul * m * k);
    float* A = malloc(4ul * n * lda); float* Cb = malloc(4ul * n * ldc); float* Cr = malloc(4ul * n * ldc);
    /* x: the packed code byte of the largest magnitude (0xFF = Q4_0's +7 twice, Q4_K's 15 twice), over the
     * `codes` bytes per block that lead each group; MXFP4's blocks are set before packing (0x77 = +-12 twice) */
    static const struct { int dt; const char* nm; uint8_t* (*make)(int, int, unsigned, float*, float*); int x, codes; } F[] = {
        { JAM_Q8_0, "Q8_0", NULL, 0, 0 }, { JAM_Q4_0, "Q4_0p", jam_ref_make_q4_0, 0xFF, 64 }, { JAM_Q4_K, "Q4_Kp", jam_ref_make_q4k, 0xFF, 64 },
        { JAM_Q5_K, "Q5_Kp", jam_ref_make_q5k, 31, 128 }, { JAM_Q6_K, "Q6_Kp", jam_ref_make_q6k, 0xE0, 128 },
        { JAM_MXFP4, "MXFP4p", make_mxfp4, 0, 0 } };
    for (unsigned i = 0; i < sizeof F / sizeof *F; i++)
        for (int extreme = 0; extreme < 2; extreme++) {
            jam_ref_fill(Wf, (size_t) m * k, 5); jam_ref_fill(A, (size_t) n * lda, 6);
            memset(A + 3 * lda + 64, 0, 32 * sizeof(float));                      /* a zero block: scale 0 */
            for (int e = 0; e < k; e++) A[5 * lda + e] = (float) (e % 9 - 4) * 0.5f;   /* ties at every half */
            if (extreme) for (size_t e = 0; e < (size_t) n * lda; e++) A[e] = -3.0f;   /* every code -127 */
            uint8_t* w; int wt = F[i].dt;
            if (F[i].dt == JAM_Q8_0) {
                w = (uint8_t*) jam_ref_quant_q8_0(Wf, m, k);
                if (extreme) for (size_t b = 0; b < (size_t) m * k / 32; b++) memset(((jam_ref_blk*) w)[b].qs, -128, 32);
            } else {
                uint8_t* q = F[i].make(m, k, 5, s1, s2);
                if (extreme && F[i].dt == JAM_MXFP4) for (size_t b = 0; b < (size_t) m * k / 32; b++) memset(((jam_ref_mxfp4_blk*) q)[b].qs, 0x77, 16);
                w = malloc((size_t) (m / 4) * jam_ref_pack_group_bytes(F[i].dt, k));
                jam_ref_pack(F[i].dt, w, q, m, k);
                if (!extreme) {   /* the GGUF rows and their packed layout: one band, the same bits */
                    char lbl[96];
                    snprintf(lbl, sizeof lbl, "%s: the band's bits from the GGUF rows are the packed layout's", F[i].nm);
                    int sg = jam_mm(c, q, F[i].dt, k, A, JAM_F32, lda, Cb, JAM_F32, ldc, m, n, k);
                    int sp = jam_mm(c, w, F[i].dt | JAM_PACKED, k, A, JAM_F32, lda, Cr, JAM_F32, ldc, m, n, k);
                    OK(lbl, sg == JAM_OK && sp == JAM_OK && !memcmp(Cb, Cr, 4ul * n * ldc));
                }
                if (extreme) for (int g = 0; g < m / 4; g++) memset(w + (size_t) g * jam_ref_pack_group_bytes(F[i].dt, k), F[i].x, (size_t) k / 32 * F[i].codes);
                free(q); wt |= JAM_PACKED;
            }
            const int ldw = k;
            memset(Cb, 0x5a, 4ul * n * ldc); memset(Cr, 0x5a, 4ul * n * ldc);
            int st = jam_mm(c, w, wt, ldw, A, JAM_F32, lda, Cb, JAM_F32, ldc, m, n, k);
            if (F[i].dt == JAM_Q8_0) band8_q8_0_model((const jam_ref_blk*) w, A, lda, Cr, ldc, m, n, k);
            else for (int j = 0; j < n && st == JAM_OK; j += 4)
                st = jam_mm(c, w, wt, ldw, A + (size_t) j * lda, JAM_F32, lda, Cr + (size_t) j * ldc, JAM_F32, ldc, m, n - j < 4 ? n - j : 4, k);
            char lbl[96];
            snprintf(lbl, sizeof lbl, "%s%s: the band's bits are its reference's", F[i].nm, extreme ? " at the code extremes" : "");
            OK(lbl, st == JAM_OK && !memcmp(Cb, Cr, 4ul * n * ldc));
            free(w);
        }
    free(Wf); free(s1); free(s2); free(A); free(Cb); free(Cr);
    jam_context_free(c);
    #undef OK
}
#else
static void suite_band_path(void) {}
static void suite_band8(void) {}
#endif

/* A result never depends on the thread count: 3 threads cut m = 40 into 14/13/13 rows, so a kernel
 * fanned per row would end slices mid-tile and take those rows through its tail path. Every level, at
 * 1 and 3 threads, must agree bit for bit for every type, at decode, small n and band widths. */
static jam_context* split_ctx(int32_t cap, int threads) {
    jam_context_options cfg; memset(&cfg, 0, sizeof cfg);
    cfg.max_isa = cap; cfg.threads = threads;
    jam_context* c = jam_context_new(&cfg);
    if (c && jam_context_isa(c) != cap) { jam_context_free(c); c = NULL; }   /* hw lacks it */
    return c;
}
static void suite_split(void) {
    #define OK(label, cond) do { ++g_checks; if (!(cond)) { printf("  [FAIL] split  %s\n", label); ++g_fail; } } while(0)
    enum { m = 40, k = 256, nmax = 16 };
    static const int N[] = { 1, 3, nmax };
    float* Wf = malloc(4ul * m * k); float* A = malloc(4ul * nmax * k);
    float* C1 = malloc(4ul * m * nmax); float* C3 = malloc(4ul * m * nmax);
    float* s1 = malloc(4ul * m * k); float* s2 = malloc(4ul * m * k);   /* the makers' dequant scratch */
    jam_ref_fill(Wf, (size_t) m * k, 3); jam_ref_fill(A, (size_t) nmax * k, 4);
    struct { int dt; const char* nm; void* w; } F[] = {
        { JAM_F32, "F32", Wf },                                   { JAM_Q8_0, "Q8_0", jam_ref_quant_q8_0(Wf, m, k) },
        { JAM_Q4_0, "Q4_0", jam_ref_make_q4_0(m, k, 1, s1, s2) }, { JAM_Q5_0, "Q5_0", jam_ref_make_q5_0(m, k, 1, s1, s2) },
        { JAM_MXFP4, "MXFP4", jam_ref_quant_mxfp4(Wf, m, k) },    { JAM_NVFP4, "NVFP4", jam_ref_quant_nvfp4(Wf, m, k) },
        { JAM_Q1_0, "Q1_0", jam_ref_quant_q1_0(Wf, m, k) },       { JAM_Q4_K, "Q4_K", jam_ref_make_q4k(m, k, 1, s1, s2) },
        { JAM_Q5_K, "Q5_K", jam_ref_make_q5k(m, k, 1, s1, s2) },  { JAM_Q6_K, "Q6_K", jam_ref_make_q6k(m, k, 1, s1, s2) } };
    for (unsigned L = 0; L < JAM_ISA_LEVELS_N; L++) {
        jam_context* c1 = split_ctx(jam_isa_levels[L], 1);
        jam_context* c3 = split_ctx(jam_isa_levels[L], 3);
        for (unsigned i = 0; c1 && c3 && i < sizeof F / sizeof *F; i++)
            for (unsigned j = 0; j < sizeof N / sizeof *N; j++) {
                char lbl[96];
                memset(C1, 0x7f, 4ul * m * nmax); memset(C3, 0xff, 4ul * m * nmax);
                int s1t = jam_mm(c1, F[i].w, F[i].dt, k, A, JAM_F32, k, C1, JAM_F32, m, m, N[j], k);
                int s3t = jam_mm(c3, F[i].w, F[i].dt, k, A, JAM_F32, k, C3, JAM_F32, m, m, N[j], k);
                snprintf(lbl, sizeof lbl, "%s %s n=%d: 1 and 3 threads agree bit for bit",
                         jam_isa_name(jam_isa_levels[L]), F[i].nm, N[j]);
                OK(lbl, s1t == JAM_OK && s3t == JAM_OK && !memcmp(C1, C3, 4ul * m * N[j]));
            }
        jam_context_free(c1); jam_context_free(c3);
    }
    for (unsigned i = 1; i < sizeof F / sizeof *F; i++) free(F[i].w);
    free(Wf); free(A); free(C1); free(C3); free(s1); free(s2);
    #undef OK
}

static void suite_api(void) {
    #define OK(label, cond) do { ++g_checks; if (!(cond)) { printf("  [FAIL] api  %s\n", label); ++g_fail; } } while(0)
    float W[256], A[256], C[64], Cd[64], Cg[64]; for (int i=0;i<256;i++){ W[i]=0.1f*i; A[i]=0.2f*i; }
    int m=4, n=2, k=64;
    int32_t code = 1;

    /* version: the text macro, which begins with the numbers and goes on only with a -rcN */
    char base[32]; size_t nb = (size_t) snprintf(base, sizeof base, "%d.%d.%d", JAM_VERSION_MAJOR, JAM_VERSION_MINOR, JAM_VERSION_PATCH);
    OK("version", !strcmp(jam_version(), JAM_VERSION) && !strncmp(JAM_VERSION, base, nb)
                  && (JAM_VERSION[nb] == '\0' || !strncmp(&JAM_VERSION[nb], "-rc", 3)));

    /* jam_isa_name: known levels, "" for an unknown one */
    OK("isa_name generic", !strcmp(jam_isa_name(JAM_ISA_GENERIC), "generic"));
    OK("isa_name avx2",    !strcmp(jam_isa_name(JAM_ISA_AVX2), "avx2"));
    OK("isa_name unknown", !strcmp(jam_isa_name(9999), ""));

    /* contexts: NULL options = defaults; an explicit cap; zeroed options = defaults; free(NULL) safe */
    jam_context* d = jam_context_new(NULL);
    OK("new(NULL) non-null",   d != NULL);
    OK("new(NULL) best ISA",   jam_context_isa(d) >= JAM_ISA_GENERIC);
    OK("success clears the error", !strcmp(jam_last_error(&code), "") && code == JAM_OK);
    jam_context_options cfg; memset(&cfg,0,sizeof cfg); cfg.max_isa = JAM_ISA_GENERIC;
    jam_context* g = jam_context_new(&cfg);
    OK("new explicit non-null", g != NULL);
    OK("max_isa caps active",   jam_context_isa(g) == JAM_ISA_GENERIC);
    jam_context_free(NULL);   /* must not crash */
    OK("free(NULL) survived", 1);

    /* refused options: NULL and the reason, never a context that ignores what was asked */
    memset(&cfg,0,sizeof cfg); cfg.max_isa = FOREIGN_ISA;
    OK("foreign cap refused",   jam_context_new(&cfg) == NULL);
    OK("foreign cap reason",    *jam_last_error(&code) && code == JAM_EINVAL);
    memset(&cfg,0,sizeof cfg); cfg.max_isa = 9999;
    OK("unknown cap refused",   jam_context_new(&cfg) == NULL);
    memset(&cfg,0,sizeof cfg); cfg.threads = JAM_MAX_THREADS + 1;
    OK("threads above limit refused", jam_context_new(&cfg) == NULL);
    memset(&cfg,0,sizeof cfg); cfg.threads = -1;
    OK("negative threads refused", jam_context_new(&cfg) == NULL);

    /* NULL never means a default context */
    OK("mm(NULL) EINVAL",        jam_mm(NULL, W, JAM_F32, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k) == JAM_EINVAL);
    OK("context_isa(NULL) < 0",  jam_context_isa(NULL) == JAM_EINVAL);
    OK("pack_size(NULL) < 0",    jam_pack_size(NULL, JAM_Q4_0, 8, 64) == JAM_EINVAL);
    OK("share(NULL) EINVAL",     jam_share(NULL, W, sizeof W, 0) == JAM_EINVAL);
    OK("share past the end EINVAL", jam_share(d, (const void*) (UINTPTR_MAX - 15), 32, 0) == JAM_EINVAL);
    OK("share past the end reason", strstr(jam_last_error(&code), "end of the address space") && code == JAM_EINVAL);
    jam_unshare(NULL, W);        /* nothing to end, but a bad handle shows in the last error */
    OK("unshare(NULL) reason",   strstr(jam_last_error(&code), "NULL") && code == JAM_EINVAL);
    jam_unshare(d, W);           /* no share starts at W: a success */
    OK("unshare of nothing ok",  !strcmp(jam_last_error(&code), "") && code == JAM_OK);

    /* explicit contexts agree */
    OK("explicit-d mm ok",    jam_mm(d, W, JAM_F32, k, A, JAM_F32, k, Cd, JAM_F32, m, m, n, k) == JAM_OK);
    OK("explicit-g mm ok",    jam_mm(g, W, JAM_F32, k, A, JAM_F32, k, Cg, JAM_F32, m, m, n, k) == JAM_OK);
    int agree=1; for (int i=0;i<m*n;i++) {   /* g is the scalar floor -> ULP slack */
        double tol = 1e-2 + 1e-4*fabs((double)Cd[i]);
        if (fabs((double)(Cd[i]-Cg[i])) > tol) agree=0;
    }
    OK("contexts agree", agree);

    /* EUNSUPPORTED: a valid request no kernel serves (callers fall back on it) */
    OK("unknown wt",  jam_mm(d, W, 10, k,  A, JAM_F32, k,  C, JAM_F32, m, m, n, k)  == JAM_EUNSUPPORTED);
    OK("unknown wt reason", *jam_last_error(&code) && code == JAM_EUNSUPPORTED);
    OK("at != F32",   jam_mm(d, W, JAM_F32,  k,  A, JAM_F16, k,  C, JAM_F32, m, m, n, k)  == JAM_EUNSUPPORTED);
    OK("ct != F32",   jam_mm(d, W, JAM_F32,  k,  A, JAM_F32, k,  C, JAM_F16, m, m, n, k)  == JAM_EUNSUPPORTED);
    /* EINVAL: a shape the type cannot have (a caller's bug, never a fallback) */
    OK("Q8_0 k%32!=0",  jam_mm(d, W, JAM_Q8_0, 48, A, JAM_F32, 48, C, JAM_F32, m, m, n, 48) == JAM_EINVAL);
    OK("Q4_K ldw%256!=0", jam_mm(d, W, JAM_Q4_K, 300, A, JAM_F32, 256, C, JAM_F32, m, m, 1, 256) == JAM_EINVAL);
    OK("shape reason",  *jam_last_error(&code) && code == JAM_EINVAL);
    /* wt is a type and flags: a bit that is neither is the caller's bug */
    OK("wt unknown flag", jam_mm(d, W, JAM_F32 | 0x200, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k) == JAM_EINVAL);
    OK("wt negative",     jam_mm(d, W, -1, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k) == JAM_EINVAL);
    /* each failure says its own reason, never the previous call's */
    OK("unsupported result", jam_mm(d, W, JAM_F32, k, A, JAM_F32, k, C, JAM_F16, m, m, n, k) == JAM_EUNSUPPORTED);
    OK("packed after it",    jam_mm(d, W, JAM_Q6_K|JAM_PACKED, 256, A, JAM_F16, 256, C, JAM_F32, 4, 4, 1, 256)
                             == JAM_EUNSUPPORTED);
    OK("packed reason", strstr(jam_last_error(&code), "q6_k packed") && code == JAM_EUNSUPPORTED);
    OK("success after failure clears", jam_mm(d, W, JAM_F32, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k) == JAM_OK
                                       && !strcmp(jam_last_error(&code), "") && code == JAM_OK);

    /* packed weights: EUNSUPPORTED where the layout is unreadable here, EINVAL outside its contract.
     * All return before W is dereferenced, so the dummy buffer is safe. */
    OK("packed on generic ctx", jam_mm(g, W, JAM_Q6_K|JAM_PACKED, 256, A, JAM_F32, 256, C, JAM_F32, 4, 4, 1, 256) == JAM_EUNSUPPORTED);
    OK("packed unknown base",   jam_mm(d, W, JAM_Q8_0|JAM_PACKED, 256, A, JAM_F32, 256, C, JAM_F32, 4, 4, 1, 256) == JAM_EUNSUPPORTED);
    OK("packed at != F32",      jam_mm(d, W, JAM_Q6_K|JAM_PACKED, 256, A, JAM_F16, 256, C, JAM_F32, 4, 4, 1, 256) == JAM_EUNSUPPORTED);
    OK("packed m % 4 != 0",     jam_mm(d, W, JAM_Q6_K|JAM_PACKED, 256, A, JAM_F32, 256, C, JAM_F32, 6, 6, 1, 256) == JAM_EINVAL);
    OK("packed ldw != k",       jam_mm(d, W, JAM_Q6_K|JAM_PACKED, 512, A, JAM_F32, 256, C, JAM_F32, 4, 4, 1, 256) == JAM_EINVAL);

    /* concurrency: a re-entrant jam_mm on a context already in flight must get JAM_EBUSY (serial stream).
     * Cap below METAL: the re-entry happens inside the host executor, and on Apple Silicon an AUTO ctx
     * would send this F32 matmul to the GPU and never fan out. */
    memset(&cfg,0,sizeof cfg); cfg.parallel = reentry_pfor; cfg.max_isa = JAM_ISA_GENERIC;
    jam_context* r = jam_context_new(&cfg);
    OK("host-pool ctx non-null", r != NULL);
    g_reentry_ctx = r; g_reentry_status = 99;
    int outer = jam_mm(r, W, JAM_F32, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k);
    OK("outer mm ok",        outer == JAM_OK);
    OK("re-entrant -> EBUSY", g_reentry_status == JAM_EBUSY);

    /* the slot guard: a host slice whose slot is at or above threads has no per-slot scratch, so the
     * call is refused with EINVAL instead of indexing past the repack table. */
    memset(&cfg,0,sizeof cfg); cfg.parallel = badtid_pfor; cfg.threads = 2; cfg.max_isa = JAM_ISA_GENERIC;
    jam_context* bt = jam_context_new(&cfg);
    OK("bad-slot ctx non-null", bt != NULL);
    OK("slot >= threads -> EINVAL", jam_mm(bt, W, JAM_F32, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k) == JAM_EINVAL);
    jam_context_free(bt);
    OK("free clears the error", !strcmp(jam_last_error(&code), "") && code == JAM_OK);

    jam_context_free(d); jam_context_free(g); jam_context_free(r);
    #undef OK
}

#ifndef _WIN32
#include <sys/wait.h>
#include <unistd.h>
/* After fork, a context made in the parent refuses jam_mm and jam_share in the child (its pool's
 * threads and its device stayed behind) and freeing it there returns; a new context in the child works, on the CPU even where the parent's
 * ran on the GPU. */
static void suite_fork(void) {
    jam_context* c = jam_context_new(NULL);
    float W[64], A[64], C[4]; jam_ref_fill(W, 64, 1); jam_ref_fill(A, 64, 2);
    jam_mm(c, W, JAM_F32, 32, A, JAM_F32, 32, C, JAM_F32, 2, 2, 2, 32);   /* the pool is running */
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        int32_t st = jam_mm(c, W, JAM_F32, 32, A, JAM_F32, 32, C, JAM_F32, 2, 2, 2, 32);
        int32_t shared = jam_share(c, W, sizeof W, 0);   /* a GPU context would reach the device */
        jam_unshare(c, W);
        jam_context_free(c);
        jam_context* fresh = jam_context_new(NULL);
        int32_t ok = jam_mm(fresh, W, JAM_F32, 32, A, JAM_F32, 32, C, JAM_F32, 2, 2, 2, 32);
        _exit(st == JAM_ERROR && shared == JAM_ERROR && ok == JAM_OK && jam_context_isa(fresh) != JAM_ISA_METAL
              ? 0 : 1);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    ++g_checks;
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) { printf("  [FAIL] fork: child status %d\n", status); ++g_fail; }
    jam_context_free(c);
}
#endif

/* jam_share: a hint, so every result must be bit-identical with and without it - weight shared
 * immutable, activation and result shared mutable (later calls see rewritten bytes), operands at
 * an offset inside a share, operands straddling one (per-call path). Overlap rules on a scratch
 * buffer; a CPU-only context declines everything with EUNSUPPORTED. */
static void suite_share(void) {
    #define OK(label, cond) do { ++g_checks; if (!(cond)) { printf("  [FAIL] share %-12s %s\n", CTX[c].lbl, label); ++g_fail; } } while(0)
    const int m=64, n=32, k=256; int be, bb;
    void* W = build_weight(JAM_Q8_0, m, k, &be, &bb);
    const size_t wbytes = (size_t)m*(k/be)*bb, abytes = 4llu*n*k, cbytes = 4llu*n*m;
    float* A = malloc(abytes); float* C = malloc(cbytes); float* R = malloc(cbytes);
    char* buf = malloc(1 << 16);
    for (int c = 0; c < NCTX; c++) {
        jam_context* x = CTX[c].c;
        const int dev = jam_context_isa(x) == JAM_ISA_METAL;
        const int32_t took = dev ? JAM_OK : JAM_EUNSUPPORTED;
        jam_ref_fill(A, (size_t)n*k, 11);
        OK("plain mm", jam_mm(x, W, JAM_Q8_0, k, A, JAM_F32, k, R, JAM_F32, m, m, n, k) == JAM_OK);
        OK("share W immutable", jam_share(x, W, wbytes, JAM_SHARE_IMMUTABLE) == took);
        OK("share A",       jam_share(x, A, abytes, 0) == took);
        OK("share C",       jam_share(x, C, cbytes, 0) == took);
        OK("shared mm", jam_mm(x, W, JAM_Q8_0, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k) == JAM_OK);
        OK("shared == plain", !memcmp(C, R, cbytes));
        jam_ref_fill(A, (size_t)n*k, 12);   /* mutable share: the next call must see the new bytes */
        OK("rewritten mm", jam_mm(x, W, JAM_Q8_0, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k) == JAM_OK);
        jam_unshare(x, A);
        OK("unshared mm", jam_mm(x, W, JAM_Q8_0, k, A, JAM_F32, k, R, JAM_F32, m, m, n, k) == JAM_OK);
        OK("sees rewrite", !memcmp(C, R, cbytes));
        /* rows 8..23 of A against rows 8..23 of C: operands at an offset inside a share */
        OK("share A again", jam_share(x, A, abytes, 0) == took);
        OK("inner mm", jam_mm(x, W, JAM_Q8_0, k, A + 8*k, JAM_F32, k, C + 8*m, JAM_F32, m, m, 16, k) == JAM_OK);
        OK("inner == plain", !memcmp(C + 8*m, R + 8*m, 4llu*16*m));
        /* A shared only up to its middle: the full operand straddles the share's end */
        jam_unshare(x, A);
        OK("share A half", jam_share(x, A, abytes/2, 0) == took);
        OK("straddle mm", jam_mm(x, W, JAM_Q8_0, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k) == JAM_OK);
        OK("straddle == plain", !memcmp(C, R, cbytes));
        jam_unshare(x, A); jam_unshare(x, W); jam_unshare(x, C);
        jam_unshare(x, A);   /* not shared any more: a no-op */
        /* overlap rules are exact bytes, not pages */
        const int32_t bad = dev ? JAM_EINVAL : JAM_EUNSUPPORTED;
        OK("share [4096,12288)", jam_share(x, buf + 4096, 8192, 0) == took);
        OK("nested refused",     jam_share(x, buf + 5000, 100, 0) == bad);
        OK("straddle refused",   jam_share(x, buf + 8000, 8192, 0) == bad);
        OK("adjacent accepted",  jam_share(x, buf + 12288, 4096, 0) == took);
        OK("same page accepted", jam_share(x, buf + 100, 200, JAM_SHARE_IMMUTABLE) == took);
        jam_unshare(x, buf + 4096);
        OK("nested after unshare", jam_share(x, buf + 5000, 100, 0) == took);
        jam_unshare(x, buf + 5000); jam_unshare(x, buf + 12288); jam_unshare(x, buf + 100);
        OK("null refused",  jam_share(x, NULL, 16, 0) == JAM_EINVAL);
        OK("empty refused", jam_share(x, buf, 0, 0) == JAM_EINVAL);
        OK("negative refused", jam_share(x, buf, -1, 0) == JAM_EINVAL);
        OK("reserved flag refused", jam_share(x, buf, 16, 0x2u) == JAM_EINVAL);
        OK("all flags refused",     jam_share(x, buf, 16, ~0u) == JAM_EINVAL);
    }
    /* a context destroyed with shares still live releases them */
    for (int c = 0; c < NCTX; c++) {
        if (jam_context_isa(CTX[c].c) != JAM_ISA_METAL) continue;
        jam_context_options cfg; memset(&cfg, 0, sizeof cfg); cfg.max_isa = JAM_ISA_METAL;
        jam_context* t = jam_context_new(&cfg);
        OK("destroy-with-shares ctx", t && jam_share(t, buf, 1 << 16, 0) == JAM_OK);
        jam_context_free(t);
        break;
    }
    free(W); free(A); free(C); free(R); free(buf);
    #undef OK
}

/* The pack policy oracle: jam_pack_size is the contract the Java packer plans slab offsets with,
 * trusting it blindly - its shape/dtype gates must hold on EVERY ISA (0, never garbage), a
 * non-advertising (generic-capped) ctx must never offer, and when it does offer the size must be
 * exactly (m/4) * the spec group size (jam_ref_pack_group_bytes = the layout's executable spec).
 * jam_pack_abi pins the layout revision the references encode. Zero coverage before: the numeric
 * suites only USE jam_pack_size as a skip predicate, so a gating typo could offer a corrupt size
 * without any test noticing. */
static void suite_pack_api(void) {
    #define OK(label, cond) do { ++g_checks; if (!(cond)) { printf("  [FAIL] pack_api  %s\n", label); ++g_fail; } } while(0)
    OK("pack_abi == JAM_PACK_ABI", jam_pack_abi() == JAM_PACK_ABI);
    jam_context_options cfg; memset(&cfg,0,sizeof cfg); cfg.max_isa = JAM_ISA_GENERIC;
    jam_context* g = jam_context_new(&cfg);
    jam_context* d = jam_context_new(NULL);
    static const int32_t PD[] = { JAM_Q4_0, JAM_MXFP4, JAM_Q4_K, JAM_Q5_K, JAM_Q6_K };
    for (unsigned i = 0; i < sizeof PD / sizeof *PD; i++) {
        int32_t dt = PD[i];
        int k = dt == JAM_Q4_0 || dt == JAM_MXFP4 ? 64 : 512;
        OK("m%4 != 0 -> 0",     jam_pack_size(d, dt, 6, k) == 0);
        OK("m <= 0 -> 0",       jam_pack_size(d, dt, 0, k) == 0);
        OK("k%block != 0 -> 0", jam_pack_size(d, dt, 8, dt == JAM_Q4_0 || dt == JAM_MXFP4 ? 48 : 128) == 0);
        OK("generic never offers", jam_pack_size(g, dt, 8, k) == 0);
        int64_t sz = jam_pack_size(d, dt, 8, k);   /* 0 on ISAs without the packed kernels */
        OK("offer == m/4 * spec GB", sz == 0 || sz == (int64_t)(2 * jam_ref_pack_group_bytes(dt, k)));
    }
    OK("unpackable dtype -> 0", jam_pack_size(d, JAM_Q8_0, 8, 512) == 0);
    OK("dense dtype -> 0",      jam_pack_size(d, JAM_F32, 8, 512) == 0);
    jam_context_free(g); jam_context_free(d);
    #undef OK
}

/* API contract: invalid inputs must be rejected with JAM_EINVAL - not silently mis-computed or crashed.
 * The validation in jam_mm (null ptrs, non-positive dims, ldw/lda<k, ldr<m) is exactly the kind of guard
 * that rots silently; the checks fire before any dispatch. */
static void suite_contract(void) {
    jam_context* x = jam_context_new(NULL);
    int m=2, n=2, k=32;                          /* k%32==0 so a valid call actually runs */
    float W[64], A[64], C[8];
    jam_ref_fill(W,(size_t)m*k,1); jam_ref_fill(A,(size_t)n*k,2);
    #define WANT(label, call, exp) do { ++g_checks; int st_=(call); \
        if (st_!=(exp)) { printf("  [FAIL] contract %-22s got=%d want=%d\n", label, st_, exp); ++g_fail; } } while(0)
    WANT("valid baseline",  jam_mm(x, W, JAM_F32, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k), JAM_OK);
    WANT("null weight",     jam_mm(x, NULL, JAM_F32, k, A, JAM_F32, k, C, JAM_F32, m, m, n, k), JAM_EINVAL);
    WANT("null activation", jam_mm(x, W, JAM_F32, k, NULL, JAM_F32, k, C, JAM_F32, m, m, n, k), JAM_EINVAL);
    WANT("null output",     jam_mm(x, W, JAM_F32, k, A, JAM_F32, k, NULL, JAM_F32, m, m, n, k), JAM_EINVAL);
    WANT("k<=0",            jam_mm(x, W, JAM_F32, k, A, JAM_F32, k, C, JAM_F32, m, m, n, 0), JAM_EINVAL);
    WANT("m<=0",            jam_mm(x, W, JAM_F32, k, A, JAM_F32, k, C, JAM_F32, m, 0, n, k), JAM_EINVAL);
    WANT("n<=0",            jam_mm(x, W, JAM_F32, k, A, JAM_F32, k, C, JAM_F32, m, m, 0, k), JAM_EINVAL);
    WANT("ldw<k",           jam_mm(x, W, JAM_F32, k-1, A, JAM_F32, k, C, JAM_F32, m, m, n, k), JAM_EINVAL);
    WANT("lda<k",           jam_mm(x, W, JAM_F32, k, A, JAM_F32, k-1, C, JAM_F32, m, m, n, k), JAM_EINVAL);
    WANT("ldr<m",           jam_mm(x, W, JAM_F32, k, A, JAM_F32, k, C, JAM_F32, m-1, m, n, k), JAM_EINVAL);
    #undef WANT
    jam_context_free(x);
}

/* Leak gate: create -> USE (so every lazy per-context buffer allocates: pool, requant scratch, K-quant
 * band scratch + per-worker repack) -> destroy, in a loop. Under LeakSanitizer (the ASan
 * build) any byte destroy forgets becomes unreachable at exit and is reported, amplified 128x by the loop.
 * In the normal build we ALSO gate on mallinfo2: heap-in-use must return to its pre-loop value (a per-cycle
 * leak grows it linearly). Two ISA caps per cycle so both the avx512 band scratch and the avx2 paths run. */
static size_t heap_inuse(void) {
#if defined(__GLIBC__)
#  if __GLIBC_PREREQ(2, 33)            /* nested: the macro only exists under glibc (not on macOS/MinGW) */
    struct mallinfo2 mi = mallinfo2();
    return mi.uordblks;
#  else
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wdeprecated-declarations"   /* the only probe before mallinfo2 */
    struct mallinfo mi = mallinfo();   /* pre-2.33 (the glibc 2.28 release target): int fields, enough for a delta */
#    pragma GCC diagnostic pop
    return (size_t)(unsigned)mi.uordblks;
#  endif
#else
    return 0;
#endif
}
static void suite_leak(void) {
    int m=64, n=8, k=256, be, bb;
    void* w8  = build_weight(JAM_Q8_0, m, k, &be, &bb);
    void* w4k = build_weight(JAM_Q4_K, m, k, &be, &bb);
    void* w6k = build_weight(JAM_Q6_K, m, k, &be, &bb);   /* per-16 asum path */
    float* B = malloc(4llu*(size_t)n*k); jam_ref_fill(B,(size_t)n*k,5);
    float* C = malloc(4llu*(size_t)m*n);
    #define USE(ctx) do { \
        jam_mm((ctx), w8,  JAM_Q8_0, k, B, JAM_F32, k, C, JAM_F32, m, m, n, k); \
        jam_mm((ctx), w4k, JAM_Q4_K, k, B, JAM_F32, k, C, JAM_F32, m, m, n, k); \
        jam_mm((ctx), w6k, JAM_Q6_K, k, B, JAM_F32, k, C, JAM_F32, m, m, n, k); \
    } while (0)
    jam_context_options av2; memset(&av2,0,sizeof av2);   /* a second, lower cap of this architecture */
#if defined(__x86_64__) || defined(_M_X64)
    av2.max_isa = JAM_ISA_AVX2;
#else
    av2.max_isa = JAM_ISA_NEON;
#endif
    for (int warm=0; warm<2; warm++) {   /* settle one-time allocations before measuring */
        jam_context* c=jam_context_new(NULL); USE(c); jam_context_free(c);
        jam_context* a=jam_context_new(&av2); USE(a); jam_context_free(a);
    }
    size_t before = heap_inuse();
    for (int it=0; it<64; it++) {
        jam_context* c=jam_context_new(NULL);  USE(c); jam_context_free(c);   /* avx512: band scratch + kq_repack */
        jam_context* a=jam_context_new(&av2);  USE(a); jam_context_free(a);   /* avx2: int8 kernels + qscratch    */
    }
    long growth = (long)heap_inuse() - (long)before;
    #undef USE
    free(w8); free(w4k); free(w6k); free(B); free(C);
#if !defined(__SANITIZE_ADDRESS__)   /* under ASan, LeakSanitizer is authoritative; mallinfo2 reflects its allocator */
    ++g_checks;
    if (growth > 256*1024) { printf("  [FAIL] leak: heap +%ld B over 128 create/use/destroy cycles\n", growth); ++g_fail; }
    else printf("  leak: heap stable over 128 create/use/destroy cycles (Δ=%+ld B)\n", growth);
#else
    (void) growth; printf("  leak: 128 create/use/destroy cycles done (LeakSanitizer checks at exit)\n");
#endif
}

int main(void) {
    /* one context per ISA level (capped), at 1 and 3 threads - covers every kernel the CPU supports. */
    for (unsigned L=0; L<JAM_ISA_LEVELS_N; ++L) { add_ctx(jam_isa_levels[L],1); add_ctx(jam_isa_levels[L],3); }
    /* and the all-defaults context (NULL options: the best level, every online CPU), the one a C caller
     * gets without choosing */
    CTX[NCTX].c = jam_context_new(NULL); snprintf(CTX[NCTX].lbl, sizeof CTX[NCTX].lbl, "default"); ++NCTX;

    printf("jam comprehensive correctness - %d kernel contexts:\n   ", NCTX);
    for (int c=0;c<NCTX;c++) printf("%s%s", CTX[c].lbl, c==NCTX-1?"\n":" · ");

    int F[][3] = {{1,1,1},{2,3,4},{7,5,3},{8,8,8},{13,9,17},{64,64,64},{100,99,97},{128,256,64},{257,128,33},{512,512,512},{9,2,56},{9,6,56}};
    int Q[][3] = {{1,1,32},{4,4,64},{7,5,32},{5,7,96},{13,9,160},{64,64,256},{100,99,128},{257,33,96},{129,127,512},{512,512,512},
                  {16,7,64},{20,1,96},{20,3,96},{104,7,256},{40,5,128},{104,7,1024},{104,7,512},{50,6,1024},{12,2,64},{12,6,64}};
                  /* multi-group (m>8) at n<8: small-n int8, plus n==1 packed MXFP4 decode. Every suite has n = 2
                   * and 6: a kernel tiling 4 columns has a 2-column tail of its own, which no other n reaches. */
    for (unsigned s=0;s<sizeof F/sizeof*F;++s) suite_f32(F[s][0],F[s][1],F[s][2]);
    for (unsigned s=0;s<sizeof Q/sizeof*Q;++s) suite_q8(Q[s][0],Q[s][1],Q[s][2]);
    for (unsigned s=0;s<sizeof Q/sizeof*Q;++s) suite_mxfp4(Q[s][0],Q[s][1],Q[s][2]);   /* same shapes */
    int NV[][3] = {{1,1,64},{4,4,128},{7,5,64},{5,7,192},{13,9,256},{64,64,256},{100,99,128},{257,33,64},{129,127,512},{512,512,512},{12,2,64},{12,6,64}};
    for (unsigned s=0;s<sizeof NV/sizeof*NV;++s) suite_nvfp4(NV[s][0],NV[s][1],NV[s][2]);   /* NVFP4 GGUF (k%64) */
    int Q1[][3] = {{1,1,128},{4,4,128},{7,5,128},{5,7,384},{13,9,256},{64,64,256},{100,99,128},{257,33,128},{129,127,512},{512,512,512},
                   {7,16,5120},{16,512,5120},{33,64,5120},{49,512,128},{2,9,384},{31,8,1280},{104,7,512},{12,2,128},{12,6,128}};
                   /* band shapes: k=5120 (Bonsai), n=16/64/512, m tails 1..15 (scalar-tail + partial bands) */
    for (unsigned s=0;s<sizeof Q1/sizeof*Q1;++s) suite_q1_0(Q1[s][0],Q1[s][1],Q1[s][2]);   /* Q1_0 GGML (k%128) */
    int Q2[][3] = {{1,1,64},{4,4,128},{7,5,64},{5,7,192},{13,9,256},{64,64,256},{100,99,128},{257,33,64},{129,127,512},
                   {512,512,512},{7,16,2560},{16,512,2560},{33,64,9216},{49,512,64},{31,8,1280},{104,7,512},
                   {101,1,2560},{257,1,9216},{12,2,128},{12,6,128}};
                   /* band shapes: k=2560/9216 (Bonsai 2 4B), n=16/64/512, m tails, a ragged last 256-stretch;
                    * n=1 at the same widths for the decode GEMVs */
    for (unsigned s=0;s<sizeof Q2/sizeof*Q2;++s) {
        suite_lowbit(JAM_Q2_0, "Q2_0", Q2[s][0],Q2[s][1],Q2[s][2]);                    /* k%64 */
        if (Q2[s][2] % 128) continue;                                                  /* k%128 */
        suite_lowbit(JAM_PQ2_0,  "PQ2_0",  Q2[s][0],Q2[s][1],Q2[s][2]);
        suite_lowbit(JAM_PTQ1_0, "PTQ1_0", Q2[s][0],Q2[s][1],Q2[s][2]);
    }
    int KQ[][3] = {{16,8,256},{32,16,512},{64,33,256},{17,5,256},{128,64,768},{257,40,256},
                   {64,1,512},{4,1,256},{36,5,256},{36,16,256},{20,2,256},{20,6,256}};
                   /* k%256, n</>=8, m tail, n==1 (packed decode gemvs). The 17/257-row shapes
                    * skip the packed arm (m%4), so {4,1}/{36,*} are what reach the packed edges:
                    * single-group gemv, small-n packed prefill (n-tail as the ONLY columns), and
                    * m%4==0 but MMA-tile-unaligned (the metal edge loaders). */
    for (unsigned s=0;s<sizeof KQ/sizeof*KQ;++s) suite_kquant(jam_ref_make_q4k, JAM_Q4_K, "Q4_K", KQ[s][0],KQ[s][1],KQ[s][2]);
    for (unsigned s=0;s<sizeof KQ/sizeof*KQ;++s) suite_kquant(jam_ref_make_q6k, JAM_Q6_K, "Q6_K", KQ[s][0],KQ[s][1],KQ[s][2]);
    for (unsigned s=0;s<sizeof KQ/sizeof*KQ;++s) suite_kquant(jam_ref_make_q5k, JAM_Q5_K, "Q5_K", KQ[s][0],KQ[s][1],KQ[s][2]);
    int Q40[][3] = {{16,8,32},{32,16,64},{64,33,256},{17,5,128},{128,64,512},{257,40,32},
                    {64,1,512},{4,1,64},{36,5,128},{36,16,64},{20,2,64},{20,6,64}};
                    /* Q4_0: k%32. n==1 makes the packed Q4_0 decode gemv a unit-tested kernel
                     * (it was e2e-only); {4,1}/{36,*} mirror the KQ packed edge shapes. */
    for (unsigned s=0;s<sizeof Q40/sizeof*Q40;++s) suite_kquant(jam_ref_make_q4_0, JAM_Q4_0, "Q4_0", Q40[s][0],Q40[s][1],Q40[s][2]);
    for (unsigned s=0;s<sizeof Q40/sizeof*Q40;++s) suite_kquant(jam_ref_make_q5_0, JAM_Q5_0, "Q5_0", Q40[s][0],Q40[s][1],Q40[s][2]);
    int DN[][3] = {{16,8,64},{32,16,128},{64,33,256},{17,5,48},{128,64,512},{40,7,80},{16,8,40},{33,9,24},{12,2,48},{12,6,40},
                   {13,7,96},{13,2,64},{13,1,96},{19,21,64},{16,9,39}};
    /* k%16==0 (fast) + %16!=0 (floor); n < 8 with k%32==0 is the direct vdpbf16ps tile, and 19x21 the packed
     * panel's single-row tail past its 16th column; the odd k must stay off that panel, which reads pairs */
    for (unsigned s=0;s<sizeof DN/sizeof*DN;++s) suite_dense(JAM_F16,  "F16",  DN[s][0],DN[s][1],DN[s][2]);
    for (unsigned s=0;s<sizeof DN/sizeof*DN;++s) suite_dense(JAM_BF16, "BF16", DN[s][0],DN[s][1],DN[s][2]);

    /* Layout contract (strided ldw>k · padded ldc>m · re-run) for every dtype, with a partial m=37 (last
     * 8-feature group nf<8, last band partial) at n=16 (prefill: int8 kernels + avx512 VNNI band) and
     * n=1 (the float floor on the generic context). This is the coverage whose absence let the drift in. */
    for (int ni=0; ni<2; ni++) { int nn = ni ? 1 : 16;
        suite_layout(JAM_Q8_0,  "Q8_0",  37, nn, 64);
        suite_layout(JAM_Q4_0,  "Q4_0",  37, nn, 64);
        suite_layout(JAM_Q5_0,  "Q5_0",  37, nn, 64);
        suite_layout(JAM_MXFP4, "MXFP4", 37, nn, 64);
        suite_layout(JAM_NVFP4, "NVFP4", 37, nn, 128);
        suite_layout(JAM_Q1_0,  "Q1_0",  37, nn, 128);
        suite_layout(JAM_Q2_0,  "Q2_0",  37, nn, 128);
        suite_layout(JAM_PQ2_0, "PQ2_0", 37, nn, 256);
        suite_layout(JAM_PTQ1_0,"PTQ1_0",37, nn, 256);
        suite_layout(JAM_Q4_K,  "Q4_K",  37, nn, 256);
        suite_layout(JAM_Q5_K,  "Q5_K",  37, nn, 256);
        suite_layout(JAM_Q6_K,  "Q6_K",  37, nn, 256);
        suite_layout(JAM_F16,   "F16",   37, nn, 80);
        suite_layout(JAM_BF16,  "BF16",  37, nn, 80);
        suite_layout(JAM_F32,   "F32",   37, nn, 80);
    }

    /* Packed layout contract: ldw is fixed by the layout, but ldc>m and re-run determinism must
     * hold for the packed group kernels too (m=36: whole groups, metal MMA M-edge; n=16 prefill
     * incl. the metal route, n=1 the packed gemvs). */
    for (int ni=0; ni<2; ni++) { int nn = ni ? 1 : 16;
        suite_layout_packed(JAM_Q4_0, "Q4_0p", 36, nn, 64);
        suite_layout_packed(JAM_MXFP4, "MXFP4p", 36, nn, 64);
        suite_layout_packed(JAM_Q4_K, "Q4_Kp", 36, nn, 256);
        suite_layout_packed(JAM_Q5_K, "Q5_Kp", 36, nn, 256);
        suite_layout_packed(JAM_Q6_K, "Q6_Kp", 36, nn, 256);
    }

    /* extreme/saturation: drive the Q8_0 int8 dot to its ±127 accumulator edges + the requant clamp,
     * then -128 weights (mode 2), partial m, prefill (band/int8) + gemv (floor/dot). */
    for (int mode=0; mode<3; mode++) {
        suite_extreme(37, 16, 256, mode);   /* prefill: maddubs/vpdpbusd 8-wide + the avx512 band */
        suite_extreme(33,  1, 512, mode);   /* gemv: the dot kernels + the generic floor */
        suite_extreme(64,  4, 128, mode);
    }
    /* adversarial activations: degenerate scales (zero / all-equal / tiny) + rounding ties, every
     * dtype. Packable dtypes run at m=36 (m%4==0 engages the packed twin inside); the extra n==1
     * rows drive the zero-activation column through the packed GEMV divide guard. */
    suite_adversarial(JAM_Q8_0,"Q8_0",37,8,64);  suite_adversarial(JAM_Q4_0,"Q4_0",36,8,64);
    suite_adversarial(JAM_Q5_0,"Q5_0",37,8,64);  suite_adversarial(JAM_Q5_0,"Q5_0",37,1,64);
    suite_adversarial(JAM_MXFP4,"MXFP4",36,8,64); suite_adversarial(JAM_NVFP4,"NVFP4",37,8,128);
    suite_adversarial(JAM_Q4_K,"Q4_K",36,8,256);  suite_adversarial(JAM_Q5_K,"Q5_K",36,8,256);
    suite_adversarial(JAM_Q6_K,"Q6_K",36,8,256);  suite_adversarial(JAM_F16,"F16",37,8,80);
    suite_adversarial(JAM_BF16,"BF16",37,8,80);   suite_adversarial(JAM_F32,"F32",37,8,80);
    suite_adversarial(JAM_Q4_0,"Q4_0",36,1,64);   suite_adversarial(JAM_Q4_K,"Q4_K",36,1,256);
    suite_adversarial(JAM_Q5_K,"Q5_K",36,1,256);  suite_adversarial(JAM_Q6_K,"Q6_K",36,1,256);

    suite_leak();       /* create/use/destroy cycles must not leak (mallinfo2 gate + LeakSanitizer) */
    suite_api();        /* contexts, options, errors, EINVAL vs EUNSUPPORTED, EBUSY */
    suite_decode_oracle();
    {   /* decode against the bytes: short rows, and rows long enough for 18 super-blocks and the prefetch */
        static const struct { int dt; const char* nm; } D[] = { {JAM_Q8_0,"Q8_0"}, {JAM_Q4_0,"Q4_0"}, {JAM_Q5_0,"Q5_0"},
            {JAM_MXFP4,"MXFP4"}, {JAM_Q4_K,"Q4_K"}, {JAM_Q5_K,"Q5_K"}, {JAM_Q6_K,"Q6_K"} };
        for (unsigned d = 0; d < sizeof D / sizeof *D; ++d) {
            suite_decode(D[d].dt, D[d].nm, 256); suite_decode(D[d].dt, D[d].nm, 1024); suite_decode(D[d].dt, D[d].nm, 4608);
            if (d < 4) suite_decode(D[d].dt, D[d].nm, 1120);   /* 35 blocks: the row kernel's 3 past its groups of 4 */
            printf("decode %-5s worst error %.2e of |w|.|a| (bound %.0e)\n", D[d].nm, g_decode_worst[D[d].dt], DECODE_TOL);
            static const int N[] = { 2, 3, 5, 8, 13, 33 };   /* prefill: both sides of every tile, band and panel width */
            for (unsigned i = 0; i < sizeof N / sizeof *N; ++i) { suite_mm(D[d].dt, D[d].nm, N[i], 256); suite_mm(D[d].dt, D[d].nm, N[i], 1024); }
            printf("mm     %-5s worst error %.2e of |w|.|a| (bound %.0e)\n", D[d].nm, g_mm_worst[D[d].dt], DECODE_TOL);
        }
    }
    suite_band_path();  /* ARM: the prefill band runs for every format from 8 columns, seen in the fan-outs */
    suite_band8();      /* ARM: the 8x4 band's exact bits, per format */
    suite_split();      /* 1 and 3 threads give the same bits on every level */
#ifndef _WIN32
    suite_fork();       /* a parent's context refuses in a forked child */
#endif
    suite_contract();   /* invalid-input error returns */
    suite_pack_api();   /* jam_pack_size/jam_pack_abi: the policy oracle the Java packer trusts */
    suite_share();      /* jam_share: a hint - shared and plain calls must match bit for bit */

    /* Tiny-normal & subnormal activation requantizer guard + NVFP4 0xFF / MXFP4 e=255 edge scales. */
    {
        float tiny_a[4 * 64];
        for (int i = 0; i < 4 * 64; ++i) tiny_a[i] = (i & 1) ? FLT_MIN : (FLT_MIN * 0.5f);
        uint8_t q8_w[4 * 2 * 34]; memset(q8_w, 0, sizeof q8_w);
        for (int r = 0; r < 4; ++r) for (int b = 0; b < 2; ++b) {
            uint8_t* p = q8_w + (r * 2 + b) * 34;
            uint16_t one = jam_ref_f2h(1.0f); memcpy(p, &one, 2);
            memset(p + 2, 1, 32);
        }
        float out[4 * 4];
        for (int ci = 0; ci < NCTX; ++ci) {
            for (int i = 0; i < 16; ++i) out[i] = 999.0f;
            int st = jam_mm(CTX[ci].c, q8_w, JAM_Q8_0, 64, tiny_a, JAM_F32, 64, out, JAM_F32, 4, 4, 4, 64);
            int ok = (st == JAM_OK);
            for (int i = 0; i < 16; ++i) if (!isfinite(out[i]) || fabsf(out[i]) > 1e-30f) ok = 0;
            ++g_checks; if (!ok) { ++g_fail; printf("FAIL tiny-normal requant on ctx %s\n", CTX[ci].lbl); }
        }
        /* NVFP4 scale 0xFF (bit 7 ignored -> 0x7F -> 0.0f) and MXFP4 scale e=255 -> 2^127 */
        uint8_t nv_w[36]; memset(nv_w, 0, sizeof nv_w); nv_w[0] = 0xFF; nv_w[4] = 0x11;
        uint8_t mx_w[17]; memset(mx_w, 0, sizeof mx_w); mx_w[0] = 255;  mx_w[1] = 0x01;
        float ones64[64]; for (int i = 0; i < 64; ++i) ones64[i] = 1.0f;
        float r1 = 99.0f;
        for (int ci = 0; ci < NCTX; ++ci) {
            r1 = 99.0f;
            int st1 = jam_mm(CTX[ci].c, nv_w, JAM_NVFP4, 64, ones64, JAM_F32, 64, &r1, JAM_F32, 1, 1, 1, 64);
            ++g_checks; if (st1 != JAM_OK || r1 != 0.0f) { ++g_fail; printf("FAIL NVFP4 0xFF on ctx %s: st=%d r=%.6g\n", CTX[ci].lbl, st1, r1); }
            r1 = 0.0f;
            int st2 = jam_mm(CTX[ci].c, mx_w, JAM_MXFP4, 32, ones64, JAM_F32, 32, &r1, JAM_F32, 1, 1, 1, 32);
            ++g_checks; if (st2 != JAM_OK || !isfinite(r1)) { ++g_fail; printf("FAIL MXFP4 e=255 on ctx %s: st=%d r=%.6g\n", CTX[ci].lbl, st2, r1); }
        }
    }
    for (int c=0;c<NCTX;c++) if (CTX[c].c) jam_context_free(CTX[c].c);

    /* Precision REGRESSION gate: the per-element pass/fail above is a loose floor (gross-error catch); these
     * bounds are ~10x the actually-observed error, so a kernel that quietly loses precision (worse scale
     * handling, f16 instead of f32 accumulation, a wrong rounding) fails here long before it'd trip the floor.
     * Observed on a 9950X (deterministic int math + IEEE f16; ~2-3x slack for FMA contraction differences). */
    static const struct { const char* nm; double abs, rel; } PREC_MAX[] = {
        {"F32",3e-3,2e-4}, {"Q8_0",5e-4,5e-5},
        /* Metal prefill: half operands + float accumulation, matching the fast llama.cpp numeric tier.
         * The ordinary per-element correctness gate above remains tighter than these drift sentinels. */
        {"Q8_0h",2e-2,1e-2}, {"Q4_0h",2e-2,1e-2}, {"MXFP4h",2e-2,1e-2},
        /* K-quant Metal MMA: same half tier; the error is judged vs the half-staged reference
         * (g_metal_half_ref), so these bound only the accumulation-order noise on top of it. */
        {"Q4_Kh",2e-2,1e-2}, {"Q5_Kh",2e-2,1e-2}, {"Q6_Kh",2e-2,1e-2},
        /* low-bit codes are exact in half: only accumulation noise (~9e-6 rel on M3 Pro) remains */
        {"Q2_0h",2e-2,1e-4}, {"PQ2_0h",2e-2,1e-4}, {"PTQ1_0h",2e-2,1e-4},
        {"MXFP4",5e-4,5e-5}, {"NVFP4",5e-4,5e-5}, {"Q1_0",5e-3,5e-5}, {"Q2_0",5e-3,5e-5}, {"PQ2_0",5e-3,5e-5}, {"PTQ1_0",5e-3,5e-5},
        {"Q4_K",4e-3,1.5e-3}, {"Q5_K",5e-3,2e-3}, {"Q6_K",6e-3,1.5e-3}, {"Q4_0",5e-4,5e-5}, {"Q5_0",5e-4,5e-5},
        /* packed layouts: identical values, identical numeric tier */
        {"Q4_Kp",4e-3,1.5e-3}, {"Q5_Kp",5e-3,2e-3}, {"Q6_Kp",6e-3,1.5e-3}, {"Q4_0p",5e-4,5e-5},
        {"MXFP4p",5e-4,5e-5},
        {"F16",1e-3,1e-4},
        /* BF16: the vdpbf16ps path (Zen4+/CPX) rounds the ACTIVATIONS to bf16 too (llama.cpp's
         * tinyBLAS contract) - ~8 mantissa bits on both operands, so ~1e-2 relative on a dot is the
         * format's honest noise floor, not a kernel regression. */
        {"BF16",5e-2,2e-2},
    };
    printf("\nprecision - worst error vs nearest reference (max over all contexts + sizes; bound = ~10x observed):\n");
    for (int i=0;i<g_prec_n;i++) {
        int found = 0;
        double ab=0.0, rb=0.0;
        for (unsigned p=0;p<sizeof PREC_MAX/sizeof*PREC_MAX;p++) if (!strcmp(PREC_MAX[p].nm,g_prec[i].nm)) { ab=PREC_MAX[p].abs; rb=PREC_MAX[p].rel; found=1; }
        int over = !found || g_prec[i].maxabs>ab || g_prec[i].maxrel>rb;
        printf("   %-6s  abs=%.2e (<%.0e)  rel=%.2e (<%.0e)%s\n",
               g_prec[i].nm, g_prec[i].maxabs, ab, g_prec[i].maxrel, rb,
               !found ? "   [FAIL: missing PREC_MAX entry]" : (over ? "   [FAIL: precision regression]" : ""));
        if (over) { ++g_checks; ++g_fail; }
    }
    printf("\n%d/%d checks passed across %d kernel contexts\n", g_checks-g_fail, g_checks, NCTX);
    return g_fail ? 1 : 0;
}
