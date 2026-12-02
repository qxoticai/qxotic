/* Direct-layout 4-row x 1-column SDOT GEMV for 32-element block quants.
 *
 * The activation block is shared by four weight rows: 4x fewer activation and scale loads, four
 * independent SDOT chains, and the rows' results in one vector (lane = row). Weights stay in their
 * original GGUF layout; there is no packing or persistent scratch.
 *
 * The includer defines JAM_BLK, JAM_DECODE and JAM_GEMV_NAME. */
void JAM_GEMV_NAME(void* arg, int rb, int re, int tid) {
    (void) tid;
    const jam_q8_job* J = (const jam_q8_job*) arg;
    const char* W = (const char*) J->a;
    float* C = (float*) J->c;
    const int nb = J->nb;
    const size_t wrow = (size_t)(J->lda / 32);
    const int8_t* q = J->aq;
    const float* d = J->ad;

    int i = rb;
    for (; i + 4 <= re; i += 4) {
        const JAM_BLK* w0 = (const JAM_BLK*)(W + (size_t)(i + 0) * wrow * sizeof(JAM_BLK));
        const JAM_BLK* w1 = (const JAM_BLK*)(W + (size_t)(i + 1) * wrow * sizeof(JAM_BLK));
        const JAM_BLK* w2 = (const JAM_BLK*)(W + (size_t)(i + 2) * wrow * sizeof(JAM_BLK));
        const JAM_BLK* w3 = (const JAM_BLK*)(W + (size_t)(i + 3) * wrow * sizeof(JAM_BLK));
        float32x4_t f = vdupq_n_f32(0);   /* lane = row */

        for (int blk = 0; blk < nb; ++blk) {
            const int8_t* p = q + (size_t)blk * 32;
            const int8x16_t alo = vld1q_s8(p), ahi = vld1q_s8(p + 16);
            int8x16_t lo, hi;
            float d0, d1, d2, d3;

            JAM_DECODE(&w0[blk], &lo, &hi, &d0);
            const int32x4_t p0 = JAM_BLKDOT(lo, hi, alo, ahi);
            JAM_DECODE(&w1[blk], &lo, &hi, &d1);
            const int32x4_t p1 = JAM_BLKDOT(lo, hi, alo, ahi);
            JAM_DECODE(&w2[blk], &lo, &hi, &d2);
            const int32x4_t p2 = JAM_BLKDOT(lo, hi, alo, ahi);
            JAM_DECODE(&w3[blk], &lo, &hi, &d3);
            const int32x4_t p3 = JAM_BLKDOT(lo, hi, alo, ahi);
            /* the rows' dots summed as ints, then one convert and one FMA for the four (the band's
             * arithmetic); the scales go lane by lane, never through memory */
            float32x4_t dw = vdupq_n_f32(d0);
            dw = vsetq_lane_f32(d1, dw, 1); dw = vsetq_lane_f32(d2, dw, 2); dw = vsetq_lane_f32(d3, dw, 3);
            f = vfmaq_f32(f, vcvtq_f32_s32(jam_krow4(p0, p1, p2, p3)), vmulq_n_f32(dw, d[blk]));
        }
        vst1q_f32(C + i, f);
    }

    /* A worker's row range need not be a multiple of four. */
    for (; i < re; ++i) {
        const JAM_BLK* w = (const JAM_BLK*)(W + (size_t)i * wrow * sizeof(JAM_BLK));
        float32x4_t f = vdupq_n_f32(0);
        for (int blk = 0; blk < nb; ++blk) {
            const int8_t* p = q + (size_t)blk * 32;
            int8x16_t lo, hi;
            float dw;
            JAM_DECODE(&w[blk], &lo, &hi, &dw);
            f = vfmaq_n_f32(f,
                            vcvtq_f32_s32(JAM_BLKDOT(lo, hi, vld1q_s8(p), vld1q_s8(p + 16))),
                            dw * d[blk]);
        }
        C[i] = vaddvq_f32(f);
    }
}
