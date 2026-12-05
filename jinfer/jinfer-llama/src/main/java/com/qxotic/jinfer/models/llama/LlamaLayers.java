package com.qxotic.jinfer.models.llama;

import com.qxotic.jinfer.Parallel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Activations;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.kernels.FlashAttention;
import com.qxotic.jinfer.kernels.MatMul;
import com.qxotic.jinfer.kernels.Norms;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.kernels.Trace;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;

/**
 * The pieces of the Llama forward pass, as static steps over explicit buffers: embedding, one
 * decoder layer, the last layer's K/V half, the lazy tail of one row, and the head. {@link Llama}
 * runs them in order on one state; a pipeline stage can run a range of layers with its own {@link
 * Scratch} and K/V caches, and get the same numbers.
 *
 * <p>Every method is the exact code {@link Llama} runs (same kernels, same order), so results are
 * bit-identical for the same batch.
 */
public final class LlamaLayers {

    private LlamaLayers() {}

    /**
     * Working buffers of one forward, sized by the batch (never by the context): the residual
     * stream, projections, attention and FFN scratch, RoPE rows, and the single-row buffers of the
     * lazy tail. Not thread-safe; one per state or per pipeline stage.
     */
    public static final class Scratch {

        private final int batchCapacity;

        /** The residual stream every block adds back into. */
        final MemoryView<MemorySegment> residual;

        /** Pre-norm output - the input of EVERY projection; second life as the FFN down dest. */
        final MemoryView<MemorySegment> normed;

        /** Q projection (roped in place per row). */
        final MemoryView<MemorySegment> query;

        /** Flash-attention result, all heads concatenated, pre-o_proj. */
        final MemoryView<MemorySegment> attnOut;

        /** FFN gate projection; post silu-multiply the gated hidden. */
        final MemoryView<MemorySegment> hidden;

        /** FFN up projection (the multiplicand consumed by siluMultiply). */
        final MemoryView<MemorySegment> hidden2;

        /**
         * Lazy last-layer tail: single-row finished hidden + scratch, kept DISTINCT from the batch
         * buffers so residual/batchK/batchV stay read-only across queries (any retained row can be
         * finished, in any order, repeatedly).
         */
        final MemoryView<MemorySegment> th, tailScratch;

        final MemoryView<MemorySegment> ropeCos, ropeSin;
        final FlashAttention.DecodeScratch decodeScratch;
        final MemoryView<MemorySegment> batchK, batchV; // this chunk's K/V (uniform kvDim)

        public Scratch(
                Llama.Configuration config,
                int batchCapacity,
                MemoryAllocator<MemorySegment> memory) {
            if (batchCapacity <= 0)
                throw new IllegalArgumentException("batchCapacity " + batchCapacity);
            this.batchCapacity = batchCapacity;
            int dim = config.embeddingLength();
            int queryDim = config.queryDim();
            int kvDim = config.kvDim();
            int hiddenDim = config.hiddenDim();
            this.residual = Views.allocateF32(memory, batchCapacity, dim);
            this.normed = Views.allocateF32(memory, batchCapacity, dim);
            this.batchK = Views.allocateF32(memory, batchCapacity, kvDim);
            this.batchV = Views.allocateF32(memory, batchCapacity, kvDim);
            this.query = Views.allocateF32(memory, batchCapacity, queryDim);
            this.attnOut = Views.allocateF32(memory, batchCapacity, queryDim);
            this.hidden = Views.allocateF32(memory, batchCapacity, hiddenDim);
            this.hidden2 = Views.allocateF32(memory, batchCapacity, hiddenDim);
            this.th = Views.allocateF32(memory, 1, dim);
            this.tailScratch = Views.allocateF32(memory, 1, dim);
            // rotary values for the batch about to be ingested: sized by BATCH, never context
            this.ropeCos = Views.allocateF32(memory, batchCapacity, config.ropeHalf());
            this.ropeSin = Views.allocateF32(memory, batchCapacity, config.ropeHalf());
            this.decodeScratch = new FlashAttention.DecodeScratch(memory);
        }

        /** Rows the batch buffers hold. */
        public int batchCapacity() {
            return batchCapacity;
        }

        /** The residual stream, {@code [batchCapacity, dim]} F32: a layer's input and output. */
        public MemoryView<MemorySegment> residual() {
            return residual;
        }

        /** The row {@link #tail} finished, {@code [1, dim]} F32 (before the final norm). */
        public MemoryView<MemorySegment> finished() {
            return th;
        }

        /** {@code [1, dim]} F32 scratch the head may normalize into. */
        public MemoryView<MemorySegment> headInput() {
            return normed;
        }
    }

    /**
     * RoPE rows for positions {@code [startPos, startPos + seqLen)}: once per batch, before the
     * layers. An angle depends on the position and the schedule, never on the layer.
     */
    public static void fillRope(
            Llama.Configuration config,
            RoPE.Schedule rope,
            Scratch scratch,
            int startPos,
            int seqLen) {
        RoPE.fill(scratch.ropeCos, scratch.ropeSin, startPos, seqLen, config.ropeHalf(), rope);
    }

    /** Token embeddings of {@code tokens[0..seqLen)} into {@code residual} rows, scaled. */
    public static void embed(
            Llama.Configuration config,
            MemoryView<MemorySegment> tokenEmbeddings,
            int[] tokens,
            int seqLen,
            MemoryView<MemorySegment> residual) {
        int dim = config.embeddingLength();
        Views.checkAlive(tokenEmbeddings, "tokenEmbeddings"); // fail-fast on freed weights
        Convert.gatherToF32(tokenEmbeddings, tokens, 0, seqLen, residual, 0, dim);
        float embScale = config.embeddingScale();
        if (embScale != 1.0f) {
            Ops.multiplyInPlace(residual, 0, Math.multiplyExact(seqLen, dim), embScale);
        }
    }

    /**
     * One full decoder layer over the {@code seqLen} rows of {@code scratch.residual()}: attention
     * (committing this chunk's K/V at {@code startPos}) and FFN, both with their residual adds.
     * Needs {@link #fillRope} for this batch first.
     */
    public static void layer(
            Llama.Configuration config,
            Llama.LayerWeights lw,
            int layer,
            Scratch state,
            MemoryView<MemorySegment> keyCache,
            MemoryView<MemorySegment> valueCache,
            int startPos,
            int seqLen) {
        int dim = config.embeddingLength();
        float eps = config.rmsNormEps();
        float residScale = config.residualScale();
        Norms.rmsnormRows(state.normed, state.residual, lw.attnNorm(), seqLen, dim, eps);
        attention(config, lw, layer, state, keyCache, valueCache, startPos, seqLen);
        Ops.addScaledRows(state.residual, state.normed, seqLen, dim, residScale);
        Norms.rmsnormRows(state.normed, state.residual, lw.ffnNorm(), seqLen, dim, eps);
        feedForward(config, lw, state, seqLen);
        Ops.addScaledRows(state.residual, state.normed, seqLen, dim, residScale);
        if (Trace.ENABLED) {
            Trace.sum("l_out-" + layer, state.residual, seqLen * dim);
        }
    }

    /**
     * Commit this chunk's F32 K/V (state.batchK/batchV) into the F16 cache at {@code [startPos,
     * startPos+seqLen)}. Called INSIDE the layer: the batch buffers are single allocations reused
     * by every layer, so a deferred commit would write the LAST layer's values everywhere (the Qwen
     * 3 bug, ported as law).
     */
    private static void commitKv(
            Llama.Configuration config,
            Scratch state,
            MemoryView<MemorySegment> keyCache,
            MemoryView<MemorySegment> valueCache,
            int startPos,
            int seqLen) {
        int kvDim = config.kvDim();
        long cacheOffset = Math.multiplyExact((long) startPos, kvDim);
        Convert.f32ToF16Rows(state.batchK, keyCache, cacheOffset, seqLen, kvDim);
        Convert.f32ToF16Rows(state.batchV, valueCache, cacheOffset, seqLen, kvDim);
    }

    /**
     * Last-layer K/V half: pre-norm all rows, project + RoPE (NoPE-aware) K, and commit K/V to the
     * cache. No Q, no attention, no O, no FFN - and state.residual is left untouched (the
     * last-layer input residual), for {@link #tail} to finish the rows a caller asks for.
     */
    public static void writeKv(
            Llama.Configuration config,
            Llama.LayerWeights lw,
            int l,
            Scratch state,
            MemoryView<MemorySegment> keyCache,
            MemoryView<MemorySegment> valueCache,
            int startPos,
            int seqLen) {
        int dim = config.embeddingLength(), kvDim = config.kvDim(), headSize = config.headSize();
        int kvHeads = config.numberOfKeyValueHeads(), ropeHalf = config.ropeHalf();
        float eps = config.rmsNormEps();
        Norms.rmsnormRows(state.normed, state.residual, lw.attnNorm(), seqLen, dim, eps);
        MatMul.gemm(lw.wk(), state.normed, state.batchK, seqLen);
        MatMul.gemm(lw.wv(), state.normed, state.batchV, seqLen);
        addBias(state.batchK, lw.bk(), seqLen, kvDim);
        addBias(state.batchV, lw.bv(), seqLen, kvDim);
        if (config.useRope(l)) {
            Parallel.forLoop(
                    seqLen,
                    s -> {
                        for (int h = 0; h < kvHeads; h++) {
                            RoPE.applyInterleaved(
                                    state.batchK,
                                    (long) s * kvDim + h * headSize,
                                    s,
                                    state.ropeCos,
                                    state.ropeSin,
                                    ropeHalf);
                        }
                    });
        }
        commitKv(config, state, keyCache, valueCache, startPos, seqLen); // the tail reads the cache
    }

    /**
     * Lazy tail: finish the last layer {@code l} for chunk row {@code i} (global position {@code
     * pos}) into {@code state.finished()}, reading its input from state.residual[i] and attending
     * cache[0..pos] inclusive - a single causal query aimed at row i (its own K/V is already in the
     * F16 cache from {@link #writeKv}, read like any other position). state.residual is never
     * written; row 0 of the RoPE buffers is refilled for {@code pos}.
     */
    public static void tail(
            Llama.Configuration config,
            RoPE.Schedule rope,
            Llama.LayerWeights lw,
            int l,
            Scratch state,
            MemoryView<MemorySegment> keyCache,
            MemoryView<MemorySegment> valueCache,
            int i,
            int pos) {
        int dim = config.embeddingLength(), kvDim = config.kvDim(), queryDim = config.queryDim();
        int heads = config.numberOfHeads(),
                headSize = config.headSize(),
                kvMul = heads / config.numberOfKeyValueHeads();
        int ropeHalf = config.ropeHalf();
        float eps = config.rmsNormEps(),
                residScale = config.residualScale(),
                attScale = config.attentionScale();

        // pre-norm reads residual[i] directly (read-only)
        Norms.rmsnorm(
                state.tailScratch, 0, state.residual, (long) i * dim, lw.attnNorm(), dim, eps);
        // Q for this row (query is free scratch outside a forward)
        MatMul.gemm(lw.wq(), state.tailScratch, state.query, 1);
        addBias(state.query, lw.bq(), 1, queryDim);
        if (config.useRope(l)) {
            // the lazy tail runs outside any ingest, so it fills row 0 for its own position
            // rather than trusting whatever range the last fill covered
            RoPE.fill(state.ropeCos, state.ropeSin, pos, 1, ropeHalf, rope);
            for (int h = 0; h < heads; h++) {
                RoPE.applyInterleaved(
                        state.query,
                        (long) h * headSize,
                        0,
                        state.ropeCos,
                        state.ropeSin,
                        ropeHalf);
            }
        }
        float aScale = config.attnTemp(pos);
        if (aScale != 1.0f) {
            Ops.multiplyInPlace(state.query, 0, queryDim, aScale);
        }
        // Single causal query over cache[0..pos] INCLUSIVE (batchK/batchV = null): row i's own
        // K/V is already in the F16 cache from writeKv, read like every other position.
        FlashAttention.flashDecode(
                state.query,
                state.attnOut,
                keyCache,
                valueCache,
                null,
                null,
                heads,
                pos,
                0,
                headSize,
                kvDim,
                kvMul,
                attScale,
                0,
                null,
                state.decodeScratch);
        MatMul.gemm(lw.wo(), state.attnOut, state.tailScratch, 1);
        addBias(state.tailScratch, lw.bo(), 1, dim);
        // th = residual[i] + residScale*O (born, no seed copy)
        Ops.addScaledInto(
                state.th, state.residual, (long) i * dim, state.tailScratch, dim, residScale);
        Norms.rmsnorm(state.tailScratch, 0, state.th, 0, lw.ffnNorm(), dim, eps);
        feedForwardRow(config, lw, state, state.tailScratch); // SwiGLU, one row, in place
        Ops.addScaledRows(
                state.th, state.tailScratch, 1, dim, residScale); // FFN residual -> th finished
    }

    /**
     * The head over one finished row: {@code logits = wcls · rmsnorm(hidden[row])}, divided by the
     * logit scale. {@code normed} is a {@code [≥1, dim]} F32 scratch.
     */
    public static void head(
            Llama.Configuration config,
            MemoryView<MemorySegment> finalNorm,
            MemoryView<MemorySegment> wcls,
            MemoryView<MemorySegment> hidden,
            long hiddenOffset,
            MemoryView<MemorySegment> normed,
            MemoryView<MemorySegment> logits) {
        Views.checkAlive(finalNorm, "finalNorm");
        int dim = config.embeddingLength();
        Norms.rmsnorm(normed, 0, hidden, hiddenOffset, finalNorm, dim, config.rmsNormEps());
        MatMul.gemv(wcls, normed, logits);
        float ls = config.logitScale();
        if (ls != 1.0f) {
            Ops.divideInPlace(logits, 0, config.vocabularySize(), ls);
        }
    }

    /**
     * Standard RoPE GQA attention: Q/K/V projections, per-row interleaved RoPE (+ optional
     * attn-temp), K/V committed to the contiguous cache, then causal flash attention (or
     * single-token decode), output projection written back to {@code state.normed}.
     */
    private static void attention(
            Llama.Configuration config,
            Llama.LayerWeights lw,
            int layer,
            Scratch state,
            MemoryView<MemorySegment> keyCache,
            MemoryView<MemorySegment> valueCache,
            int startPos,
            int seqLen) {
        int dim = config.embeddingLength();
        int headSize = config.headSize();
        int heads = config.numberOfHeads();
        int kvHeads = config.numberOfKeyValueHeads();
        int kvDim = config.kvDim();
        int queryDim = config.queryDim();
        int kvMul = heads / kvHeads;
        int ropeHalf = config.ropeHalf();

        MatMul.gemm(lw.wq(), state.normed, state.query, seqLen);
        MatMul.gemm(lw.wk(), state.normed, state.batchK, seqLen);
        MatMul.gemm(lw.wv(), state.normed, state.batchV, seqLen);
        addBias(state.query, lw.bq(), seqLen, queryDim);
        addBias(state.batchK, lw.bk(), seqLen, kvDim);
        addBias(state.batchV, lw.bv(), seqLen, kvDim);
        boolean useRope = config.useRope(layer); // SmolLM3 NoPE: some layers skip RoPE entirely
        Parallel.forLoop(
                seqLen,
                s -> {
                    if (useRope) {
                        for (int h = 0; h < heads; h++) {
                            RoPE.applyInterleaved(
                                    state.query,
                                    (long) s * queryDim + h * headSize,
                                    s,
                                    state.ropeCos,
                                    state.ropeSin,
                                    ropeHalf);
                        }
                        for (int h = 0; h < kvHeads; h++) {
                            RoPE.applyInterleaved(
                                    state.batchK,
                                    (long) s * kvDim + h * headSize,
                                    s,
                                    state.ropeCos,
                                    state.ropeSin,
                                    ropeHalf);
                        }
                    }
                    float aScale = config.attnTemp(startPos + s);
                    if (aScale != 1.0f) {
                        Ops.multiplyInPlace(state.query, (long) s * queryDim, queryDim, aScale);
                    }
                });

        float attScale = config.attentionScale();
        // Full causal attention over cache[0..startPos) + this chunk's F32 K/V; window=0.
        if (seqLen == 1) {
            FlashAttention.flashDecode(
                    state.query,
                    state.attnOut,
                    keyCache,
                    valueCache,
                    state.batchK,
                    state.batchV,
                    heads,
                    startPos,
                    0,
                    headSize,
                    kvDim,
                    kvMul,
                    attScale,
                    0,
                    null,
                    state.decodeScratch);
        } else {
            FlashAttention.slidingWindowPrefill(
                    state.query,
                    state.attnOut,
                    keyCache,
                    valueCache,
                    state.batchK,
                    state.batchV,
                    heads,
                    startPos,
                    seqLen,
                    headSize,
                    kvDim,
                    queryDim,
                    kvDim,
                    kvMul,
                    attScale,
                    0,
                    0,
                    null);
        }
        commitKv(config, state, keyCache, valueCache, startPos, seqLen);
        MatMul.gemm(lw.wo(), state.attnOut, state.normed, seqLen);
        addBias(state.normed, lw.bo(), seqLen, dim);
    }

    /** Dense SwiGLU FFN over the pre-normed rows in {@code state.normed}, written back in place. */
    private static void feedForward(
            Llama.Configuration config, Llama.LayerWeights lw, Scratch state, int seqLen) {
        int dim = config.embeddingLength(), hiddenDim = config.hiddenDim();
        MatMul.gemm(lw.w1(), state.normed, state.hidden, seqLen);
        MatMul.gemm(lw.w3(), state.normed, state.hidden2, seqLen);
        addBias(state.hidden, lw.b1(), seqLen, hiddenDim);
        addBias(state.hidden2, lw.b3(), seqLen, hiddenDim);
        Activations.siluMultiplyRows(state.hidden, state.hidden2, seqLen, hiddenDim);
        MatMul.gemm(lw.w2(), state.hidden, state.normed, seqLen);
        addBias(state.normed, lw.b2(), seqLen, dim);
    }

    /** The one-row FFN of the lazy tail, over {@code io} in place (gate into hidden/hidden2). */
    private static void feedForwardRow(
            Llama.Configuration config,
            Llama.LayerWeights lw,
            Scratch state,
            MemoryView<MemorySegment> io) {
        int dim = config.embeddingLength(), hiddenDim = config.hiddenDim();
        MatMul.gemm(lw.w1(), io, state.hidden, 1);
        MatMul.gemm(lw.w3(), io, state.hidden2, 1);
        addBias(state.hidden, lw.b1(), 1, hiddenDim);
        addBias(state.hidden2, lw.b3(), 1, hiddenDim);
        Activations.siluMultiply(state.hidden, 0, state.hidden2, 0, hiddenDim);
        MatMul.gemm(lw.w2(), state.hidden, io, 1);
        addBias(io, lw.b2(), 1, dim);
    }

    private static void addBias(
            MemoryView<MemorySegment> output,
            MemoryView<MemorySegment> bias,
            int rows,
            int columns) {
        if (bias != null) Ops.addRowBiasInPlace(output, 0, bias, 0, rows, columns);
    }
}
