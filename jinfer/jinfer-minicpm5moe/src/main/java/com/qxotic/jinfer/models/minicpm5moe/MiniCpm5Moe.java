package com.qxotic.jinfer.models.minicpm5moe;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.ContextConfiguration;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Parallel;
import com.qxotic.jinfer.Segments;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Activations;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.kernels.FlashAttention;
import com.qxotic.jinfer.kernels.KvTransfer;
import com.qxotic.jinfer.kernels.MatMul;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.kernels.Moe;
import com.qxotic.jinfer.kernels.Norms;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.kernels.Trace;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.gguf.GGUFTokenizerLoader;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Map;
import java.util.Optional;

/**
 * OpenBMB MiniCPM5 MoE decoder ({@code minicpm5_moe}): full causal attention with a sigmoid output
 * gate before {@code o_proj}, leading dense FFN layers, then sigmoid-routed experts with a
 * selection bias and a shared expert. Mirrors llama.cpp's {@code src/models/minicpm5-moe.cpp}.
 */
public final class MiniCpm5Moe
        implements LanguageModel<
                MiniCpm5Moe.Configuration, MiniCpm5Moe.Weights, MiniCpm5Moe.State> {
    static final String ARCH = "minicpm5_moe";
    private static final int SIGMOID_GATING = 2;

    private final Configuration configuration;
    private final Tokenizer tokenizer;
    private final Weights weights;

    MiniCpm5Moe(Configuration configuration, Tokenizer tokenizer, Weights weights) {
        this.configuration = configuration;
        this.tokenizer = tokenizer;
        this.weights = weights;
    }

    @Override
    public Configuration configuration() {
        return configuration;
    }

    @Override
    public Weights weights() {
        return weights;
    }

    public Tokenizer tokenizer() {
        return tokenizer;
    }

    @Override
    public Optional<CheckpointCodec<State>> checkpointCodec() {
        int layers = configuration.numberOfLayers, kvDim = configuration.kvDim();
        long bytesPerPosition = KvTransfer.kvRowBytes(layers, kvDim);
        return Optional.of(
                new CheckpointCodec<>() {
                    @Override
                    protected long sizeOf(int positions) {
                        return Math.multiplyExact((long) positions, bytesPerPosition);
                    }

                    @Override
                    protected void transfer(
                            State state, int from, int to, MemorySegment blob, boolean capture) {
                        KvTransfer.transferFullLayers(
                                state.keyCache,
                                state.valueCache,
                                layers,
                                from,
                                to,
                                kvDim,
                                blob,
                                0L,
                                capture);
                    }
                });
    }

    @Override
    public State newState(
            int contextCapacity, int batchCapacity, MemoryArena<MemorySegment> arena) {
        return new State(configuration, contextCapacity, batchCapacity, arena, false);
    }

    @Override
    public State newState(int contextCapacity, int batchCapacity) {
        return Arenas.createOwned(
                arena -> new State(configuration, contextCapacity, batchCapacity, arena, true));
    }

    @Override
    public void ingest(State state, Batch batch) {
        state.exclusively(() -> forward(state, batch));
        Reference.reachabilityFence(this);
    }

    private void forward(State state, Batch batch) {
        int rows = batch.count();
        if (rows <= 0 || rows > state.batchCapacity())
            throw new IllegalArgumentException("invalid MiniCPM5 MoE batch size " + rows);
        int start = state.position();
        if (start + rows > state.contextCapacity())
            throw new IllegalArgumentException("batch exceeds the allocated context");
        int[] tokens =
                switch (batch.input()) {
                    case Batch.Input.Tokens t -> t.ids();
                    case Batch.Input.Sequences ignored ->
                            throw new UnsupportedOperationException(
                                    "MiniCPM5 MoE does not support packed sequences");
                    case Batch.Input.Embeddings ignored ->
                            throw new UnsupportedOperationException("MiniCPM5 MoE is text-only");
                };
        for (int token : tokens)
            if (token < 0 || token >= configuration.vocabularySize)
                throw new IllegalArgumentException("token id outside the vocabulary: " + token);
        Configuration c = configuration;
        RoPE.fill(
                state.ropeCos, state.ropeSin, start, rows, c.ropeDimensionCount / 2, weights.rope);
        Views.checkAlive(weights.tokenEmbedding, "tokenEmbedding");
        Convert.gatherToF32(
                weights.tokenEmbedding, tokens, 0, rows, state.residual, 0, c.embeddingLength);
        for (int layer = 0; layer < c.numberOfLayers; layer++)
            decoderBlock(state, layer, start, rows);
        state.advance(batch);
    }

    private void decoderBlock(State state, int layer, int startPos, int rows) {
        Configuration c = configuration;
        LayerWeights w = weights.layers[layer];
        Norms.rmsnormRowsGgml(
                state.normed, state.residual, w.attnNorm, rows, c.embeddingLength, c.rmsNormEps);
        attention(state, layer, startPos, rows);
        Ops.addRows(state.residual, state.branch, rows, c.embeddingLength);
        Norms.rmsnormRowsGgml(
                state.normed, state.residual, w.ffnNorm, rows, c.embeddingLength, c.rmsNormEps);
        if (layer < c.denseLeadingLayers) denseFfn(state, w.dense, rows);
        else moe(state, w.moe, rows);
        Ops.addRows(state.residual, state.branch, rows, c.embeddingLength);
        if (Trace.ENABLED) Trace.sum("l_out-" + layer, state.residual, rows * c.embeddingLength);
    }

    private void attention(State state, int layer, int startPos, int rows) {
        Configuration c = configuration;
        LayerWeights w = weights.layers[layer];
        int heads = c.headCount, headSize = c.headSize, kvDim = c.kvDim(), queryDim = c.queryDim();
        int kvMul = heads / c.keyValueHeadCount, ropeLanes = c.ropeDimensionCount / 2;

        MatMul.gemm(w.query, state.normed, state.query, rows);
        MatMul.gemm(w.key, state.normed, state.batchK, rows);
        MatMul.gemm(w.value, state.normed, state.batchV, rows);
        MatMul.gemm(w.attentionGate, state.normed, state.attentionGate, rows);
        Parallel.forLoop(
                rows,
                row -> {
                    for (int head = 0; head < heads; head++)
                        RoPE.applyNeox(
                                state.query,
                                (long) row * queryDim + (long) head * headSize,
                                row,
                                state.ropeCos,
                                state.ropeSin,
                                ropeLanes);
                    for (int head = 0; head < c.keyValueHeadCount; head++)
                        RoPE.applyNeox(
                                state.batchK,
                                (long) row * kvDim + (long) head * headSize,
                                row,
                                state.ropeCos,
                                state.ropeSin,
                                ropeLanes);
                });
        float scale = 1f / (float) Math.sqrt(headSize);
        if (rows == 1) {
            FlashAttention.flashDecode(
                    state.query,
                    state.attentionOut,
                    state.keyCache[layer],
                    state.valueCache[layer],
                    state.batchK,
                    state.batchV,
                    heads,
                    startPos,
                    0,
                    headSize,
                    kvDim,
                    kvMul,
                    scale,
                    0,
                    null,
                    state.decodeScratch);
        } else {
            FlashAttention.slidingWindowPrefill(
                    state.query,
                    state.attentionOut,
                    state.keyCache[layer],
                    state.valueCache[layer],
                    state.batchK,
                    state.batchV,
                    heads,
                    startPos,
                    rows,
                    headSize,
                    kvDim,
                    queryDim,
                    kvDim,
                    kvMul,
                    scale,
                    0,
                    0,
                    null);
        }
        // attn_out * sigmoid(gate), elementwise, before o_proj. The exact scalar sigmoid, not
        // the fused tanh-form kernel: that one flipped a greedy choice llama.cpp makes, for ~1%
        sigmoidMultiplyGate(state.attentionOut, state.attentionGate, rows, queryDim);
        MatMul.gemm(w.output, state.attentionOut, state.branch, rows);
        long cacheOffset = (long) startPos * kvDim;
        Convert.f32ToF16Rows(state.batchK, state.keyCache[layer], cacheOffset, rows, kvDim);
        Convert.f32ToF16Rows(state.batchV, state.valueCache[layer], cacheOffset, rows, kvDim);
    }

    private void denseFfn(State state, DenseWeights w, int rows) {
        MatMul.gemm(w.gate, state.normed, state.denseHidden, rows);
        MatMul.gemm(w.up, state.normed, state.denseHidden2, rows);
        Activations.siluMultiplyRows(
                state.denseHidden, state.denseHidden2, rows, configuration.feedForwardLength);
        MatMul.gemm(w.down, state.denseHidden, state.branch, rows);
    }

    private void moe(State state, MoeWeights w, int rows) {
        Configuration c = configuration;
        MatMul.gemm(w.router, state.normed, state.moeRouter, rows);
        sigmoidRouterWithBias(
                state.moeRouter, state.moeSelection, w.selectionBias, rows, c.expertCount);
        Moe.selectTopK(
                state.moeSelection,
                state.moeRouter,
                rows,
                c.expertCount,
                c.expertUsedCount,
                state.moeRowTopE,
                state.moeRowTopP,
                state.moeExpertCounts);
        Moe.normalizeTopP(state.moeRowTopP, rows, c.expertUsedCount);
        for (int route = 0; route < rows * c.expertUsedCount; route++)
            state.moeRowTopP[route] *= c.expertWeightsScale;
        Moe.dispatch(
                state.moeRouting,
                rows,
                c.embeddingLength,
                state.normed,
                state.moeGather,
                state.moeDown,
                state.branch,
                null,
                (expert, count, gather, output) -> {
                    MatMul.gemm(w.expertGate[expert], gather, state.moeHidden, count);
                    MatMul.gemm(w.expertUp[expert], gather, state.moeHidden2, count);
                    Activations.siluMultiplyRows(
                            state.moeHidden, state.moeHidden2, count, c.expertFeedForwardLength);
                    MatMul.gemm(w.expertDown[expert], state.moeHidden, output, count);
                });
        MatMul.gemm(w.sharedGate, state.normed, state.sharedHidden, rows);
        MatMul.gemm(w.sharedUp, state.normed, state.sharedHidden2, rows);
        Activations.siluMultiplyRows(
                state.sharedHidden, state.sharedHidden2, rows, c.sharedFeedForwardLength);
        MatMul.gemm(w.sharedDown, state.sharedHidden, state.moeDown, rows);
        Ops.addRows(state.branch, state.moeDown, rows, c.embeddingLength);
    }

    private static void sigmoidMultiplyGate(
            MemoryView<MemorySegment> out, MemoryView<MemorySegment> gate, int rows, int dim) {
        MemoryView<MemorySegment> outView = Views.castToSegmentBacked(out, "out");
        MemoryView<MemorySegment> gateView = Views.castToSegmentBacked(gate, "gate");
        MemorySegment outSeg = outView.memory().base();
        MemorySegment gateSeg = gateView.memory().base();
        long outBase = outView.byteOffset();
        long gateBase = gateView.byteOffset();
        try {
            if (rows == 1) {
                sigmoidMultiplyRow(outSeg, outBase, gateSeg, gateBase, 0, dim);
            } else {
                Parallel.forLoop(
                        rows,
                        row ->
                                sigmoidMultiplyRow(
                                        outSeg, outBase, gateSeg, gateBase, (long) row * dim, dim));
            }
        } finally {
            Reference.reachabilityFence(out);
            Reference.reachabilityFence(gate);
        }
    }

    private static void sigmoidMultiplyRow(
            MemorySegment outSeg,
            long outBase,
            MemorySegment gateSeg,
            long gateBase,
            long rowOff,
            int dim) {
        for (int i = 0; i < dim; i++) {
            long off = (rowOff + i) * Float.BYTES;
            float g = Activations.sigmoid(Segments.readFloat(gateSeg, gateBase + off));
            Segments.writeFloat(
                    outSeg, outBase + off, Segments.readFloat(outSeg, outBase + off) * g);
        }
    }

    private static void sigmoidRouterWithBias(
            MemoryView<MemorySegment> router,
            MemoryView<MemorySegment> selection,
            MemoryView<MemorySegment> bias,
            int rows,
            int experts) {
        MemoryView<MemorySegment> routerView = Views.castToSegmentBacked(router, "router");
        MemoryView<MemorySegment> selView = Views.castToSegmentBacked(selection, "selection");
        MemoryView<MemorySegment> biasView = Views.castToSegmentBacked(bias, "bias");
        MemorySegment routerSeg = routerView.memory().base();
        MemorySegment selSeg = selView.memory().base();
        MemorySegment biasSeg = biasView.memory().base();
        long routerBase = routerView.byteOffset();
        long selBase = selView.byteOffset();
        long biasBase = biasView.byteOffset();
        try {
            if (rows == 1) {
                sigmoidRouterRow(
                        routerSeg, routerBase, selSeg, selBase, biasSeg, biasBase, 0, experts);
            } else {
                Parallel.forLoop(
                        rows,
                        row ->
                                sigmoidRouterRow(
                                        routerSeg,
                                        routerBase,
                                        selSeg,
                                        selBase,
                                        biasSeg,
                                        biasBase,
                                        (long) row * experts,
                                        experts));
            }
        } finally {
            Reference.reachabilityFence(router);
            Reference.reachabilityFence(selection);
            Reference.reachabilityFence(bias);
        }
    }

    private static void sigmoidRouterRow(
            MemorySegment routerSeg,
            long routerBase,
            MemorySegment selSeg,
            long selBase,
            MemorySegment biasSeg,
            long biasBase,
            long rowOff,
            int experts) {
        for (int e = 0; e < experts; e++) {
            long off = (rowOff + e) * Float.BYTES;
            float p = Activations.sigmoid(Segments.readFloat(routerSeg, routerBase + off));
            Segments.writeFloat(routerSeg, routerBase + off, p);
            Segments.writeFloat(
                    selSeg,
                    selBase + off,
                    p + Segments.readFloat(biasSeg, biasBase + (long) e * Float.BYTES));
        }
    }

    @Override
    public MemoryView<?> logits(State state, int output) {
        MemoryView<?> result = state.exclusively(() -> projectLogits(state, output));
        Reference.reachabilityFence(this);
        return result;
    }

    private MemoryView<?> projectLogits(State state, int output) {
        if (output < 0 || output >= state.outputCount())
            throw new IllegalArgumentException(
                    "output " + output + " outside [0," + state.outputCount() + ")");
        int row = state.lastBatchSize() - state.outputCount() + output;
        Norms.rmsnormGgml(
                state.normed,
                0,
                state.residual,
                (long) row * configuration.embeddingLength,
                weights.outputNorm,
                configuration.embeddingLength,
                configuration.rmsNormEps);
        MatMul.gemv(weights.outputWeight, state.normed, state.logits);
        return state.logits;
    }

    public record Configuration(
            int embeddingLength,
            int numberOfLayers,
            int headCount,
            int keyValueHeadCount,
            int headSize,
            int vocabularySize,
            int maxContextLength,
            float rmsNormEps,
            int feedForwardLength,
            int denseLeadingLayers,
            int expertCount,
            int expertUsedCount,
            int expertFeedForwardLength,
            int sharedFeedForwardLength,
            float expertWeightsScale,
            int ropeDimensionCount,
            double ropeTheta)
            implements ContextConfiguration {
        int queryDim() {
            return headCount * headSize;
        }

        int kvDim() {
            return keyValueHeadCount * headSize;
        }
    }

    public record DenseWeights(
            MemoryView<MemorySegment> gate,
            MemoryView<MemorySegment> up,
            MemoryView<MemorySegment> down) {}

    public record MoeWeights(
            MemoryView<MemorySegment> router,
            MemoryView<MemorySegment> selectionBias,
            MemoryView<MemorySegment>[] expertGate,
            MemoryView<MemorySegment>[] expertUp,
            MemoryView<MemorySegment>[] expertDown,
            MemoryView<MemorySegment> sharedGate,
            MemoryView<MemorySegment> sharedUp,
            MemoryView<MemorySegment> sharedDown) {}

    public record LayerWeights(
            MemoryView<MemorySegment> attnNorm,
            MemoryView<MemorySegment> query,
            MemoryView<MemorySegment> key,
            MemoryView<MemorySegment> value,
            MemoryView<MemorySegment> attentionGate,
            MemoryView<MemorySegment> output,
            MemoryView<MemorySegment> ffnNorm,
            DenseWeights dense,
            MoeWeights moe) {}

    public record Weights(
            MemoryView<MemorySegment> tokenEmbedding,
            MemoryView<MemorySegment> outputNorm,
            MemoryView<MemorySegment> outputWeight,
            LayerWeights[] layers,
            RoPE.Schedule rope) {}

    public static final class State extends ContextState {
        final MemoryView<MemorySegment> residual, normed, branch, logits;
        final MemoryView<MemorySegment> query, attentionGate, attentionOut, ropeCos, ropeSin;
        final MemoryView<MemorySegment> denseHidden, denseHidden2;
        final MemoryView<MemorySegment> moeRouter, moeSelection, moeGather, moeDown;
        final MemoryView<MemorySegment> moeHidden, moeHidden2;
        final MemoryView<MemorySegment> sharedHidden, sharedHidden2;
        final MemoryView<MemorySegment> batchK, batchV;
        final FlashAttention.DecodeScratch decodeScratch =
                new FlashAttention.DecodeScratch(memoryArena());
        final MemoryView<MemorySegment>[] keyCache, valueCache;
        final int[] moeExpertCounts, moeRowTopE;
        final float[] moeRowTopP;
        final Moe.Routing moeRouting;

        @SuppressWarnings("unchecked")
        State(
                Configuration c,
                int contextCapacity,
                int batchCapacity,
                MemoryArena<MemorySegment> arena,
                boolean ownsArena) {
            super(contextCapacity, batchCapacity, arena, ownsArena);
            if (contextCapacity <= 0 || contextCapacity > c.maxContextLength)
                throw new IllegalArgumentException("invalid context capacity " + contextCapacity);
            MemoryArena<MemorySegment> a = memoryArena();
            int rows = batchCapacity(), dim = c.embeddingLength, kvDim = c.kvDim();
            residual = Views.allocateF32(a, rows, dim);
            normed = Views.allocateF32(a, rows, dim);
            branch = Views.allocateF32(a, rows, dim);
            logits = Views.allocateF32(a, 1, c.vocabularySize);
            query = Views.allocateF32(a, rows, c.queryDim());
            attentionGate = Views.allocateF32(a, rows, c.queryDim());
            attentionOut = Views.allocateF32(a, rows, c.queryDim());
            ropeCos = Views.allocateF32(a, rows, c.ropeDimensionCount / 2);
            ropeSin = Views.allocateF32(a, rows, c.ropeDimensionCount / 2);
            denseHidden = Views.allocateF32(a, rows, c.feedForwardLength);
            denseHidden2 = Views.allocateF32(a, rows, c.feedForwardLength);
            moeRouter = Views.allocateF32(a, rows, c.expertCount);
            moeSelection = Views.allocateF32(a, rows, c.expertCount);
            moeGather = Views.allocateF32(a, rows, dim);
            moeDown = Views.allocateF32(a, rows, dim);
            moeHidden = Views.allocateF32(a, rows, c.expertFeedForwardLength);
            moeHidden2 = Views.allocateF32(a, rows, c.expertFeedForwardLength);
            sharedHidden = Views.allocateF32(a, rows, c.sharedFeedForwardLength);
            sharedHidden2 = Views.allocateF32(a, rows, c.sharedFeedForwardLength);
            moeExpertCounts = new int[c.expertCount];
            moeRowTopE = new int[rows * c.expertUsedCount];
            moeRowTopP = new float[rows * c.expertUsedCount];
            moeRouting =
                    new Moe.Routing(moeRowTopE, moeRowTopP, moeExpertCounts, c.expertUsedCount);
            batchK = Views.allocateF32(a, rows, kvDim);
            batchV = Views.allocateF32(a, rows, kvDim);
            keyCache = new MemoryView[c.numberOfLayers];
            valueCache = new MemoryView[c.numberOfLayers];
            for (int layer = 0; layer < c.numberOfLayers; layer++) {
                keyCache[layer] = Views.allocateF16(a, contextCapacity, kvDim);
                valueCache[layer] = Views.allocateF16(a, contextCapacity, kvDim);
            }
        }

        @Override
        protected void clearHistory() {}

        private void advance(Batch batch) {
            advanceContext(batch.count(), batch.outputs());
        }
    }

    /**
     * Loads a MiniCPM5 MoE GGUF file, memory-mapping its weights into {@code arena} (the arena owns
     * the weights' lifetime). The tokenizer is built from the GGUF metadata.
     *
     * @throws IllegalArgumentException if the file is not a {@code minicpm5_moe} model
     */
    public static MiniCpm5Moe loadModel(Path path, Arena arena) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            return loadModel(channel, ModelLoader.readGguf(channel, path.toString()), arena, null);
        }
    }

    /**
     * As {@link #loadModel(Path, Arena)} over an already-parsed GGUF header, with a caller-supplied
     * {@code tokenizer}; {@code null} builds one from the GGUF metadata.
     */
    public static MiniCpm5Moe loadModel(
            FileChannel channel, GGUF gguf, Arena arena, Tokenizer tokenizer) throws IOException {
        String arch = gguf.getString("general.architecture");
        if (!ARCH.equals(arch))
            throw new IllegalArgumentException("unsupported architecture: " + arch);
        if (tokenizer == null)
            tokenizer = GGUFTokenizerLoader.createBuilderWithBuiltins().build().fromGGUF(gguf);
        Configuration c = loadConfiguration(gguf, tokenizer.vocabulary().size());
        Map<String, MemoryView<MemorySegment>> tensors =
                ModelLoader.loadTensors(channel, gguf, arena);
        return new MiniCpm5Moe(c, tokenizer, loadWeights(tensors, c));
    }

    static Configuration loadConfiguration(GGUF gguf, int vocabularySize) {
        String p = ARCH + ".";
        int dim = gguf.getValue(int.class, p + "embedding_length");
        int heads = gguf.getValue(int.class, p + "attention.head_count");
        int headSize = gguf.getValueOrDefault(int.class, p + "attention.key_length", dim / heads);
        int expertFfn = gguf.getValue(int.class, p + "expert_feed_forward_length");
        Configuration c =
                new Configuration(
                        dim,
                        gguf.getValue(int.class, p + "block_count"),
                        heads,
                        gguf.getValue(int.class, p + "attention.head_count_kv"),
                        headSize,
                        vocabularySize,
                        gguf.getValue(int.class, p + "context_length"),
                        gguf.getValue(float.class, p + "attention.layer_norm_rms_epsilon"),
                        gguf.getValue(int.class, p + "feed_forward_length"),
                        gguf.getValue(int.class, p + "leading_dense_block_count"),
                        gguf.getValue(int.class, p + "expert_count"),
                        gguf.getValue(int.class, p + "expert_used_count"),
                        expertFfn,
                        Math.multiplyExact(
                                expertFfn, gguf.getValue(int.class, p + "expert_shared_count")),
                        gguf.getValue(float.class, p + "expert_weights_scale"),
                        gguf.getValueOrDefault(int.class, p + "rope.dimension_count", headSize),
                        gguf.getValueOrDefault(float.class, p + "rope.freq_base", 10_000f));
        require(
                c.embeddingLength > 0
                        && c.vocabularySize > 0
                        && c.numberOfLayers > 0
                        && c.headCount > 0
                        && c.keyValueHeadCount > 0
                        && c.headCount % c.keyValueHeadCount == 0
                        && c.headSize > 0
                        && c.maxContextLength > 0
                        && c.rmsNormEps > 0f
                        && Float.isFinite(c.rmsNormEps),
                "invalid attention dimensions");
        require(
                gguf.getValueOrDefault(int.class, p + "attention.value_length", headSize)
                        == headSize,
                "different key/value head sizes are unsupported");
        require(
                c.ropeDimensionCount > 0
                        && (c.ropeDimensionCount & 1) == 0
                        && c.ropeDimensionCount <= c.headSize
                        && c.ropeTheta > 0
                        && Double.isFinite(c.ropeTheta),
                "invalid RoPE dimensions");
        require(
                !gguf.containsKey(p + "rope.scaling.type")
                        || "none".equals(gguf.getString(p + "rope.scaling.type")),
                "RoPE scaling is unsupported");
        require(
                c.denseLeadingLayers >= 0
                        && c.denseLeadingLayers <= c.numberOfLayers
                        && (c.denseLeadingLayers == 0 || c.feedForwardLength > 0)
                        && c.expertCount > 0
                        && c.expertUsedCount > 0
                        && c.expertUsedCount <= c.expertCount
                        && c.expertFeedForwardLength > 0
                        && c.sharedFeedForwardLength > 0,
                "invalid FFN or MoE metadata");
        // llama.cpp reads an absent or "none" (0) gating function as sigmoid
        int gating = gguf.getValueOrDefault(int.class, p + "expert_gating_func", SIGMOID_GATING);
        require(gating == 0 || gating == SIGMOID_GATING, "only sigmoid expert gating is supported");
        require(
                gguf.getValue(boolean.class, p + "expert_weights_norm"),
                "expert weights must be normalized");
        return c;
    }

    static Weights loadWeights(Map<String, MemoryView<MemorySegment>> tensors, Configuration c) {
        LayerWeights[] layers = new LayerWeights[c.numberOfLayers];
        for (int layer = 0; layer < layers.length; layer++) {
            String p = "blk." + layer + ".";
            boolean dense = layer < c.denseLeadingLayers;
            layers[layer] =
                    new LayerWeights(
                            ModelLoader.requireF32(tensors, p + "attn_norm.weight"),
                            ModelLoader.require(tensors, p + "attn_q.weight"),
                            ModelLoader.require(tensors, p + "attn_k.weight"),
                            ModelLoader.require(tensors, p + "attn_v.weight"),
                            ModelLoader.require(tensors, p + "attn_gate.weight"),
                            ModelLoader.require(tensors, p + "attn_output.weight"),
                            ModelLoader.requireF32(tensors, p + "ffn_norm.weight"),
                            dense
                                    ? new DenseWeights(
                                            ModelLoader.require(tensors, p + "ffn_gate.weight"),
                                            ModelLoader.require(tensors, p + "ffn_up.weight"),
                                            ModelLoader.require(tensors, p + "ffn_down.weight"))
                                    : null,
                            dense
                                    ? null
                                    : new MoeWeights(
                                            ModelLoader.require(tensors, p + "ffn_gate_inp.weight"),
                                            ModelLoader.requireF32(tensors, p + "exp_probs_b.bias"),
                                            experts(tensors, p + "ffn_gate_exps.weight", c),
                                            experts(tensors, p + "ffn_up_exps.weight", c),
                                            experts(tensors, p + "ffn_down_exps.weight", c),
                                            ModelLoader.require(
                                                    tensors, p + "ffn_gate_shexp.weight"),
                                            ModelLoader.require(tensors, p + "ffn_up_shexp.weight"),
                                            ModelLoader.require(
                                                    tensors, p + "ffn_down_shexp.weight")));
        }
        MemoryView<MemorySegment> embedding = ModelLoader.require(tensors, "token_embd.weight");
        return new Weights(
                embedding,
                ModelLoader.requireF32(tensors, "output_norm.weight"),
                ModelLoader.find(tensors, "output.weight").orElse(embedding),
                layers,
                RoPE.plain(c.ropeDimensionCount, c.ropeTheta));
    }

    private static MemoryView<MemorySegment>[] experts(
            Map<String, MemoryView<MemorySegment>> tensors, String name, Configuration c) {
        return Views.sliceLeadingAxis(ModelLoader.require(tensors, name), c.expertCount);
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException("MiniCPM5 MoE: " + message);
    }
}
