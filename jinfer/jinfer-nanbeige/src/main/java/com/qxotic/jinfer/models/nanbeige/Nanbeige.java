package com.qxotic.jinfer.models.nanbeige;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.ContextConfiguration;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Parallel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Activations;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.kernels.FlashAttention;
import com.qxotic.jinfer.kernels.MatMul;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.kernels.Norms;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.kernels.Trace;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.gguf.GGUFTokenizerLoader;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.nio.file.Path;
import java.util.Map;
import java.util.Optional;

/**
 * Nanbeige 4.x ({@code general.architecture = nanbeige}): a pre-norm grouped-query attention
 * decoder with interleaved RoPE, SwiGLU feed-forward blocks, and weight-sharing depth loops ({@code
 * num_loops} passes over {@code block_count} physical layers, with an optional inter-loop {@code
 * output_norm} between passes and distinct KV cache slots per logical layer).
 */
public final class Nanbeige
        implements LanguageModel<Nanbeige.Configuration, Nanbeige.Weights, Nanbeige.State> {
    static final String ARCHITECTURE = "nanbeige";

    private final Configuration configuration;
    private final Tokenizer tokenizer;
    private final Weights weights;

    Nanbeige(Configuration configuration, Tokenizer tokenizer, Weights weights) {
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
        return Optional.of(new NanbeigeCheckpointCodec(configuration));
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
            throw new IllegalArgumentException("invalid Nanbeige batch size " + rows);
        int start = state.position();
        if (start + rows > state.contextCapacity())
            throw new IllegalArgumentException(
                    "ingest of "
                            + rows
                            + " at "
                            + start
                            + " exceeds contextCapacity "
                            + state.contextCapacity());
        int[] tokens =
                switch (batch.input()) {
                    case Batch.Input.Tokens t -> t.ids();
                    case Batch.Input.Sequences ignored ->
                            throw new UnsupportedOperationException(
                                    "Nanbeige does not support packed sequences");
                    case Batch.Input.Embeddings ignored ->
                            throw new UnsupportedOperationException("Nanbeige is text-only");
                };
        for (int token : tokens)
            if (token < 0 || token >= configuration.vocabularySize)
                throw new IllegalArgumentException("token id outside the vocabulary: " + token);
        forward(state, tokens, start, rows, batch.outputs());
        state.advance(batch);
    }

    private void forward(State state, int[] tokens, int startPos, int rows, Batch.Outputs outputs) {
        Configuration c = configuration;
        int dim = c.embeddingLength;
        RoPE.fill(state.ropeCos, state.ropeSin, startPos, rows, c.ropeHalf(), weights.rope);
        Views.checkAlive(weights.tokenEmbedding, "tokenEmbedding");
        Convert.gatherToF32(weights.tokenEmbedding, tokens, 0, rows, state.residual, 0, dim);

        boolean deferLast = rows > 1 && outputs == Batch.Outputs.LAST && !Trace.ENABLED;
        int lastLayer = c.numberOfLayers() - 1;
        for (int loop = 0; loop < c.numLoops; loop++) {
            for (int phys = 0; phys < c.physicalLayers; phys++) {
                int layer = loop * c.physicalLayers + phys;
                if (deferLast && layer == lastLayer) {
                    writeKv(state, layer, phys, startPos, rows);
                } else {
                    attention(state, layer, phys, startPos, rows);
                    feedForward(state, phys, rows);
                    if (Trace.ENABLED)
                        Trace.sum("l_out-" + layer, state.residual, Math.multiplyExact(rows, dim));
                }
            }
            if (loop + 1 < c.numLoops && !c.skipLoopFinalNorm) {
                Norms.rmsnormRowsGgml(
                        state.residual,
                        state.residual,
                        weights.outputNorm,
                        rows,
                        dim,
                        c.rmsNormEps);
                if (Trace.ENABLED)
                    Trace.sum(
                            "loop_norm-" + ((loop + 1) * c.physicalLayers - 1),
                            state.residual,
                            Math.multiplyExact(rows, dim));
            }
        }
        state.lastLayerDeferred = deferLast;
    }

    private void commitKv(State state, int layer, int startPos, int rows) {
        int kvDim = configuration.kvDim();
        long cacheOffset = Math.multiplyExact((long) startPos, kvDim);
        Convert.f32ToF16Rows(state.batchK, state.keyCache[layer], cacheOffset, rows, kvDim);
        Convert.f32ToF16Rows(state.batchV, state.valueCache[layer], cacheOffset, rows, kvDim);
    }

    private void writeKv(State state, int layer, int phys, int startPos, int rows) {
        Configuration c = configuration;
        LayerWeights w = weights.layers[phys];
        int dim = c.embeddingLength, headSize = c.headSize;
        int kvHeads = c.numberOfKeyValueHeads, kvDim = c.kvDim(), ropeHalf = c.ropeHalf();
        Norms.rmsnormRowsGgml(state.normed, state.residual, w.attnNorm, rows, dim, c.rmsNormEps);
        MatMul.gemm(w.key, state.normed, state.batchK, rows);
        MatMul.gemm(w.value, state.normed, state.batchV, rows);
        Parallel.forLoop(
                rows,
                row -> {
                    for (int h = 0; h < kvHeads; h++) {
                        RoPE.applyInterleaved(
                                state.batchK,
                                (long) row * kvDim + (long) h * headSize,
                                row,
                                state.ropeCos,
                                state.ropeSin,
                                ropeHalf);
                    }
                });
        commitKv(state, layer, startPos, rows);
    }

    private void tailAt(State state, int row) {
        Configuration c = configuration;
        int lastLayer = c.numberOfLayers() - 1;
        LayerWeights w = weights.layers[c.physicalLayers - 1];
        int dim = c.embeddingLength, headSize = c.headSize;
        int heads = c.numberOfHeads, kvHeads = c.numberOfKeyValueHeads;
        int kvDim = c.kvDim(), kvMul = heads / kvHeads, ropeHalf = c.ropeHalf();
        int pos = state.position() - state.lastBatchSize() + row;

        Norms.rmsnormGgml(
                state.tailScratch,
                0,
                state.residual,
                (long) row * dim,
                w.attnNorm,
                dim,
                c.rmsNormEps);
        MatMul.gemv(w.query, state.tailScratch, state.query);
        for (int h = 0; h < heads; h++) {
            RoPE.applyInterleaved(
                    state.query, (long) h * headSize, row, state.ropeCos, state.ropeSin, ropeHalf);
        }
        FlashAttention.flashDecode(
                state.query,
                state.attentionOut,
                state.keyCache[lastLayer],
                state.valueCache[lastLayer],
                null,
                null,
                heads,
                pos,
                0,
                headSize,
                kvDim,
                kvMul,
                c.attentionScale,
                0,
                null,
                state.decodeScratch);
        MatMul.gemv(w.output, state.attentionOut, state.normed);
        Ops.addScaledInto(
                state.tailScratch, state.residual, (long) row * dim, state.normed, dim, 1f);
        Norms.rmsnormGgml(state.normed, 0, state.tailScratch, 0, w.ffnNorm, dim, c.rmsNormEps);
        MatMul.gemv(w.ffnGate, state.normed, state.hidden);
        MatMul.gemv(w.ffnUp, state.normed, state.hidden2);
        Activations.siluMultiply(state.hidden, 0, state.hidden2, 0, c.feedForwardLength);
        MatMul.gemv(w.ffnDown, state.hidden, state.normed);
        Ops.addInPlace(state.tailScratch, 0, state.normed, 0, dim);
    }

    private void attention(State state, int layer, int phys, int startPos, int rows) {
        Configuration c = configuration;
        LayerWeights w = weights.layers[phys];
        int dim = c.embeddingLength, headSize = c.headSize;
        int heads = c.numberOfHeads, kvHeads = c.numberOfKeyValueHeads;
        int queryDim = c.queryDim(), kvDim = c.kvDim(), kvMul = heads / kvHeads;
        int ropeHalf = c.ropeHalf();

        Norms.rmsnormRowsGgml(state.normed, state.residual, w.attnNorm, rows, dim, c.rmsNormEps);
        MatMul.gemm(w.query, state.normed, state.query, rows);
        MatMul.gemm(w.key, state.normed, state.batchK, rows);
        MatMul.gemm(w.value, state.normed, state.batchV, rows);
        Parallel.forLoop(
                rows,
                row -> {
                    for (int h = 0; h < heads; h++) {
                        RoPE.applyInterleaved(
                                state.query,
                                (long) row * queryDim + (long) h * headSize,
                                row,
                                state.ropeCos,
                                state.ropeSin,
                                ropeHalf);
                    }
                    for (int h = 0; h < kvHeads; h++) {
                        RoPE.applyInterleaved(
                                state.batchK,
                                (long) row * kvDim + (long) h * headSize,
                                row,
                                state.ropeCos,
                                state.ropeSin,
                                ropeHalf);
                    }
                });

        float scale = c.attentionScale;
        if (rows == 1)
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
        else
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

        commitKv(state, layer, startPos, rows);

        MatMul.gemm(w.output, state.attentionOut, state.normed, rows);
        Ops.addRows(state.residual, state.normed, rows, dim);
    }

    private void feedForward(State state, int phys, int rows) {
        Configuration c = configuration;
        LayerWeights w = weights.layers[phys];
        int dim = c.embeddingLength, ff = c.feedForwardLength;
        Norms.rmsnormRowsGgml(state.normed, state.residual, w.ffnNorm, rows, dim, c.rmsNormEps);
        MatMul.gemm(w.ffnGate, state.normed, state.hidden, rows);
        MatMul.gemm(w.ffnUp, state.normed, state.hidden2, rows);
        Activations.siluMultiplyRows(state.hidden, state.hidden2, rows, ff);
        MatMul.gemm(w.ffnDown, state.hidden, state.normed, rows);
        Ops.addRows(state.residual, state.normed, rows, dim);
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
        Views.checkAlive(weights.outputNorm, "outputNorm");
        int dim = configuration.embeddingLength;
        int row = state.lastBatchSize() - state.outputCount() + output;
        if (state.lastLayerDeferred) tailAt(state, row);
        Norms.rmsnormGgml(
                state.normed,
                0,
                state.lastLayerDeferred ? state.tailScratch : state.residual,
                state.lastLayerDeferred ? 0 : (long) row * dim,
                weights.outputNorm,
                dim,
                configuration.rmsNormEps);
        if (Trace.ENABLED) Trace.sum("result_norm", state.normed, dim);
        MatMul.gemv(weights.outputWeight, state.normed, state.logits);
        if (Trace.ENABLED) Trace.sum("result_output", state.logits, configuration.vocabularySize);
        return state.logits;
    }

    // === Configuration ===

    public record Configuration(
            int embeddingLength,
            int physicalLayers,
            int numLoops,
            boolean skipLoopFinalNorm,
            int numberOfHeads,
            int numberOfKeyValueHeads,
            int headSize,
            int feedForwardLength,
            int vocabularySize,
            int maxContextLength,
            float rmsNormEps,
            float attentionScale,
            double ropeTheta,
            int ropeDimensionCount)
            implements ContextConfiguration {

        public int numberOfLayers() {
            return Math.multiplyExact(physicalLayers, numLoops);
        }

        public int queryDim() {
            return numberOfHeads * headSize;
        }

        public int kvDim() {
            return numberOfKeyValueHeads * headSize;
        }

        public int ropeHalf() {
            return ropeDimensionCount / 2;
        }
    }

    // === Weights ===

    public record LayerWeights(
            MemoryView<MemorySegment> attnNorm,
            MemoryView<MemorySegment> query,
            MemoryView<MemorySegment> key,
            MemoryView<MemorySegment> value,
            MemoryView<MemorySegment> output,
            MemoryView<MemorySegment> ffnNorm,
            MemoryView<MemorySegment> ffnGate,
            MemoryView<MemorySegment> ffnUp,
            MemoryView<MemorySegment> ffnDown) {}

    public record Weights(
            MemoryView<MemorySegment> tokenEmbedding,
            MemoryView<MemorySegment> outputNorm,
            MemoryView<MemorySegment> outputWeight,
            LayerWeights[] layers,
            RoPE.Schedule rope) {}

    // === State ===

    public static final class State extends ContextState {
        final MemoryView<MemorySegment> residual, normed, logits, tailScratch;
        final MemoryView<MemorySegment> query, attentionOut, batchK, batchV;
        final MemoryView<MemorySegment> hidden, hidden2;
        final MemoryView<MemorySegment> ropeCos, ropeSin;
        final MemoryView<MemorySegment>[] keyCache, valueCache;
        final FlashAttention.DecodeScratch decodeScratch;
        boolean lastLayerDeferred;

        @SuppressWarnings("unchecked")
        State(
                Configuration c,
                int contextCapacity,
                int batchCapacity,
                MemoryArena<MemorySegment> arena,
                boolean ownsArena) {
            super(contextCapacity, batchCapacity, arena, ownsArena);
            if (contextCapacity <= 0 || contextCapacity > c.maxContextLength)
                throw new IllegalArgumentException(
                        "contextCapacity "
                                + contextCapacity
                                + " outside (0, "
                                + c.maxContextLength
                                + "], the model's maxContextLength");
            int rows = batchCapacity(), dim = c.embeddingLength, kvDim = c.kvDim();
            int layers = c.numberOfLayers();
            residual = Views.allocateF32(memoryArena(), rows, dim);
            normed = Views.allocateF32(memoryArena(), rows, dim);
            logits = Views.allocateF32(memoryArena(), 1, c.vocabularySize);
            tailScratch = Views.allocateF32(memoryArena(), 1, dim);
            query = Views.allocateF32(memoryArena(), rows, c.queryDim());
            attentionOut = Views.allocateF32(memoryArena(), rows, c.queryDim());
            batchK = Views.allocateF32(memoryArena(), rows, kvDim);
            batchV = Views.allocateF32(memoryArena(), rows, kvDim);
            hidden = Views.allocateF32(memoryArena(), rows, c.feedForwardLength);
            hidden2 = Views.allocateF32(memoryArena(), rows, c.feedForwardLength);
            ropeCos = Views.allocateF32(memoryArena(), rows, c.ropeHalf());
            ropeSin = Views.allocateF32(memoryArena(), rows, c.ropeHalf());
            decodeScratch = new FlashAttention.DecodeScratch(memoryArena());
            keyCache = new MemoryView[layers];
            valueCache = new MemoryView[layers];
            for (int layer = 0; layer < layers; layer++) {
                keyCache[layer] = Views.allocateF16(memoryArena(), contextCapacity, kvDim);
                valueCache[layer] = Views.allocateF16(memoryArena(), contextCapacity, kvDim);
            }
        }

        /** Pure attention carries nothing but KV; rows beyond the cursor are masked, not read. */
        @Override
        protected void clearHistory() {
            lastLayerDeferred = false;
        }

        private void advance(Batch batch) {
            advanceContext(batch.count(), batch.outputs());
        }
    }

    // === Loading ===

    public static Nanbeige loadModel(Path path, Arena arena) throws IOException {
        return loadModel(path, ModelLoader.readModelHeader(path), arena, null);
    }

    public static Nanbeige loadModel(Path path, GGUF gguf, Arena arena, Tokenizer tokenizer)
            throws IOException {
        String arch = gguf.getString("general.architecture");
        if (!ARCHITECTURE.equals(arch))
            throw new IllegalArgumentException("unsupported architecture: " + arch);
        if (tokenizer == null)
            tokenizer = GGUFTokenizerLoader.createBuilderWithBuiltins().build().fromGGUF(gguf);
        Configuration c = loadConfiguration(gguf, tokenizer.vocabulary().size());
        Map<String, MemoryView<MemorySegment>> tensors = ModelLoader.loadTensors(path, gguf, arena);
        return new Nanbeige(c, tokenizer, loadWeights(tensors, c));
    }

    static Configuration loadConfiguration(GGUF gguf, int vocabularySize) {
        String a = ARCHITECTURE + ".";
        int physicalLayers = gguf.getValue(int.class, a + "block_count");
        int numLoops = gguf.getValueOrDefault(int.class, a + "num_loops", 1);
        boolean skipLoopFinalNorm =
                gguf.getValueOrDefault(boolean.class, a + "skip_loop_final_norm", false);
        int dim = gguf.getValue(int.class, a + "embedding_length");
        int heads = gguf.getValue(int.class, a + "attention.head_count");
        int kvHeads = gguf.getValueOrDefault(int.class, a + "attention.head_count_kv", heads);
        String keyLengthKey = a + "attention.key_length";
        int headSize = gguf.getValueOrDefault(int.class, keyLengthKey, heads > 0 ? dim / heads : 0);
        int valueHeadSize =
                gguf.getValueOrDefault(int.class, a + "attention.value_length", headSize);
        int ff = gguf.getValue(int.class, a + "feed_forward_length");
        int context = gguf.getValue(int.class, a + "context_length");
        float rmsNormEps =
                gguf.getValueOrDefault(float.class, a + "attention.layer_norm_rms_epsilon", 1e-5f);
        float rawAttentionScale = gguf.getValueOrDefault(float.class, a + "attention.scale", 0f);
        double ropeTheta = gguf.getValueOrDefault(float.class, a + "rope.freq_base", 10_000f);
        int ropeDimensionCount =
                gguf.getValueOrDefault(int.class, a + "rope.dimension_count", headSize);

        require(
                physicalLayers > 0
                        && numLoops >= 1
                        && (long) physicalLayers * numLoops <= Integer.MAX_VALUE,
                "invalid layer or loop count");
        require(
                dim > 0
                        && ff > 0
                        && heads > 0
                        && kvHeads > 0
                        && heads % kvHeads == 0
                        && (gguf.containsKey(keyLengthKey) || dim % heads == 0)
                        && headSize > 0
                        && valueHeadSize == headSize
                        && vocabularySize > 0
                        && context > 0
                        && (long) heads * headSize <= Integer.MAX_VALUE
                        && (long) kvHeads * headSize <= Integer.MAX_VALUE,
                "invalid core dimensions");
        require(
                ropeDimensionCount > 0
                        && (ropeDimensionCount & 1) == 0
                        && ropeDimensionCount <= headSize,
                "invalid RoPE dimensions");
        require(
                rmsNormEps > 0f
                        && Float.isFinite(rmsNormEps)
                        && ropeTheta > 0d
                        && Double.isFinite(ropeTheta)
                        && (rawAttentionScale == 0f
                                || (rawAttentionScale > 0f && Float.isFinite(rawAttentionScale))),
                "invalid normalization, attention scale, or RoPE metadata");
        float attentionScale =
                rawAttentionScale != 0f ? rawAttentionScale : 1.0f / (float) Math.sqrt(headSize);
        String scaling = gguf.getValueOrDefault(String.class, a + "rope.scaling.type", "");
        require(
                scaling.isEmpty() || scaling.equals("none"),
                "unsupported RoPE scaling '" + scaling + "'");
        require(
                gguf.getValueOrDefault(int.class, a + "vocab_size", vocabularySize)
                        == vocabularySize,
                "tokenizer vocabulary does not match the model");
        require(
                gguf.getValueOrDefault(int.class, a + "expert_count", 0) == 0,
                "MoE checkpoints are not supported");

        return new Configuration(
                dim,
                physicalLayers,
                numLoops,
                skipLoopFinalNorm,
                heads,
                kvHeads,
                headSize,
                ff,
                vocabularySize,
                context,
                rmsNormEps,
                attentionScale,
                ropeTheta,
                ropeDimensionCount);
    }

    static Weights loadWeights(Map<String, MemoryView<MemorySegment>> tensors, Configuration c) {
        int dim = c.embeddingLength, queryDim = c.queryDim(), kvDim = c.kvDim();
        int ff = c.feedForwardLength;
        LayerWeights[] layers = new LayerWeights[c.physicalLayers];
        for (int i = 0; i < layers.length; i++) {
            String p = "blk." + i + ".";
            layers[i] =
                    new LayerWeights(
                            f32(tensors, p + "attn_norm.weight", dim),
                            weight(tensors, p + "attn_q.weight", queryDim, dim),
                            weight(tensors, p + "attn_k.weight", kvDim, dim),
                            weight(tensors, p + "attn_v.weight", kvDim, dim),
                            weight(tensors, p + "attn_output.weight", dim, queryDim),
                            f32(tensors, p + "ffn_norm.weight", dim),
                            weight(tensors, p + "ffn_gate.weight", ff, dim),
                            weight(tensors, p + "ffn_up.weight", ff, dim),
                            weight(tensors, p + "ffn_down.weight", dim, ff));
        }
        MemoryView<MemorySegment> embedding =
                weight(tensors, "token_embd.weight", c.vocabularySize, dim);
        MemoryView<MemorySegment> head =
                ModelLoader.find(tensors, "output.weight").orElse(embedding);
        requireShape(head, "output.weight", c.vocabularySize, dim);
        Optional<float[]> factors = ModelLoader.ropeFreqFactors(tensors);
        RoPE.Schedule rope =
                factors.isPresent()
                        ? RoPE.withFreqFactors(c.ropeDimensionCount, c.ropeTheta, factors.get())
                        : RoPE.plain(c.ropeDimensionCount, c.ropeTheta);
        return new Weights(embedding, f32(tensors, "output_norm.weight", dim), head, layers, rope);
    }

    private static MemoryView<MemorySegment> weight(
            Map<String, MemoryView<MemorySegment>> tensors, String name, int rows, int columns) {
        MemoryView<MemorySegment> value = ModelLoader.require(tensors, name);
        requireShape(value, name, rows, columns);
        return value;
    }

    private static void requireShape(MemoryView<MemorySegment> value, String name, long... shape) {
        Shape actual = value.dataType().logicalShape(value.shape());
        Shape expected = Shape.flat(shape);
        require(actual.equals(expected), name + " expected " + expected + " but was " + actual);
    }

    private static MemoryView<MemorySegment> f32(
            Map<String, MemoryView<MemorySegment>> tensors, String name, long... shape) {
        MemoryView<MemorySegment> value = ModelLoader.requireF32(tensors, name);
        requireShape(value, name, shape);
        return value;
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException("Nanbeige: " + message);
    }
}
