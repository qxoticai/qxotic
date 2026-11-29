package com.qxotic.jinfer.models.qwen35;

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
import com.qxotic.jinfer.kernels.Convolutions;
import com.qxotic.jinfer.kernels.FlashAttention;
import com.qxotic.jinfer.kernels.GatedDeltaNet;
import com.qxotic.jinfer.kernels.MatMul;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.kernels.Moe;
import com.qxotic.jinfer.kernels.Norms;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.kernels.Trace;
import com.qxotic.jinfer.llm.Generator.Constraints;
import com.qxotic.jinfer.llm.Generator.GenerationListener;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationAudit;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocator;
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
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Qwen3.5 hybrid gated-delta/full-attention models. Attach the Qwen3-VL vision tower with {@link
 * #withMedia} for multimodal input.
 */
public final class Qwen35
        implements LanguageModel<Qwen35.Configuration, Qwen35.Weights, Qwen35.State>,
                SpeculativeDecoding<Qwen35.State>,
                Multimodal {
    private final Configuration configuration;
    private final Tokenizer tokenizer;
    private final Weights weights;
    private final MediaProjector<Media.Image> vision;
    private final Hadamard hadamard; // null unless the checkpoint folds a rotation into its weights

    Qwen35(Configuration configuration, Tokenizer tokenizer, Weights weights) {
        this(configuration, tokenizer, weights, null, null);
    }

    private Qwen35(
            Configuration configuration,
            Tokenizer tokenizer,
            Weights weights,
            MediaProjector<Media.Image> vision,
            Hadamard hadamard) {
        this.configuration = configuration;
        this.tokenizer = tokenizer;
        this.weights = weights;
        this.vision = vision;
        this.hadamard = hadamard;
    }

    /** The width of a row: a token's embedding, a tower's output. */
    int width() {
        return configuration.embeddingLength;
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
    public <R extends Media> Optional<MediaProjector<R>> projector(Class<R> modality) {
        if (modality == Media.Image.class && vision != null)
            return Optional.of((MediaProjector<R>) vision);
        return Optional.empty();
    }

    /**
     * Returns a model sharing this backbone's weights with a validated vision sidecar attached.
     *
     * <p>the sidecar borrows {@code arena}, so callers close it once after the model - never
     * before, and never the sidecar separately.
     */
    public Qwen35 withMedia(Path mmprojPath, Arena arena) throws IOException {
        Objects.requireNonNull(mmprojPath, "mmprojPath");
        Objects.requireNonNull(arena, "arena");
        try (FileChannel channel = FileChannel.open(mmprojPath, StandardOpenOption.READ)) {
            GGUF gguf = ModelLoader.readGguf(channel, mmprojPath.toString());
            // this is the only check the backbone owns; the tower's own geometry
            // (projector type included) is validated inside Qwen35Vision.loadModel.
            int projected = gguf.getValueOrDefault(int.class, "clip.vision.projection_dim", 0);
            if (projected != configuration.embeddingLength)
                throw new IllegalArgumentException(
                        "'"
                                + mmprojPath.getFileName()
                                + "' projector width "
                                + projected
                                + " does not match model width "
                                + configuration.embeddingLength);
            Qwen35Vision tower =
                    Qwen35Vision.loadModel(
                            mmprojPath, gguf, ModelLoader.loadTensors(channel, gguf, arena));
            return new Qwen35(configuration, tokenizer, weights, tower, hadamard);
        }
    }

    @Override
    public Optional<CheckpointCodec<State>> checkpointCodec() {
        return Optional.of(new Qwen35CheckpointCodec(configuration));
    }

    @Override
    public State newState(
            int contextCapacity, int batchCapacity, MemoryArena<MemorySegment> arena) {
        return new State(
                configuration, contextCapacity, batchCapacity, arena, false, hadamard != null);
    }

    @Override
    public State newState(int contextCapacity, int batchCapacity) {
        return Arenas.createOwned(
                arena ->
                        new State(
                                configuration,
                                contextCapacity,
                                batchCapacity,
                                arena,
                                true,
                                hadamard != null));
    }

    @Override
    public void ingest(State state, Batch batch) {
        state.exclusively(() -> forward(state, batch));
        Reference.reachabilityFence(this);
    }

    private void forward(State state, Batch batch) {
        int rows = batch.count();
        if (rows <= 0) throw new IllegalArgumentException("Qwen3.5 token batch must not be empty");
        if (rows > state.batchCapacity())
            throw new IllegalArgumentException(
                    "batch " + rows + " exceeds batchCapacity " + state.batchCapacity());
        int start = state.position();
        if (start + rows > state.contextCapacity())
            throw new IllegalArgumentException(
                    "ingest of "
                            + rows
                            + " at position "
                            + start
                            + " exceeds contextCapacity "
                            + state.contextCapacity());
        requireWholePrompt(start);
        int[] tokens =
                switch (batch.input()) {
                    case Batch.Input.Tokens t -> t.ids();
                    case Batch.Input.Sequences ignored ->
                            throw new UnsupportedOperationException(
                                    "Qwen3.5 does not support packed sequences");
                    case Batch.Input.Embeddings e -> {
                        if (e.rows().shape().flatAt(1) != configuration.embeddingLength)
                            throw new IllegalArgumentException(
                                    "embedding width "
                                            + e.rows().shape().flatAt(1)
                                            + " != model width "
                                            + configuration.embeddingLength);
                        MemoryView<MemorySegment> rowsView =
                                Views.castToSegmentBacked(e.rows(), "embedding rows");
                        forwardMedia(state, rowsView, start, rows, e.positions());
                        state.advance(batch);
                        yield null;
                    }
                };
        if (tokens == null) return; // embedding batch already forwarded
        for (int token : tokens)
            if (token < 0 || token >= configuration.vocabularySize)
                throw new IllegalArgumentException(
                        "token id " + token + " outside [0," + configuration.vocabularySize + ")");
        forward(state, tokens, start, rows);
        state.advance(batch);
    }

    /** A two-way checkpoint reads a prompt as one batch into an empty state. */
    private void requireWholePrompt(int start) {
        if (!configuration.causalAttention && start != 0)
            throw new IllegalStateException(
                    "this checkpoint reads a prompt both ways, so a prompt is one batch into an"
                            + " empty state: reset the state, and open a batch capacity that holds"
                            + " the whole prompt");
    }

    /** A tower's {@code count} rows at row {@code at} of a prompt, and where they sit. */
    record Placed(int at, MemoryView<MemorySegment> rows, int count, Batch.Positions positions) {}

    /**
     * A decision checkpoint's whole prompt in one batch, into an emptied state: {@code tokens}, the
     * rows of each of {@code media} taking the place of the token rows at its position, whose ids
     * are not read. Positions run through the prompt as the chat path lays them out ({@link
     * #promptPositions}).
     */
    void ingestPrompt(State state, int[] tokens, List<Placed> media) {
        if (configuration.causalAttention)
            throw new IllegalStateException("a causal checkpoint reads in turns");
        int rows = tokens.length;
        state.exclusively(
                () -> {
                    state.reset();
                    if (rows <= 0 || rows > state.batchCapacity())
                        throw new IllegalArgumentException(
                                "a prompt of "
                                        + rows
                                        + " rows, the state holds "
                                        + state.batchCapacity());
                    for (int token : tokens)
                        if (token < 0 || token >= configuration.vocabularySize)
                            throw new IllegalArgumentException("token id " + token);
                    fillMediaRope(state, promptPositions(rows, media), 0, rows);

                    int dim = configuration.embeddingLength;
                    Views.checkAlive(weights.tokenEmbedding, "tokenEmbedding");
                    Convert.gatherToF32(
                            weights.tokenEmbedding, tokens, 0, rows, state.residual, 0, dim);
                    restore(weights.tokenEmbedding, state.residual, rows);
                    for (Placed placed : media)
                        Convert.copyF32(
                                placed.rows(),
                                0,
                                state.residual,
                                (long) placed.at() * dim,
                                (long) placed.count() * dim);
                    for (int layer = 0; layer < configuration.numberOfLayers; layer++)
                        decoderBlock(state, layer, 0, rows);
                    state.advance(Batch.score(tokens));
                });
        Reference.reachabilityFence(this);
    }

    /**
     * Every row's 3D position in a prompt of {@code rows}: a text row the next position on all
     * three axes, a picture's rows its tower's coordinates from where it starts, the text after it
     * from there plus the picture's extent.
     */
    private static Batch.Positions promptPositions(int rows, List<Placed> media) {
        int[] at = new int[rows * 3];
        int row = 0, cursor = 0;
        for (Placed placed : media) {
            if (placed.at() < row || placed.at() + placed.count() > rows)
                throw new IllegalArgumentException("media rows out of order");
            for (; row < placed.at(); row++, cursor++)
                at[row * 3] = at[row * 3 + 1] = at[row * 3 + 2] = cursor;
            for (int j = 0; j < placed.count(); j++, row++)
                for (int d = 0; d < 3; d++)
                    at[row * 3 + d] = cursor + placed.positions().value(j, d);
            cursor += placed.positions().advance();
        }
        for (; row < rows; row++, cursor++)
            at[row * 3] = at[row * 3 + 1] = at[row * 3 + 2] = cursor;
        return new Batch.Positions(3, at, cursor);
    }

    /**
     * The logits of {@code tokens} alone at row {@code row} of the last batch, into {@code out}:
     * the head's rows for those tokens against the row, not the whole vocabulary's. What a decision
     * reads, a handful of answer codes.
     */
    void logits(State state, int row, int[] tokens, float[] out) {
        state.exclusively(
                () -> {
                    int dim = configuration.embeddingLength;
                    Norms.rmsnorm(
                            state.normed,
                            0,
                            state.residual,
                            (long) row * dim,
                            weights.outputNorm,
                            dim,
                            configuration.rmsNormEps);
                    MemoryView<MemorySegment> x =
                            headInput(state, weights.outputWeight, state.normed, 1);
                    // the head's rows, dequantized into the branch scratch: [b, dim], free here
                    MemoryView<MemorySegment> scratch = state.branch;
                    int chunk =
                            Math.toIntExact(Math.min(tokens.length, scratch.logicalSize() / dim));
                    for (int from = 0; from < tokens.length; from += chunk) {
                        int n = Math.min(chunk, tokens.length - from);
                        Convert.gatherToF32(weights.outputWeight, tokens, from, n, scratch, 0, dim);
                        for (int i = 0; i < n; i++)
                            out[from + i] = Ops.dot(scratch, (long) i * dim, x, 0, dim);
                    }
                });
        Reference.reachabilityFence(this);
    }

    /**
     * Projected media rows: each row is its own embedding, for the decoder and the MTP block alike.
     */
    private void forwardMedia(
            State state,
            MemoryView<MemorySegment> rowsView,
            int startPos,
            int rows,
            Batch.Positions positions) {
        Configuration c = configuration;
        if (positions == null)
            RoPE.fill(
                    state.ropeCos,
                    state.ropeSin,
                    Math.addExact(startPos, state.ropeDelta),
                    rows,
                    weights.ropeHalf,
                    weights.rope);
        else fillMediaRope(state, positions, startPos, rows);
        Convert.copyF32(rowsView, 0, state.residual, 0, (long) rows * c.embeddingLength);
        if (c.hasMtp()) mtpInputs(state, state.residual, rows);
        for (int layer = 0; layer < c.numberOfLayers; layer++)
            decoderBlock(state, layer, startPos, rows);
        if (c.hasMtp()) synchronizeMtp(state, startPos, rows);
        if (positions != null)
            state.ropeDelta =
                    Math.addExact(state.ropeDelta, Math.subtractExact(positions.advance(), rows));
    }

    private void forward(State state, int[] tokens, int startPos, int rows) {
        Configuration c = configuration;
        RoPE.fill(
                state.ropeCos,
                state.ropeSin,
                Math.addExact(startPos, state.ropeDelta),
                rows,
                weights.ropeHalf,
                weights.rope);
        Views.checkAlive(weights.tokenEmbedding, "tokenEmbedding");
        Convert.gatherToF32(
                weights.tokenEmbedding, tokens, 0, rows, state.residual, 0, c.embeddingLength);
        restore(weights.tokenEmbedding, state.residual, rows);
        if (c.hasMtp()) {
            Convert.gatherToF32(
                    weights.nextn.tokenEmbedding,
                    tokens,
                    0,
                    rows,
                    state.normed,
                    0,
                    c.embeddingLength);
            restore(weights.nextn.tokenEmbedding, state.normed, rows);
            mtpInputs(state, state.normed, rows);
        }
        for (int layer = 0; layer < c.numberOfLayers; layer++)
            decoderBlock(state, layer, startPos, rows);
        if (c.hasMtp()) synchronizeMtp(state, startPos, rows);
    }

    private void fillMediaRope(State state, Batch.Positions positions, int startPos, int rows) {
        Configuration c = configuration;
        if (positions.dimensions() != 3)
            throw new IllegalArgumentException(
                    "Qwen3.5 media positions require temporal, height, and width coordinates");
        int lanes = weights.ropeHalf;
        int[] section = c.ropeDimensionSections;
        float[][] angles = state.mediaRopeAngles;
        int base = Math.addExact(startPos, state.ropeDelta);
        for (int row = 0; row < rows; row++) {
            for (int d = 0; d < 3; d++)
                weights.rope.angles(Math.addExact(base, positions.value(row, d)), angles[d]);
            for (int lane = 0; lane < lanes; lane++) {
                int d =
                        lane % 3 == 1 && lane < section[1] * 3
                                ? 1
                                : lane % 3 == 2 && lane < section[2] * 3 ? 2 : 0;
                long offset = ((long) row * lanes + lane) * Float.BYTES;
                Segments.writeFloat(
                        state.ropeCos.memory().base(),
                        state.ropeCos.byteOffset() + offset,
                        (float) Math.cos(angles[d][lane]));
                Segments.writeFloat(
                        state.ropeSin.memory().base(),
                        state.ropeSin.byteOffset() + offset,
                        (float) Math.sin(angles[d][lane]));
            }
        }
    }

    private void decoderBlock(State state, int layer, int startPos, int rows) {
        Configuration c = configuration;
        Norms.rmsnormRows(
                state.normed,
                state.residual,
                weights.attnNorm[layer],
                rows,
                c.embeddingLength,
                c.rmsNormEps);
        if (c.isFullAttention[layer]) attention(state, layer, startPos, rows);
        else delta(state, layer, rows);
        Ops.addRows(state.residual, state.branch, rows, c.embeddingLength);
        Norms.rmsnormRows(
                state.normed,
                state.residual,
                weights.postAttentionNorm[layer],
                rows,
                c.embeddingLength,
                c.rmsNormEps);
        if (c.isMoE()) moe(state, layer, rows);
        else denseFfn(state, layer, rows);
        Ops.addRows(state.residual, state.branch, rows, c.embeddingLength);
        if (Trace.ENABLED) Trace.sum("l_out-" + layer, state.residual, rows * c.embeddingLength);
    }

    /**
     * The embedding half of every MTP row, normed into {@link State#mtpConcat}. Runs before the
     * decoder blocks: they reuse the scratch the embeddings sit in, and nothing else touches the
     * concat buffer.
     */
    private void mtpInputs(State state, MemoryView<MemorySegment> embeddings, int rows) {
        Configuration c = configuration;
        int dim = c.embeddingLength;
        for (int row = 0; row < rows; row++)
            Norms.rmsnorm(
                    state.mtpConcat,
                    (long) row * 2 * dim,
                    embeddings,
                    (long) row * dim,
                    weights.nextn.embeddingNorm,
                    dim,
                    c.rmsNormEps);
    }

    /**
     * After the decoder blocks: the target hidden of every row (what {@link #logits} projects), the
     * hidden half of every MTP row, and the MTP block's own KV for the batch, so its prefix stays
     * aligned with every committed row, token or media.
     */
    private void synchronizeMtp(State state, int startPos, int rows) {
        Configuration c = configuration;
        NextNWeights nextn = weights.nextn;
        int dim = c.embeddingLength;
        Norms.rmsnormRows(
                state.targetHidden, state.residual, weights.outputNorm, rows, dim, c.rmsNormEps);
        for (int row = 0; row < rows; row++) {
            MemoryView<MemorySegment> hidden = row == 0 ? state.pendingHidden : state.targetHidden;
            long hiddenOffset = row == 0 ? 0 : (long) (row - 1) * dim;
            Norms.rmsnorm(
                    state.mtpConcat,
                    (long) row * 2 * dim + dim,
                    hidden,
                    hiddenOffset,
                    nextn.hiddenNorm,
                    dim,
                    c.rmsNormEps);
        }
        Convert.copyF32(state.targetHidden, (long) (rows - 1) * dim, state.pendingHidden, 0, dim);
        MatMul.gemm(nextn.inputProjection, state.mtpConcat, state.residual, rows);
        decoderBlock(state, c.mtpLayer(), startPos, rows);
    }

    /** Fills {@code candidates[1..depth]} from the exact target seed in {@code candidates[0]}. */
    void draft(State state, int depth, int[] candidates) {
        MemoryView<MemorySegment> hidden = state.pendingHidden;
        int token = candidates[0];
        int position = state.position();
        for (int i = 1; i <= depth; i++) {
            int cachePosition = position + i - 1;
            draftOne(
                    state,
                    token,
                    hidden,
                    cachePosition,
                    Math.addExact(cachePosition, state.ropeDelta));
            token = Ops.argmax(state.logits, 0, configuration.vocabularySize);
            candidates[i] = token;
            hidden = state.normed;
        }
    }

    private void draftOne(
            State state,
            int token,
            MemoryView<MemorySegment> hidden,
            int cachePosition,
            int ropePosition) {
        Configuration c = configuration;
        NextNWeights nextn = weights.nextn;
        int dim = c.embeddingLength;
        RoPE.fill(state.ropeCos, state.ropeSin, ropePosition, 1, weights.ropeHalf, weights.rope);
        Norms.rmsnorm(state.mtpConcat, dim, hidden, 0, nextn.hiddenNorm, dim, c.rmsNormEps);
        Convert.copyToF32(nextn.tokenEmbedding, (long) token * dim, state.normed, 0, dim);
        restore(nextn.tokenEmbedding, state.normed, 1);
        Norms.rmsnorm(state.mtpConcat, 0, state.normed, 0, nextn.embeddingNorm, dim, c.rmsNormEps);
        MatMul.gemv(nextn.inputProjection, state.mtpConcat, state.residual);
        decoderBlock(state, c.mtpLayer(), cachePosition, 1);
        Norms.rmsnorm(state.normed, 0, state.residual, 0, nextn.outputNorm, dim, c.rmsNormEps);
        MatMul.gemv(
                nextn.outputWeight,
                headInput(state, nextn.outputWeight, state.normed, 1),
                state.logits);
    }

    /**
     * The input {@code head} reads: {@code x} itself, or its rotation when {@code head} is the
     * folded checkpoint's output head (an MTP block's own head is not folded).
     */
    private MemoryView<MemorySegment> headInput(
            State s, MemoryView<MemorySegment> head, MemoryView<MemorySegment> x, int rows) {
        return hadamard != null && head == weights.outputWeight
                ? hadamard.forward(x, s.rotated, rows, configuration.embeddingLength)
                : x;
    }

    /** The input a projection of {@code layer} reads: {@code x} itself, or its rotation. */
    private MemoryView<MemorySegment> folded(
            State s, int layer, MemoryView<MemorySegment> x, int rows, int width) {
        return isFolded(layer) ? hadamard.forward(x, s.rotated, rows, width) : x;
    }

    /** Whether {@code layer}'s projections are folded: an MTP block's own weights never are. */
    private boolean isFolded(int layer) {
        return hadamard != null && layer < configuration.numberOfLayers;
    }

    /**
     * Rows just looked up in {@code table}, back to the model's basis in place: a folded
     * checkpoint's token embedding stores them rotated, an MTP block's own table does not.
     */
    private void restore(
            MemoryView<MemorySegment> table, MemoryView<MemorySegment> rows, int count) {
        if (hadamard != null && table == weights.tokenEmbedding)
            hadamard.inverse(rows, count, configuration.embeddingLength);
    }

    private void attention(State s, int layer, int startPos, int rows) {
        Configuration c = configuration;
        int dim = c.embeddingLength, qDim = c.queryDim(), kvDim = c.kvDim();
        MemoryView<MemorySegment> x = folded(s, layer, s.normed, rows, dim);
        MatMul.gemm(weights.attnQ[layer], x, s.packedQ, rows);
        MatMul.gemm(weights.attnK[layer], x, s.k, rows);
        MatMul.gemm(weights.attnV[layer], x, s.v, rows);
        GatedDeltaNet.unpackAttentionQGate(
                s.packedQ, s.q, s.attentionGate, rows, c.numberOfHeads, c.headSize);
        Parallel.forLoop(
                rows,
                row -> {
                    for (int h = 0; h < c.numberOfHeads; h++) {
                        long off = (long) row * qDim + (long) h * c.headSize;
                        Norms.rmsnorm(
                                s.q,
                                off,
                                s.q,
                                off,
                                weights.attnQNorm[layer],
                                c.headSize,
                                c.rmsNormEps);
                        if (weights.rope != null)
                            RoPE.applyNeox(s.q, off, row, s.ropeCos, s.ropeSin, weights.ropeHalf);
                    }
                    for (int h = 0; h < c.numberOfKeyValueHeads; h++) {
                        long off = (long) row * kvDim + (long) h * c.headSize;
                        Norms.rmsnorm(
                                s.k,
                                off,
                                s.k,
                                off,
                                weights.attnKNorm[layer],
                                c.headSize,
                                c.rmsNormEps);
                        if (weights.rope != null)
                            RoPE.applyNeox(s.k, off, row, s.ropeCos, s.ropeSin, weights.ropeHalf);
                    }
                });
        long cacheOffset = (long) startPos * kvDim;
        Convert.f32ToF16Rows(s.k, s.keyCache[layer], cacheOffset, rows, kvDim);
        Convert.f32ToF16Rows(s.v, s.valueCache[layer], cacheOffset, rows, kvDim);
        if (!configuration
                .causalAttention) // the prompt is the whole batch, from row 0 of the cache
        FlashAttention.bidirectionalPrefill(
                    s.q,
                    s.attentionOut,
                    s.keyCache[layer],
                    s.valueCache[layer],
                    c.numberOfHeads,
                    rows,
                    c.headSize,
                    kvDim,
                    qDim,
                    c.numberOfHeads / c.numberOfKeyValueHeads,
                    1.0f / (float) Math.sqrt(c.headSize));
        else if (rows == 1)
            FlashAttention.flashDecode(
                    s.q,
                    s.attentionOut,
                    s.keyCache[layer],
                    s.valueCache[layer],
                    null,
                    null,
                    c.numberOfHeads,
                    startPos,
                    0,
                    c.headSize,
                    kvDim,
                    c.numberOfHeads / c.numberOfKeyValueHeads,
                    1.0f / (float) Math.sqrt(c.headSize),
                    0,
                    null,
                    s.decodeScratch);
        else
            FlashAttention.causalPrefill(
                    s.q,
                    s.attentionOut,
                    s.keyCache[layer],
                    s.valueCache[layer],
                    c.numberOfHeads,
                    startPos,
                    rows,
                    c.headSize,
                    kvDim,
                    qDim,
                    c.numberOfHeads / c.numberOfKeyValueHeads);
        GatedDeltaNet.sigmoidMultiply(s.attentionOut, s.attentionGate, rows, qDim);
        MatMul.gemm(
                weights.attnOutput[layer],
                folded(s, layer, s.attentionOut, rows, qDim),
                s.branch,
                rows);
    }

    private void delta(State s, int layer, int rows) {
        Configuration c = configuration;
        int dim = c.embeddingLength, inner = c.ssmInnerSize, heads = c.ssmTimeStepRank;
        int headDim = c.headVDim(), channels = c.convChannels();
        MemoryView<MemorySegment> x = folded(s, layer, s.normed, rows, dim);
        MatMul.gemm(weights.attnQkv[layer], x, s.ssmQkv, rows);
        MatMul.gemm(weights.attnGate[layer], x, s.z, rows);
        MatMul.gemm(weights.ssmAlpha[layer], s.normed, s.alpha, rows);
        MatMul.gemm(weights.ssmBeta[layer], s.normed, s.betaProjection, rows);
        Convolutions.causalDepthwiseSilu(
                s.ssmQkv,
                weights.ssmConv1d[layer],
                s.convState[layer],
                s.convOut,
                rows,
                channels,
                c.ssmConvKernel);
        GatedDeltaNet.prepareQkv(
                s.convOut,
                s.qGroup,
                s.kGroup,
                s.ssmQ,
                s.ssmK,
                s.ssmV,
                rows,
                channels,
                c.ssmGroupCount,
                heads,
                headDim,
                c.rmsNormEps);
        GatedDeltaNet.gates(
                s.alpha,
                s.betaProjection,
                weights.ssmDtBias[layer],
                weights.ssmA[layer],
                s.ssmGate,
                s.ssmBeta,
                rows,
                heads);
        GatedDeltaNet.scan(
                s.ssmQ,
                s.ssmK,
                s.ssmV,
                s.ssmGate,
                s.ssmBeta,
                s.recurrentState[layer],
                s.ssmOutput,
                s.ssmSk,
                s.ssmDelta,
                rows,
                heads,
                headDim);
        GatedDeltaNet.postNorm(
                s.ssmOutput,
                s.z,
                weights.ssmNorm[layer],
                s.ssmTmp,
                rows,
                heads,
                headDim,
                c.rmsNormEps);
        MemoryView<MemorySegment> out =
                isFolded(layer)
                        ? hadamard.forwardDeltaOut(s.ssmTmp, s.rotated, rows, inner)
                        : s.ssmTmp;
        MatMul.gemm(weights.ssmOut[layer], out, s.branch, rows);
    }

    private void denseFfn(State s, int layer, int rows) {
        Configuration c = configuration;
        MemoryView<MemorySegment> x = folded(s, layer, s.normed, rows, c.embeddingLength);
        MatMul.gemm(weights.ffnGate[layer], x, s.hidden, rows);
        MatMul.gemm(weights.ffnUp[layer], x, s.hidden2, rows);
        Activations.siluMultiplyRows(s.hidden, s.hidden2, rows, c.hiddenDim);
        MatMul.gemm(
                weights.ffnDown[layer],
                folded(s, layer, s.hidden, rows, c.hiddenDim),
                s.branch,
                rows);
    }

    private void moe(State s, int layer, int rows) {
        Configuration c = configuration;
        int dim = c.embeddingLength, experts = c.expertCount;
        int topK = c.expertUsedCount, expertFfn = c.expertFeedForwardLength;
        MatMul.gemm(weights.moeRouter[layer], s.normed, s.moeRouter, rows);
        Moe.softmaxSelectTopK(
                s.moeRouter, rows, experts, topK, s.moeRowTopE, s.moeRowTopP, s.moeExpertCounts);
        Moe.Routing routing = s.moeRouting;
        Moe.dispatch(
                routing,
                rows,
                dim,
                s.normed,
                s.moeGather,
                s.moeDown,
                s.branch,
                null,
                (expert, n, gather, out) -> {
                    MatMul.gemm(weights.moeExpertGate[layer][expert], gather, s.moeHidden, n);
                    MatMul.gemm(weights.moeExpertUp[layer][expert], gather, s.moeHidden2, n);
                    Activations.siluMultiplyRows(s.moeHidden, s.moeHidden2, n, expertFfn);
                    MatMul.gemm(weights.moeExpertDown[layer][expert], s.moeHidden, out, n);
                });
        if (c.expertSharedFeedForwardLength > 0 && weights.moeSharedGate[layer] != null) {
            int shared = c.expertSharedFeedForwardLength;
            MatMul.gemm(weights.moeSharedGate[layer], s.normed, s.sharedGate, rows);
            MatMul.gemm(weights.moeSharedUp[layer], s.normed, s.sharedUp, rows);
            Activations.siluMultiplyRows(s.sharedGate, s.sharedUp, rows, shared);
            MatMul.gemm(weights.moeSharedDown[layer], s.sharedGate, s.sharedOut, rows);
            if (weights.moeSharedInputGate[layer] == null) {
                Ops.addRows(s.branch, s.sharedOut, rows, dim);
            } else {
                MatMul.gemm(weights.moeSharedInputGate[layer], s.normed, s.sharedScale, rows);
                // sigmoid scalars read on the OWNING thread (checked access; a confined arena
                // would reject reads from forLoop workers), the saxpy rows stay parallel
                for (int row = 0; row < rows; row++)
                    s.sharedScales[row] =
                            Activations.sigmoid(Views.getFloat(s.sharedScale, row, "sharedScale"));
                Parallel.forLoop(
                        rows,
                        row ->
                                Ops.saxpyInPlace(
                                        s.branch,
                                        (long) row * dim,
                                        s.sharedOut,
                                        (long) row * dim,
                                        dim,
                                        s.sharedScales[row]));
            }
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
        int dim = configuration.embeddingLength;
        int row = state.lastBatchSize() - state.outputCount() + output;
        if (configuration.hasMtp()) {
            Convert.copyF32(state.targetHidden, (long) row * dim, state.normed, 0, dim);
        } else {
            Norms.rmsnorm(
                    state.normed,
                    0,
                    state.residual,
                    (long) row * dim,
                    weights.outputNorm,
                    dim,
                    configuration.rmsNormEps);
        }
        MatMul.gemv(
                weights.outputWeight,
                headInput(state, weights.outputWeight, state.normed, 1),
                state.logits);
        return state.logits;
    }

    void logitsAll(State state, MemoryView<MemorySegment> destination) {
        int dim = configuration.embeddingLength;
        int rows = state.outputCount();
        int first = state.lastBatchSize() - rows;
        if (configuration.hasMtp()) {
            Convert.copyF32(state.targetHidden, (long) first * dim, state.normed, 0, rows * dim);
        } else {
            for (int row = 0; row < rows; row++)
                Norms.rmsnorm(
                        state.normed,
                        (long) row * dim,
                        state.residual,
                        (long) (first + row) * dim,
                        weights.outputNorm,
                        dim,
                        configuration.rmsNormEps);
        }
        MatMul.gemm(
                weights.outputWeight,
                headInput(state, weights.outputWeight, state.normed, rows),
                destination,
                rows);
        Reference.reachabilityFence(state);
    }

    @Override
    public boolean speculationReady() {
        return weights.nextn != null;
    }

    @Override
    public SpeculationResult speculate(
            State state,
            Sampler sampler,
            Constraints constraints,
            int depth,
            GenerationListener listener,
            SpeculationAudit audit) {
        long timeoutNanos = constraints.timeout().isZero() ? 0 : constraints.timeout().toNanos();
        return state.exclusively(
                () -> {
                    int remaining = state.contextCapacity() - state.position();
                    int budget =
                            constraints.maxOutputTokens() == Constraints.UNLIMITED
                                    ? remaining
                                    : Math.min(constraints.maxOutputTokens(), remaining);
                    return Qwen35Speculative.generate(
                            this,
                            state,
                            budget,
                            timeoutNanos,
                            constraints.stopTokens(),
                            depth,
                            sampler,
                            listener,
                            audit);
                });
    }

    /**
     * @param causalAttention whether each row of a full-attention layer sees only itself and the
     *     rows before it, as in every chat model ({@code true}, the default when the GGUF has no
     *     {@code qwen35.attention.causal}). {@code false} for decision checkpoints trained to read
     *     a whole prompt at once (vLLM's d3): every row sees every row of the prompt, which is then
     *     one batch. The Gated DeltaNet layers are causal either way.
     */
    public record Configuration(
            int embeddingLength,
            int numberOfLayers,
            int nextnPredictLayers,
            int numberOfHeads,
            int numberOfKeyValueHeads,
            int headSize,
            int vocabularySize,
            int maxContextLength,
            float rmsNormEps,
            float ropeTheta,
            int ropeDimensionCount,
            int[] ropeDimensionSections,
            int hiddenDim,
            boolean[] isFullAttention,
            int ssmInnerSize,
            int ssmGroupCount,
            int ssmTimeStepRank,
            int ssmStateSize,
            int ssmConvKernel,
            int expertCount,
            int expertUsedCount,
            int expertFeedForwardLength,
            int expertSharedFeedForwardLength,
            boolean causalAttention)
            implements ContextConfiguration {

        int queryDim() {
            return numberOfHeads * headSize;
        }

        int kvDim() {
            return numberOfKeyValueHeads * headSize;
        }

        int headVDim() {
            return ssmInnerSize / ssmTimeStepRank;
        }

        int convChannels() {
            return ssmInnerSize + 2 * ssmGroupCount * ssmStateSize;
        }

        boolean isMoE() {
            return expertCount > 0;
        }

        int storedLayers() {
            return numberOfLayers + nextnPredictLayers;
        }

        boolean hasMtp() {
            return nextnPredictLayers == 1;
        }

        int mtpLayer() {
            if (!hasMtp()) throw new IllegalStateException("Qwen3.5 model has no MTP layer");
            return numberOfLayers;
        }
    }

    public record NextNWeights(
            MemoryView<MemorySegment> tokenEmbedding,
            MemoryView<MemorySegment> embeddingNorm,
            MemoryView<MemorySegment> hiddenNorm,
            MemoryView<MemorySegment> inputProjection,
            MemoryView<MemorySegment> outputNorm,
            MemoryView<MemorySegment> outputWeight) {}

    public record Weights(
            MemoryView<MemorySegment> tokenEmbedding,
            MemoryView<MemorySegment> outputNorm,
            MemoryView<MemorySegment> outputWeight,
            MemoryView<MemorySegment>[] attnNorm,
            MemoryView<MemorySegment>[] postAttentionNorm,
            MemoryView<MemorySegment>[] attnQ,
            MemoryView<MemorySegment>[] attnK,
            MemoryView<MemorySegment>[] attnV,
            MemoryView<MemorySegment>[] attnOutput,
            MemoryView<MemorySegment>[] attnQNorm,
            MemoryView<MemorySegment>[] attnKNorm,
            MemoryView<MemorySegment>[] attnQkv,
            MemoryView<MemorySegment>[] attnGate,
            MemoryView<MemorySegment>[] ssmAlpha,
            MemoryView<MemorySegment>[] ssmBeta,
            MemoryView<MemorySegment>[] ssmOut,
            MemoryView<MemorySegment>[] ssmConv1d,
            MemoryView<MemorySegment>[] ssmA,
            MemoryView<MemorySegment>[] ssmDtBias,
            MemoryView<MemorySegment>[] ssmNorm,
            MemoryView<MemorySegment>[] ffnGate,
            MemoryView<MemorySegment>[] ffnUp,
            MemoryView<MemorySegment>[] ffnDown,
            MemoryView<MemorySegment>[] moeRouter,
            MemoryView<MemorySegment>[][] moeExpertGate,
            MemoryView<MemorySegment>[][] moeExpertUp,
            MemoryView<MemorySegment>[][] moeExpertDown,
            MemoryView<MemorySegment>[] moeSharedGate,
            MemoryView<MemorySegment>[] moeSharedUp,
            MemoryView<MemorySegment>[] moeSharedDown,
            MemoryView<MemorySegment>[] moeSharedInputGate,
            RoPE.Schedule rope,
            int ropeHalf,
            NextNWeights nextn) {}

    public static final class State extends ContextState {
        final MemoryView<MemorySegment> residual, normed, branch, logits;
        final MemoryView<MemorySegment> targetHidden, mtpConcat, pendingHidden;
        final MemoryView<MemorySegment> packedQ,
                q,
                k,
                v,
                attentionGate,
                attentionOut,
                ropeCos,
                ropeSin;
        final MemoryView<MemorySegment> ssmQkv, convOut, qGroup, kGroup, ssmQ, ssmK, ssmV;
        final MemoryView<MemorySegment> z, alpha, betaProjection, ssmGate, ssmBeta;
        final MemoryView<MemorySegment> ssmOutput, ssmTmp, ssmSk, ssmDelta;
        final MemoryView<MemorySegment> hidden, hidden2;
        final MemoryView<MemorySegment> rotated; // folded checkpoints: a projection's input
        final FlashAttention.DecodeScratch decodeScratch =
                new FlashAttention.DecodeScratch(memoryArena());
        final MemoryView<MemorySegment>[] keyCache, valueCache, convState, recurrentState;
        final MemoryView<MemorySegment> moeRouter, moeGather, moeDown;
        // Per-expert gate/up at EXACTLY expertFeedForwardLength wide: the silu-multiply between
        // gate/up and down addresses rows packed at the expert width.
        final MemoryView<MemorySegment> moeHidden, moeHidden2;
        final MemoryView<MemorySegment> sharedGate, sharedUp, sharedOut, sharedScale;
        final int[] moeExpertCounts, moeRowTopE;
        final float[] moeRowTopP, sharedScales;
        final float[][] mediaRopeAngles;
        final Moe.Routing moeRouting;
        int ropeDelta;
        Qwen35Speculative.Scratch specScratch;

        MemoryAllocator<MemorySegment> specArena() {
            return memoryArena();
        }

        @SuppressWarnings("unchecked")
        State(
                Configuration c,
                int contextCapacity,
                int batchCapacity,
                MemoryArena<MemorySegment> arena,
                boolean ownsArena,
                boolean rotates) {
            super(contextCapacity, batchCapacity, arena, ownsArena);
            if (contextCapacity > c.maxContextLength)
                throw new IllegalArgumentException(
                        "contextCapacity " + contextCapacity + " exceeds " + c.maxContextLength);
            int b = batchCapacity, dim = c.embeddingLength, qd = c.queryDim(), kvd = c.kvDim();
            int hd = c.headVDim(), heads = c.ssmTimeStepRank, channels = c.convChannels();
            residual = Views.allocateF32(memoryArena(), b, dim);
            normed = Views.allocateF32(memoryArena(), b, dim);
            branch = Views.allocateF32(memoryArena(), b, dim);
            logits = Views.allocateF32(memoryArena(), 1, c.vocabularySize);
            targetHidden = c.hasMtp() ? Views.allocateF32(memoryArena(), b, dim) : null;
            mtpConcat = c.hasMtp() ? Views.allocateF32(memoryArena(), b, 2L * dim) : null;
            pendingHidden = c.hasMtp() ? Views.allocateF32(memoryArena(), dim) : null;
            packedQ = Views.allocateF32(memoryArena(), b, 2 * qd);
            q = Views.allocateF32(memoryArena(), b, qd);
            k = Views.allocateF32(memoryArena(), b, kvd);
            v = Views.allocateF32(memoryArena(), b, kvd);
            attentionGate = Views.allocateF32(memoryArena(), b, qd);
            attentionOut = Views.allocateF32(memoryArena(), b, qd);
            int ropeLanes = c.ropeDimensionCount / 2;
            ropeCos = Views.allocateF32(memoryArena(), b, ropeLanes);
            ropeSin = Views.allocateF32(memoryArena(), b, ropeLanes);
            mediaRopeAngles = new float[3][ropeLanes];
            ssmQkv = Views.allocateF32(memoryArena(), b, channels);
            convOut = Views.allocateF32(memoryArena(), b, channels);
            qGroup = Views.allocateF32(memoryArena(), b, c.ssmGroupCount, hd);
            kGroup = Views.allocateF32(memoryArena(), b, c.ssmGroupCount, hd);
            ssmQ = Views.allocateF32(memoryArena(), b, heads, hd);
            ssmK = Views.allocateF32(memoryArena(), b, heads, hd);
            ssmV = Views.allocateF32(memoryArena(), b, heads, hd);
            z = Views.allocateF32(memoryArena(), b, c.ssmInnerSize);
            alpha = Views.allocateF32(memoryArena(), b, heads);
            betaProjection = Views.allocateF32(memoryArena(), b, heads);
            ssmGate = Views.allocateF32(memoryArena(), b, heads);
            ssmBeta = Views.allocateF32(memoryArena(), b, heads);
            ssmOutput = Views.allocateF32(memoryArena(), b, heads, hd);
            ssmTmp = Views.allocateF32(memoryArena(), b, c.ssmInnerSize);
            ssmSk = Views.allocateF32(memoryArena(), heads, hd);
            ssmDelta = Views.allocateF32(memoryArena(), heads, hd);
            int denseHidden = c.isMoE() ? 1 : c.hiddenDim;
            hidden = Views.allocateF32(memoryArena(), b, denseHidden);
            hidden2 = Views.allocateF32(memoryArena(), b, denseHidden);
            int widest = Math.max(Math.max(dim, qd), Math.max(c.ssmInnerSize, denseHidden));
            rotated = rotates ? Views.allocateF32(memoryArena(), b, widest) : null;
            keyCache = new MemoryView[c.storedLayers()];
            valueCache = new MemoryView[c.storedLayers()];
            convState = new MemoryView[c.storedLayers()];
            recurrentState = new MemoryView[c.storedLayers()];
            for (int l = 0; l < c.storedLayers(); l++) {
                if (c.isFullAttention[l]) {
                    keyCache[l] = Views.allocateF16(memoryArena(), contextCapacity, kvd);
                    valueCache[l] = Views.allocateF16(memoryArena(), contextCapacity, kvd);
                } else {
                    convState[l] = Views.allocateF32(memoryArena(), c.ssmConvKernel - 1, channels);
                    recurrentState[l] = Views.allocateF32(memoryArena(), heads, hd, hd);
                }
            }
            if (c.isMoE()) {
                int topK = c.expertUsedCount;
                moeRouter = Views.allocateF32(memoryArena(), b, c.expertCount);
                moeGather = Views.allocateF32(memoryArena(), b, dim);
                moeDown = Views.allocateF32(memoryArena(), b, dim);
                moeHidden = Views.allocateF32(memoryArena(), b, c.expertFeedForwardLength);
                moeHidden2 = Views.allocateF32(memoryArena(), b, c.expertFeedForwardLength);
                int shared = c.expertSharedFeedForwardLength;
                sharedGate = Views.allocateF32(memoryArena(), b, shared);
                sharedUp = Views.allocateF32(memoryArena(), b, shared);
                sharedOut = Views.allocateF32(memoryArena(), b, dim);
                sharedScale = Views.allocateF32(memoryArena(), b, 1);
                moeExpertCounts = new int[c.expertCount];
                moeRowTopE = new int[b * topK];
                moeRowTopP = new float[b * topK];
                sharedScales = new float[b];
                moeRouting = new Moe.Routing(moeRowTopE, moeRowTopP, moeExpertCounts, topK);
            } else {
                moeRouter = moeGather = moeDown = null;
                moeHidden = moeHidden2 = null;
                sharedGate = sharedUp = sharedOut = sharedScale = null;
                moeExpertCounts = moeRowTopE = null;
                moeRowTopP = null;
                sharedScales = null;
                moeRouting = null;
            }
            clearHistory(); // the recurrent state starts at zero whatever the arena hands out
        }

        private void advance(Batch batch) {
            advanceContext(batch.count(), batch.outputs());
        }

        @Override
        protected void clearHistory() {
            ropeDelta = 0;
            for (MemoryView<MemorySegment> state : convState)
                if (state != null)
                    Ops.fillInPlace(state, 0, Math.toIntExact(state.logicalSize()), 0f);
            for (MemoryView<MemorySegment> state : recurrentState)
                if (state != null)
                    Ops.fillInPlace(state, 0, Math.toIntExact(state.logicalSize()), 0f);
            if (pendingHidden != null)
                Ops.fillInPlace(pendingHidden, 0, Math.toIntExact(pendingHidden.logicalSize()), 0f);
        }
    }

    public static Qwen35 loadModel(Path path, Arena arena) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            GGUF gguf = ModelLoader.readGguf(channel, path.toString());
            return loadModel(channel, gguf, arena);
        }
    }

    public static Qwen35 loadModel(FileChannel channel, GGUF gguf, Arena arena) throws IOException {
        return loadModel(channel, gguf, arena, null);
    }

    public static Qwen35 loadModel(FileChannel channel, GGUF gguf, Arena arena, Tokenizer tokenizer)
            throws IOException {
        if (tokenizer == null)
            tokenizer = GGUFTokenizerLoader.createBuilderWithBuiltins().build().fromGGUF(gguf);
        Configuration config = readConfiguration(gguf, tokenizer.vocabulary().size());
        Map<String, MemoryView<MemorySegment>> tensors =
                ModelLoader.loadTensors(channel, gguf, arena);
        Hadamard hadamard = Hadamard.read(gguf, config, tensors.keySet());
        return new Qwen35(config, tokenizer, loadWeights(tensors, config), null, hadamard);
    }

    static Configuration readConfiguration(GGUF gguf, int vocabularySize) {
        String arch = gguf.getString("general.architecture");
        if (!arch.equals("qwen35") && !arch.equals("qwen35moe"))
            throw new IllegalArgumentException("Qwen3.5: unsupported architecture '" + arch + "'");
        int context = gguf.getValue(int.class, arch + ".context_length");
        int dim = gguf.getValue(int.class, arch + ".embedding_length");
        int storedLayers = gguf.getValue(int.class, arch + ".block_count");
        int nextnLayers = gguf.getValueOrDefault(int.class, arch + ".nextn_predict_layers", 0);
        if (nextnLayers < 0 || nextnLayers > 1)
            throw new IllegalArgumentException(
                    "unsupported "
                            + arch
                            + ".nextn_predict_layers="
                            + nextnLayers
                            + " (expected 0 or 1)");
        int layers = storedLayers - nextnLayers;
        int heads = gguf.getValue(int.class, arch + ".attention.head_count");
        int kvHeads = gguf.getValue(int.class, arch + ".attention.head_count_kv");
        if (dim <= 0
                || storedLayers <= 0
                || layers <= 0
                || heads <= 0
                || kvHeads <= 0
                || context <= 0
                || vocabularySize <= 0)
            throw new IllegalArgumentException("Qwen3.5: invalid core dimensions");
        int headSize =
                gguf.getValueOrDefault(int.class, arch + ".attention.key_length", dim / heads);
        int valueHeadSize =
                gguf.getValueOrDefault(int.class, arch + ".attention.value_length", headSize);
        float eps =
                gguf.getValueOrDefault(
                        float.class, arch + ".attention.layer_norm_rms_epsilon", 1e-6f);
        float theta = gguf.getValueOrDefault(float.class, arch + ".rope.freq_base", 1_000_000f);
        int ropeDim = gguf.getValueOrDefault(int.class, arch + ".rope.dimension_count", headSize);
        Object sectionsValue = gguf.getValue(Object.class, arch + ".rope.dimension_sections");
        if (!(sectionsValue instanceof int[] sections))
            throw new IllegalArgumentException("Qwen3.5: invalid RoPE dimension sections");
        long sectionTotal = 0;
        for (int section : sections) {
            if (section < 0)
                throw new IllegalArgumentException("Qwen3.5: invalid RoPE dimension sections");
            sectionTotal += section;
        }
        int interval = gguf.getValueOrDefault(int.class, arch + ".full_attention_interval", 4);
        int hidden = gguf.getValueOrDefault(int.class, arch + ".feed_forward_length", 0);
        int inner = gguf.getValueOrDefault(int.class, arch + ".ssm.inner_size", 0);
        int groups = gguf.getValueOrDefault(int.class, arch + ".ssm.group_count", 0);
        int rank = gguf.getValueOrDefault(int.class, arch + ".ssm.time_step_rank", 0);
        int stateSize = gguf.getValueOrDefault(int.class, arch + ".ssm.state_size", 0);
        int convKernel = gguf.getValueOrDefault(int.class, arch + ".ssm.conv_kernel", 0);
        int expertCount = gguf.getValueOrDefault(int.class, arch + ".expert_count", 0);
        int expertUsed = gguf.getValueOrDefault(int.class, arch + ".expert_used_count", 0);
        int expertFfn = gguf.getValueOrDefault(int.class, arch + ".expert_feed_forward_length", 0);
        int sharedFfn =
                gguf.getValueOrDefault(int.class, arch + ".expert_shared_feed_forward_length", 0);
        if (heads % kvHeads != 0
                || headSize <= 0
                || valueHeadSize != headSize
                || ropeDim <= 0
                || (ropeDim & 1) != 0
                || ropeDim > headSize
                || sections.length < 3
                || sectionTotal != ropeDim / 2
                || !(eps > 0f)
                || !Float.isFinite(eps)
                || !(theta > 0f)
                || !Float.isFinite(theta)
                || inner <= 0
                || groups <= 0
                || rank <= 0
                || inner % rank != 0
                || rank % groups != 0
                || stateSize != inner / rank
                || convKernel <= 0
                || interval <= 0)
            throw new IllegalArgumentException("Qwen3.5: inconsistent attention/SSM metadata");
        if ((arch.equals("qwen35")
                        && (expertCount != 0
                                || expertUsed != 0
                                || expertFfn != 0
                                || sharedFfn != 0
                                || hidden <= 0))
                || (arch.equals("qwen35moe")
                        && (expertCount <= 0
                                || expertUsed <= 0
                                || expertUsed > expertCount
                                || expertFfn <= 0
                                || sharedFfn <= 0)))
            throw new IllegalArgumentException("Qwen3.5: inconsistent dense/MoE metadata");
        if (gguf.getValueOrDefault(int.class, arch + ".vocab_size", vocabularySize)
                != vocabularySize)
            throw new IllegalArgumentException(
                    "Qwen3.5: tokenizer vocabulary does not match model");
        try {
            Math.multiplyExact(heads, headSize);
            Math.multiplyExact(kvHeads, headSize);
            Math.multiplyExact(inner, stateSize);
            Math.addExact(inner, Math.multiplyExact(2, Math.multiplyExact(groups, stateSize)));
            Math.multiplyExact(expertCount, expertFfn);
        } catch (ArithmeticException overflow) {
            throw new IllegalArgumentException("Qwen3.5: model dimensions overflow", overflow);
        }
        boolean[] full = new boolean[storedLayers];
        Object recurrent =
                gguf.getValueOrDefault(
                        Object.class, arch + ".attention.recurrent_layers", new int[0]);
        if (recurrent instanceof int[] layout && layout.length > 0) {
            if (layout.length != layers)
                throw new IllegalArgumentException("Qwen3.5: invalid recurrent-layer layout");
            for (int i = 0; i < layers; i++) {
                if (layout[i] != 0 && layout[i] != 1)
                    throw new IllegalArgumentException("Qwen3.5: invalid recurrent-layer layout");
                full[i] = layout[i] == 0;
            }
        } else if (recurrent instanceof boolean[] layout && layout.length > 0) {
            if (layout.length != layers)
                throw new IllegalArgumentException("Qwen3.5: invalid recurrent-layer layout");
            for (int i = 0; i < layers; i++) full[i] = !layout[i];
        } else if ((recurrent instanceof int[] ints && ints.length == 0)
                || (recurrent instanceof boolean[] booleans && booleans.length == 0)) {
            for (int i = 0; i < layers; i++) full[i] = (i + 1) % interval == 0;
        } else throw new IllegalArgumentException("Qwen3.5: invalid recurrent-layer layout");
        if (nextnLayers == 1) full[layers] = true;
        return new Configuration(
                dim,
                layers,
                nextnLayers,
                heads,
                kvHeads,
                headSize,
                vocabularySize,
                context,
                eps,
                theta,
                ropeDim,
                Arrays.copyOf(sections, 3),
                hidden,
                full,
                inner,
                groups,
                rank,
                stateSize,
                convKernel,
                expertCount,
                expertUsed,
                expertFfn,
                sharedFfn,
                gguf.getValueOrDefault(boolean.class, arch + ".attention.causal", true));
    }

    static Weights loadWeights(Map<String, MemoryView<MemorySegment>> tensors, Configuration c) {
        if (!c.hasMtp() && tensors.keySet().stream().anyMatch(name -> name.contains(".nextn.")))
            throw new IllegalArgumentException(
                    "Qwen3.5 GGUF contains nextn tensors but declares nextn_predict_layers=0");
        int n = c.storedLayers();
        MemoryView<MemorySegment> embedding = ModelLoader.require(tensors, "token_embd.weight");
        requireShape(embedding, "token_embd.weight", c.vocabularySize, c.embeddingLength);
        MemoryView<MemorySegment> outputNorm =
                ModelLoader.requireF32(tensors, "output_norm.weight");
        requireShape(outputNorm, "output_norm.weight", c.embeddingLength);
        MemoryView<MemorySegment> output =
                ModelLoader.find(tensors, "output.weight").orElse(embedding);
        requireShape(output, "output.weight", c.vocabularySize, c.embeddingLength);
        int ropeDim = c.ropeDimensionCount;
        NextNWeights nextn = null;
        if (c.hasMtp()) {
            String block = p(c.mtpLayer()) + "nextn.";
            nextn =
                    new NextNWeights(
                            ModelLoader.find(tensors, block + "embed_tokens.weight")
                                    .orElse(embedding),
                            ModelLoader.requireF32(tensors, block + "enorm.weight"),
                            ModelLoader.requireF32(tensors, block + "hnorm.weight"),
                            ModelLoader.require(tensors, block + "eh_proj.weight"),
                            ModelLoader.findF32(tensors, block + "shared_head_norm.weight")
                                    .orElse(outputNorm),
                            ModelLoader.find(tensors, block + "shared_head_head.weight")
                                    .orElse(output));
        }
        boolean moe = c.isMoE(), shared = moe && c.expertSharedFeedForwardLength > 0;
        Weights weights =
                new Weights(
                        embedding,
                        outputNorm,
                        output,
                        array(n, i -> ModelLoader.requireF32(tensors, p(i) + "attn_norm.weight")),
                        array(
                                n,
                                i ->
                                        ModelLoader.requireF32(
                                                tensors, p(i) + "post_attention_norm.weight")),
                        array(
                                n,
                                i ->
                                        requireIf(
                                                tensors,
                                                c.isFullAttention[i],
                                                p(i) + "attn_q.weight")),
                        array(
                                n,
                                i ->
                                        requireIf(
                                                tensors,
                                                c.isFullAttention[i],
                                                p(i) + "attn_k.weight")),
                        array(
                                n,
                                i ->
                                        requireIf(
                                                tensors,
                                                c.isFullAttention[i],
                                                p(i) + "attn_v.weight")),
                        array(
                                n,
                                i ->
                                        requireIf(
                                                tensors,
                                                c.isFullAttention[i],
                                                p(i) + "attn_output.weight")),
                        array(
                                n,
                                i ->
                                        requireF32If(
                                                tensors,
                                                c.isFullAttention[i],
                                                p(i) + "attn_q_norm.weight")),
                        array(
                                n,
                                i ->
                                        requireF32If(
                                                tensors,
                                                c.isFullAttention[i],
                                                p(i) + "attn_k_norm.weight")),
                        array(
                                n,
                                i ->
                                        requireIf(
                                                tensors,
                                                !c.isFullAttention[i],
                                                p(i) + "attn_qkv.weight")),
                        array(
                                n,
                                i ->
                                        requireIf(
                                                tensors,
                                                !c.isFullAttention[i],
                                                p(i) + "attn_gate.weight")),
                        array(
                                n,
                                i ->
                                        requireIf(
                                                tensors,
                                                !c.isFullAttention[i],
                                                p(i) + "ssm_alpha.weight")),
                        array(
                                n,
                                i ->
                                        requireIf(
                                                tensors,
                                                !c.isFullAttention[i],
                                                p(i) + "ssm_beta.weight")),
                        array(
                                n,
                                i ->
                                        requireIf(
                                                tensors,
                                                !c.isFullAttention[i],
                                                p(i) + "ssm_out.weight")),
                        array(
                                n,
                                i ->
                                        requireF32If(
                                                tensors,
                                                !c.isFullAttention[i],
                                                p(i) + "ssm_conv1d.weight")),
                        array(n, i -> requireF32If(tensors, !c.isFullAttention[i], p(i) + "ssm_a")),
                        array(
                                n,
                                i ->
                                        requireF32If(
                                                tensors,
                                                !c.isFullAttention[i],
                                                p(i) + "ssm_dt.bias")),
                        array(
                                n,
                                i ->
                                        requireF32If(
                                                tensors,
                                                !c.isFullAttention[i],
                                                p(i) + "ssm_norm.weight")),
                        array(n, i -> requireIf(tensors, !moe, p(i) + "ffn_gate.weight")),
                        array(n, i -> requireIf(tensors, !moe, p(i) + "ffn_up.weight")),
                        array(n, i -> requireIf(tensors, !moe, p(i) + "ffn_down.weight")),
                        array(
                                n,
                                i ->
                                        requireFirstIf(
                                                tensors,
                                                moe,
                                                p(i) + "ffn_gate_inp.weight",
                                                p(i) + "ffn_router.weight")),
                        array2(
                                n,
                                i -> {
                                    MemoryView<MemorySegment> v =
                                            requireIf(tensors, moe, p(i) + "ffn_gate_exps.weight");
                                    return v == null ? null : Views.sliceLeadingAxis(v);
                                }),
                        array2(
                                n,
                                i -> {
                                    MemoryView<MemorySegment> v =
                                            requireIf(tensors, moe, p(i) + "ffn_up_exps.weight");
                                    return v == null ? null : Views.sliceLeadingAxis(v);
                                }),
                        array2(
                                n,
                                i -> {
                                    MemoryView<MemorySegment> v =
                                            requireIf(tensors, moe, p(i) + "ffn_down_exps.weight");
                                    return v == null ? null : Views.sliceLeadingAxis(v);
                                }),
                        array(
                                n,
                                i ->
                                        requireFirstIf(
                                                tensors,
                                                shared,
                                                p(i) + "ffn_gate_shexp.weight",
                                                p(i) + "ffn_shared_expert_gate.weight")),
                        array(
                                n,
                                i ->
                                        requireFirstIf(
                                                tensors,
                                                shared,
                                                p(i) + "ffn_up_shexp.weight",
                                                p(i) + "ffn_shared_expert_up.weight")),
                        array(
                                n,
                                i ->
                                        requireFirstIf(
                                                tensors,
                                                shared,
                                                p(i) + "ffn_down_shexp.weight",
                                                p(i) + "ffn_shared_expert_down.weight")),
                        array(n, i -> sharedExpertInputGate(tensors, shared, p(i))),
                        RoPE.plain(ropeDim, c.ropeTheta),
                        ropeDim / 2,
                        nextn);
        validateWeights(weights, c);
        return weights;
    }

    private static void validateWeights(Weights w, Configuration c) {
        int dim = c.embeddingLength, query = c.queryDim(), kv = c.kvDim();
        requireShape(w.tokenEmbedding, "token_embd.weight", c.vocabularySize, dim);
        requireShape(w.outputNorm, "output_norm.weight", dim);
        requireShape(w.outputWeight, "output.weight", c.vocabularySize, dim);
        for (int i = 0; i < c.storedLayers(); i++) {
            String p = p(i);
            requireShape(w.attnNorm[i], p + "attn_norm.weight", dim);
            requireShape(w.postAttentionNorm[i], p + "post_attention_norm.weight", dim);
            if (c.isFullAttention[i]) {
                requireShape(w.attnQ[i], p + "attn_q.weight", 2L * query, dim);
                requireShape(w.attnK[i], p + "attn_k.weight", kv, dim);
                requireShape(w.attnV[i], p + "attn_v.weight", kv, dim);
                requireShape(w.attnOutput[i], p + "attn_output.weight", dim, query);
                requireShape(w.attnQNorm[i], p + "attn_q_norm.weight", c.headSize);
                requireShape(w.attnKNorm[i], p + "attn_k_norm.weight", c.headSize);
            } else {
                requireShape(w.attnQkv[i], p + "attn_qkv.weight", c.convChannels(), dim);
                requireShape(w.attnGate[i], p + "attn_gate.weight", c.ssmInnerSize, dim);
                requireShape(w.ssmAlpha[i], p + "ssm_alpha.weight", c.ssmTimeStepRank, dim);
                requireShape(w.ssmBeta[i], p + "ssm_beta.weight", c.ssmTimeStepRank, dim);
                requireShape(w.ssmOut[i], p + "ssm_out.weight", dim, c.ssmInnerSize);
                requireShape(
                        w.ssmConv1d[i], p + "ssm_conv1d.weight", c.convChannels(), c.ssmConvKernel);
                requireShape(w.ssmA[i], p + "ssm_a", c.ssmTimeStepRank);
                requireShape(w.ssmDtBias[i], p + "ssm_dt.bias", c.ssmTimeStepRank);
                requireShape(w.ssmNorm[i], p + "ssm_norm.weight", c.headVDim());
            }
            if (!c.isMoE()) {
                requireShape(w.ffnGate[i], p + "ffn_gate.weight", c.hiddenDim, dim);
                requireShape(w.ffnUp[i], p + "ffn_up.weight", c.hiddenDim, dim);
                requireShape(w.ffnDown[i], p + "ffn_down.weight", dim, c.hiddenDim);
                continue;
            }
            requireShape(w.moeRouter[i], p + "ffn_gate_inp.weight", c.expertCount, dim);
            if (w.moeExpertGate[i].length != c.expertCount
                    || w.moeExpertUp[i].length != c.expertCount
                    || w.moeExpertDown[i].length != c.expertCount)
                throw new IllegalArgumentException("Qwen3.5: " + p + "expert count mismatch");
            for (int expert = 0; expert < c.expertCount; expert++) {
                requireShape(
                        w.moeExpertGate[i][expert],
                        p + "ffn_gate_exps.weight[" + expert + "]",
                        c.expertFeedForwardLength,
                        dim);
                requireShape(
                        w.moeExpertUp[i][expert],
                        p + "ffn_up_exps.weight[" + expert + "]",
                        c.expertFeedForwardLength,
                        dim);
                requireShape(
                        w.moeExpertDown[i][expert],
                        p + "ffn_down_exps.weight[" + expert + "]",
                        dim,
                        c.expertFeedForwardLength);
            }
            requireShape(
                    w.moeSharedGate[i],
                    p + "ffn_gate_shexp.weight",
                    c.expertSharedFeedForwardLength,
                    dim);
            requireShape(
                    w.moeSharedUp[i],
                    p + "ffn_up_shexp.weight",
                    c.expertSharedFeedForwardLength,
                    dim);
            requireShape(
                    w.moeSharedDown[i],
                    p + "ffn_down_shexp.weight",
                    dim,
                    c.expertSharedFeedForwardLength);
            requireShape(w.moeSharedInputGate[i], p + "ffn_gate_inp_shexp.weight", 1, dim);
        }
        if (w.nextn != null) {
            requireShape(
                    w.nextn.tokenEmbedding, "nextn.embed_tokens.weight", c.vocabularySize, dim);
            requireShape(w.nextn.embeddingNorm, "nextn.enorm.weight", dim);
            requireShape(w.nextn.hiddenNorm, "nextn.hnorm.weight", dim);
            requireShape(w.nextn.inputProjection, "nextn.eh_proj.weight", dim, 2L * dim);
            requireShape(w.nextn.outputNorm, "nextn.shared_head_norm.weight", dim);
            requireShape(
                    w.nextn.outputWeight, "nextn.shared_head_head.weight", c.vocabularySize, dim);
        }
    }

    private static void requireShape(
            MemoryView<MemorySegment> value, String name, long... dimensions) {
        Shape actual = value.dataType().logicalShape(value.shape());
        Shape expected = Shape.flat(dimensions);
        if (!actual.equals(expected))
            throw new IllegalArgumentException(
                    "Qwen3.5: " + name + " expected " + expected + " but was " + actual);
    }

    private interface ViewAt {
        MemoryView<MemorySegment> get(int i);
    }

    private static MemoryView<MemorySegment>[] array(int n, ViewAt supplier) {
        MemoryView<MemorySegment>[] out = new MemoryView[n];
        for (int i = 0; i < n; i++) out[i] = supplier.get(i);
        return out;
    }

    /**
     * The shared-expert input gate ({@code ffn_gate_inp_shexp}), producing one scalar per token.
     * GGUF stores it as 1D [dim]; MatMul needs a 2D [1, dim] view, so the tensor segment is
     * rewrapped (zero-copy).
     */
    static MemoryView<MemorySegment> sharedExpertInputGate(
            Map<String, MemoryView<MemorySegment>> tensors, boolean shared, String prefix) {
        MemoryView<MemorySegment> v =
                requireFirstIf(
                        tensors,
                        shared,
                        prefix + "ffn_gate_inp_shexp.weight",
                        prefix + "ffn_shared_expert_gate_inp.weight");
        if (v == null || v.shape().flatRank() == 2) return v;
        MemoryView<MemorySegment> sv = Views.castToSegmentBacked(v, "ffn_gate_inp_shexp");
        long bytes = sv.dataType().byteSizeFor(sv.shape());
        MemorySegment seg = sv.memory().base().asSlice(sv.byteOffset(), bytes);
        return Views.wrap(seg, sv.dataType(), Shape.flat(1, sv.shape().flatAt(0)));
    }

    private interface ViewArrayAt {
        MemoryView<MemorySegment>[] get(int i);
    }

    private static MemoryView<MemorySegment>[][] array2(int n, ViewArrayAt supplier) {
        MemoryView<MemorySegment>[][] out = new MemoryView[n][];
        for (int i = 0; i < n; i++) out[i] = supplier.get(i);
        return out;
    }

    private static String p(int i) {
        return "blk." + i + ".";
    }

    private static MemoryView<MemorySegment> requireIf(
            Map<String, MemoryView<MemorySegment>> tensors, boolean required, String name) {
        return required ? ModelLoader.require(tensors, name) : null;
    }

    private static MemoryView<MemorySegment> requireF32If(
            Map<String, MemoryView<MemorySegment>> tensors, boolean required, String name) {
        return required ? ModelLoader.requireF32(tensors, name) : null;
    }

    private static MemoryView<MemorySegment> requireFirstIf(
            Map<String, MemoryView<MemorySegment>> tensors,
            boolean required,
            String first,
            String second) {
        if (!required) return null;
        return ModelLoader.findFirst(tensors, first, second)
                .orElseThrow(
                        () ->
                                new IllegalArgumentException(
                                        "missing tensor: " + first + " (or " + second + ")"));
    }
}
