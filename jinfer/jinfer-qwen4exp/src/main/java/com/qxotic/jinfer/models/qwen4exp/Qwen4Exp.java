package com.qxotic.jinfer.models.qwen4exp;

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
import com.qxotic.jinfer.llm.Generator.Constraints;
import com.qxotic.jinfer.llm.Generator.GenerationListener;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.SpeculativeDecoding;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jinfer.models.qwen35.Qwen35Vision;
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
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Qwen4 ({@code general.architecture = qwen4exp}): a port of llama.cpp's {@code
 * src/models/qwen4exp.cpp} and the pool bookkeeping of {@code src/llama-memory-hybrid-idx.cpp}.
 *
 * <p>The residual is {@code hc} parallel streams of {@code n_embd} (hyper-connections,
 * qwen4exp.cpp:345): every sub-block reads one mixed stream ({@link #mix}) and scatters its output
 * back into all of them ({@link #combine}). There are no layer norms and no output norm; the final
 * mixer is the output norm (qwen4exp.cpp:582).
 *
 * <p>Three files make the model. The decoder GGUF holds the trunk: {@code token_embd}, {@code
 * output}, the {@code hc_*} mixers of every sub-block, gated-delta ({@code ssm_*}) or QSA ({@code
 * attn_*}, {@code indexer_*}) layers, the {@code ple_*} n-gram tables and convolution of the one
 * PLE layer, and the routed experts with their shared expert. The {@code mtp-*.gguf} sidecar
 * ({@link #withSpeculation}) holds one more QSA block, its own embedding and output, and the {@code
 * nextn.*} glue. The mmproj ({@link #withMedia}) holds the vision tower.
 *
 * <p>Not ported: several sequences in one batch (a state is one sequence), partial removal from the
 * middle of a sequence, cache types other than llama.cpp's default F16, and backend offload.
 */
public final class Qwen4Exp
        implements LanguageModel<Qwen4Exp.Configuration, Qwen4Exp.Weights, Qwen4Exp.State>,
                Multimodal,
                SpeculativeDecoding<Qwen4Exp.State> {

    /** llama-hparams.h:13, :14. */
    static final int MAX_PLE_NGRAM = 8, MAX_PLE_HEADS = 64;

    private final Configuration configuration;
    private final Tokenizer tokenizer;
    private final Weights weights;
    private final MediaProjector<Media.Image> vision;
    private final Mtp mtp;

    Qwen4Exp(Configuration configuration, Tokenizer tokenizer, Weights weights) {
        this(configuration, tokenizer, weights, null, null);
    }

    private Qwen4Exp(
            Configuration configuration,
            Tokenizer tokenizer,
            Weights weights,
            MediaProjector<Media.Image> vision,
            Mtp mtp) {
        this.configuration = configuration;
        this.tokenizer = tokenizer;
        this.weights = weights;
        this.vision = vision;
        this.mtp = mtp;
    }

    @Override
    @SuppressWarnings("unchecked")
    public <R extends Media> Optional<MediaProjector<R>> projector(Class<R> modality) {
        if (modality == Media.Image.class && vision != null)
            return Optional.of((MediaProjector<R>) vision);
        return Optional.empty();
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
        return Optional.of(new Qwen4ExpCheckpointCodec(configuration, mtp));
    }

    @Override
    public State newState(
            int contextCapacity, int batchCapacity, MemoryArena<MemorySegment> arena) {
        return new State(configuration, weights, mtp, contextCapacity, batchCapacity, arena, false);
    }

    @Override
    public State newState(int contextCapacity, int batchCapacity) {
        return Arenas.createOwned(
                arena ->
                        new State(
                                configuration,
                                weights,
                                mtp,
                                contextCapacity,
                                batchCapacity,
                                arena,
                                true));
    }

    @Override
    public void ingest(State state, Batch batch) {
        state.exclusively(() -> forward(state, batch));
        Reference.reachabilityFence(this);
    }

    private void forward(State state, Batch batch) {
        Configuration c = configuration;
        int rows = batch.count();
        if (rows <= 0) throw new IllegalArgumentException("Qwen4 batch must not be empty");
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
        int dim = c.embeddingLength;
        Batch.Positions positions = null;
        switch (batch.input()) {
            case Batch.Input.Tokens t -> {
                int[] tokens = t.ids();
                for (int token : tokens)
                    if (token < 0 || token >= c.vocabularySize)
                        throw new IllegalArgumentException(
                                "token id " + token + " outside [0," + c.vocabularySize + ")");
                System.arraycopy(tokens, 0, state.rowToken, 0, rows);
                Views.checkAlive(weights.tokenEmbedding, "tokenEmbedding");
                Convert.gatherToF32(weights.tokenEmbedding, tokens, 0, rows, state.mixed, 0, dim);
                if (mtp != null) {
                    Views.checkAlive(mtp.tokenEmbedding, "mtp tokenEmbedding");
                    Convert.gatherToF32(
                            mtp.tokenEmbedding, tokens, 0, rows, state.mtpEmbedding, 0, dim);
                }
            }
            case Batch.Input.Sequences ignored ->
                    throw new UnsupportedOperationException(
                            "Qwen4 does not support packed sequences");
            case Batch.Input.Embeddings e -> {
                if (e.rows().shape().flatAt(1) != dim)
                    throw new IllegalArgumentException(
                            "embedding width "
                                    + e.rows().shape().flatAt(1)
                                    + " != model width "
                                    + dim);
                positions = e.positions();
                if (positions != null && positions.dimensions() != 3)
                    throw new IllegalArgumentException(
                            "Qwen4 media positions require temporal, height, and width"
                                    + " coordinates");
                // an embedding row hashes as the image token (llama-kv-cache.cpp:1204)
                Arrays.fill(state.rowToken, 0, rows, c.pleEmbeddingToken());
                Convert.copyF32(
                        Views.castToSegmentBacked(e.rows(), "embedding rows"),
                        0,
                        state.mixed,
                        0,
                        (long) rows * dim);
                // the draft block reads an embedding row as it came (qwen4exp.cpp:618)
                if (mtp != null)
                    Convert.copyF32(state.mixed, 0, state.mtpEmbedding, 0, (long) rows * dim);
            }
        }
        decode(state, start, rows, positions);
        state.advance(batch);
    }

    /** One batch through the trunk: the embeddings sit in {@code state.mixed}. */
    private void decode(State s, int start, int rows, Batch.Positions positions) {
        Configuration c = configuration;
        int dim = c.embeddingLength, hc = c.hcCount, wide = c.wide();
        int base = Math.addExact(start, s.ropeDelta);
        for (int row = 0; row < rows; row++)
            for (int d = 0; d < 3; d++)
                s.rowPosition[row * 3 + d] =
                        positions == null
                                ? Math.addExact(base, row)
                                : Math.addExact(base, positions.value(row, d));
        for (int row = 0; row < rows; row++)
            fillRope(
                    s,
                    s.ropeCos,
                    s.ropeSin,
                    row,
                    s.rowPosition[row * 3],
                    s.rowPosition[row * 3 + 1],
                    s.rowPosition[row * 3 + 2]);
        // every cell keeps its position: a pool is poolSize consecutive cells in cache order
        // (llama-memory-hybrid-idx.cpp:428) and its pooled key rotates to the position of its
        // first member (qwen4exp.cpp:862), which an earlier batch may have read
        System.arraycopy(s.rowPosition, 0, s.cellPosition, start * 3, rows * 3);
        if (s.probe != null) s.probe.accept("model.input_embed", -1, s.mixed, rows, dim);

        // the wide residual starts as hc copies of the embedding (qwen4exp.cpp:500)
        Parallel.forLoop(
                rows * hc,
                i ->
                        Convert.copyF32(
                                s.mixed, (long) (i / hc) * dim, s.residual, (long) i * dim, dim));
        if (c.pleLayer >= 0) pleEmbeddings(s, rows);
        for (int layer = 0; layer < c.numberOfLayers; layer++) {
            Layer w = weights.layers[layer];
            if (layer == c.pleLayer) ple(s, w, layer, rows);
            mix(s, w.hcAttn, s.residual, 0, rows, layer);
            if (c.isRecurrent[layer]) delta(s, w, layer, rows);
            else attention(s, w, layer, start, rows);
            combine(s, s.residual, rows, layer);
            mix(s, w.hcFfn, s.residual, 0, rows, layer);
            moe(s, w, layer, rows);
            if (s.probe != null) s.probe.accept("ffn_out", layer, s.branch, rows, dim);
            combine(s, s.residual, rows, layer);
            if (s.probe != null) s.probe.accept("l_last", layer, s.residual, rows, wide);
        }
        if (mtp != null) synchronizeMtp(s, start, rows);
        // the n-gram window and the open pool follow the frontier
        int keep = s.history.length;
        for (int i = 0; i < keep; i++) {
            int back = keep - i; // history[i] is `back` positions behind the next token
            s.history[i] = back <= rows ? s.rowToken[rows - back] : s.history[i + rows];
        }
        if (positions != null)
            s.ropeDelta = Math.addExact(s.ropeDelta, Math.subtractExact(positions.advance(), rows));
    }

    /**
     * cos/sin of one row at a 3D position: interleaved M-RoPE as Qwen3.5 lays it out, lane {@code
     * j} reads the height or the width coordinate while it sits inside that axis's section and the
     * temporal one otherwise.
     */
    private void fillRope(
            State s,
            MemoryView<MemorySegment> cos,
            MemoryView<MemorySegment> sin,
            int row,
            int t,
            int y,
            int x) {
        int lanes = weights.ropeHalf;
        int[] section = configuration.ropeDimensionSections;
        float[][] angles = s.ropeAngles;
        weights.rope.angles(t, angles[0]);
        if (y != t) weights.rope.angles(y, angles[1]);
        if (x != t) weights.rope.angles(x, angles[2]);
        for (int lane = 0; lane < lanes; lane++) {
            int d =
                    lane % 3 == 1 && lane < section[1] * 3
                            ? 1
                            : lane % 3 == 2 && lane < section[2] * 3 ? 2 : 0;
            if ((d == 1 && y == t) || (d == 2 && x == t)) d = 0;
            long offset = ((long) row * lanes + lane) * Float.BYTES;
            Segments.writeFloat(
                    cos.memory().base(),
                    cos.byteOffset() + offset,
                    (float) Math.cos(angles[d][lane]));
            Segments.writeFloat(
                    sin.memory().base(),
                    sin.byteOffset() + offset,
                    (float) Math.sin(angles[d][lane]));
        }
    }

    /**
     * Grouped RMS norm: each of the {@code hc} streams of a row is normed alone and scaled by its
     * own gamma (qwen4exp.cpp:375; the converter folded each gamma to {@code 1 + w}).
     */
    private void groupedNorm(
            MemoryView<MemorySegment> out,
            long outRow0,
            MemoryView<MemorySegment> x,
            long xRow0,
            MemoryView<MemorySegment>[] gamma,
            int rows) {
        int dim = configuration.embeddingLength, hc = configuration.hcCount;
        float eps = configuration.rmsNormEps;
        if (rows == 1) {
            for (int i = 0; i < hc; i++)
                Norms.rmsnorm(
                        out,
                        (outRow0 * hc + i) * dim,
                        x,
                        (xRow0 * hc + i) * dim,
                        gamma[i],
                        dim,
                        eps);
            return;
        }
        Parallel.forLoop(
                rows * hc,
                i ->
                        Norms.rmsnorm(
                                out,
                                (outRow0 * hc + i) * dim,
                                x,
                                (xRow0 * hc + i) * dim,
                                gamma[i % hc],
                                dim,
                                eps));
    }

    /**
     * The hyper-connection read (qwen4exp.cpp:361 build_hc_mix): rows {@code [first, first+rows)}
     * of the wide {@code source} collapse to one stream each in {@code state.mixed}, and the
     * scatter weights for {@link #combine} land in {@code state.inject}.
     */
    private void mix(
            State s, Mixer m, MemoryView<MemorySegment> source, int first, int rows, int layer) {
        Configuration c = configuration;
        int dim = c.embeddingLength, hc = c.hcCount, wide = c.wide(), low = c.hcLowRank;
        int stride = low + hc;
        float scale = 1f / hc;
        groupedNorm(s.normed, 0, source, first, m.norm, rows);
        if (s.probe != null) s.probe.accept("hc_norm", layer, s.normed, rows, wide);
        if (m.inject != null && m.down.weight() == m.inject.weight()) {
            MatMul.gemm(m.down.weight(), s.normed, s.low, rows);
        } else {
            m.down.apply(s.normed, wide, s.low, 0, stride, rows, wide);
            if (m.inject != null) m.inject.apply(s.normed, wide, s.low, low, stride, rows, wide);
        }
        Ops.multiplyInPlace(s.low, 0, rows * stride, scale);
        if (m.inject != null) {
            MemorySegment lowSeg = s.low.memory().base();
            long lowBase = s.low.byteOffset();
            for (int row = 0; row < rows; row++)
                for (int k = 0; k < hc; k++)
                    s.inject[row * hc + k] =
                            Segments.readFloat(
                                    lowSeg,
                                    lowBase + ((long) row * stride + low + k) * Float.BYTES);
            Reference.reachabilityFence(s.low);
        }
        if (rows == 1) Ops.siluInPlace(s.low, 0, low);
        else Parallel.forLoop(rows, row -> Ops.siluInPlace(s.low, (long) row * stride, low));
        MatMul.gemm(m.up, s.low, stride, s.gate, wide, wide, rows, low);
        if (s.probe != null) s.probe.accept("hc_gate", layer, s.gate, rows, wide);
        GatedDeltaNet.sigmoidMultiply(s.normed, s.gate, rows, wide);
        if (rows == 1) reduceStreams(s, 0, dim, hc, wide, scale);
        else Parallel.forLoop(rows, row -> reduceStreams(s, row, dim, hc, wide, scale));
        // a head's mixer is the output norm: llama.cpp renames its result (qwen4exp.cpp:582, 673)
        if (s.probe != null) {
            if (m.inject == null) s.probe.accept("result_norm", -1, s.mixed, rows, dim);
            else s.probe.accept("hc_mixed", layer, s.mixed, rows, dim);
        }
    }

    private static void reduceStreams(State s, int row, int dim, int hc, int wide, float scale) {
        long out = (long) row * dim, in = (long) row * wide;
        Convert.copyF32(s.normed, in, s.mixed, out, dim);
        for (int k = 1; k < hc; k++)
            Ops.addInPlace(s.mixed, out, s.normed, in + (long) k * dim, dim);
        Ops.multiplyInPlace(s.mixed, out, dim, scale);
    }

    /**
     * The hyper-connection write (qwen4exp.cpp:430 build_hc_combine): every stream adds the block
     * output in {@code state.branch}, scaled by {@code 2 * sigmoid(inject)}.
     */
    private void combine(State s, MemoryView<MemorySegment> residual, int rows, int layer) {
        int dim = configuration.embeddingLength, hc = configuration.hcCount;
        if (rows == 1) {
            for (int i = 0; i < hc; i++) combineStream(s, residual, i, dim, hc);
        } else {
            Parallel.forLoop(rows * hc, i -> combineStream(s, residual, i, dim, hc));
        }
        if (s.probe != null)
            s.probe.accept("hc_combine", layer, residual, rows, configuration.wide());
    }

    private static void combineStream(
            State s, MemoryView<MemorySegment> residual, int i, int dim, int hc) {
        Ops.saxpyInPlace(
                residual,
                (long) i * dim,
                s.branch,
                (long) (i / hc) * dim,
                dim,
                2f * Activations.sigmoid(s.inject[i]));
    }

    /**
     * The n-gram hash rows of every token (qwen4exp.cpp:1311): {@code mixed_n = (t[p]*m[0]) ^ ... ^
     * (t[p-n+1]*m[n-1])}, {@code row = mixed_n % vocab[h] + offset[h]} in unsigned 64-bit. An EOS
     * in the window, or a missing predecessor, resets everything at or before it.
     */
    private void pleEmbeddings(State s, int rows) {
        Configuration c = configuration;
        int gram = c.pleNgramSize, heads = c.pleHeads(), perGram = c.pleHeadsPerNgram;
        int keep = gram - 1;
        long eos = c.pleEosToken;
        long[] ctx = s.pleCtx;
        for (int i = 0; i < rows; i++) {
            ctx[0] = s.rowToken[i];
            boolean cut = false;
            for (int back = 1; back < gram; back++) {
                int t =
                        cut
                                ? -1
                                : i - back >= 0 ? s.rowToken[i - back] : s.history[keep - back + i];
                cut = cut || t < 0 || t == eos;
                ctx[back] = cut ? eos : t;
            }
            for (int n = 2; n <= gram; n++) {
                long mixed = ctx[0] * c.pleMultipliers[0];
                for (int j = 1; j < n; j++) mixed ^= ctx[j] * c.pleMultipliers[j];
                for (int g = 0; g < perGram; g++) {
                    int h = (n - 2) * perGram + g;
                    s.pleRows[i * heads + h] =
                            (int)
                                    (Long.remainderUnsigned(mixed, c.pleHeadVocabSizes[h])
                                            + c.pleHeadOffsets[h]);
                }
            }
        }
        Views.checkAlive(weights.pleTable, "per_layer_token_embd");
        Convert.gatherToF32(
                weights.pleTable, s.pleRows, 0, rows * heads, s.pleEmbedding, 0, c.pleHeadDim);
        if (weights.pleTableScale != 1f)
            Ops.multiplyInPlace(
                    s.pleEmbedding, 0, rows * heads * c.pleHeadDim, weights.pleTableScale);
        if (s.probe != null)
            s.probe.accept("ple_embd", -1, s.pleEmbedding, rows, heads * c.pleHeadDim);
    }

    /** The PLE injection into the wide residual (qwen4exp.cpp:1442 build_ple). */
    private void ple(State s, Layer w, int layer, int rows) {
        Configuration c = configuration;
        int dim = c.embeddingLength, hc = c.hcCount, wide = c.wide();
        int kernel = c.pleConvKernel, dilation = c.pleNgramSize, hist = c.pleHistoryRows();
        MatMul.gemm(w.pleKey, s.pleEmbedding, s.gate, rows);
        MatMul.gemm(w.pleValue, s.pleEmbedding, s.branch, rows);
        groupedNorm(s.gate, 0, s.gate, 0, w.pleNormKey, rows);
        groupedNorm(s.normed, 0, s.residual, 0, w.pleNormQuery, rows);
        float inv = 1f / (float) Math.sqrt(dim);
        // signed square root of the per-stream key.query, then a sigmoid (qwen4exp.cpp:1466)
        Parallel.forLoop(
                rows * hc,
                i -> {
                    float dot =
                            Ops.dot(s.gate, (long) i * dim, s.normed, (long) i * dim, dim) * inv;
                    float mag = (float) Math.sqrt(Math.max(Math.abs(dot), 1e-6f));
                    s.inject[i] = Activations.sigmoid(Math.signum(dot) * mag);
                });
        Parallel.forLoop(
                rows * hc,
                i -> {
                    Convert.copyF32(s.branch, (long) (i / hc) * dim, s.gate, (long) i * dim, dim);
                    Ops.multiplyInPlace(s.gate, (long) i * dim, dim, s.inject[i]);
                });
        if (s.probe != null) s.probe.accept("ple_gated_value", layer, s.gate, rows, wide);
        // depthwise causal conv dilated by the n-gram size, over the history of earlier batches
        // (qwen4exp.cpp:1503): out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
        Convert.copyF32(s.pleHistory, 0, s.plePadded, 0, (long) hist * wide);
        groupedNorm(s.plePadded, hist, s.gate, 0, w.pleNormConv, rows);
        MemorySegment paddedSeg = s.plePadded.memory().base(),
                tapsSeg = s.pleTaps.memory().base(),
                normedSeg = s.normed.memory().base();
        long paddedBase = s.plePadded.byteOffset(),
                tapsBase = s.pleTaps.byteOffset(),
                normedBase = s.normed.byteOffset();
        try {
            Parallel.forLoop(
                    rows,
                    row -> {
                        long out = (long) row * wide;
                        long dst = normedBase + out * Float.BYTES;
                        for (int k = 0; k < kernel; k++) {
                            long in = paddedBase + (long) (row + k * dilation) * wide * Float.BYTES;
                            long tap = tapsBase + (long) k * wide * Float.BYTES;
                            for (int j = 0; j < wide; j++) {
                                long off = (long) j * Float.BYTES;
                                float prod =
                                        Segments.readFloat(paddedSeg, in + off)
                                                * Segments.readFloat(tapsSeg, tap + off);
                                Segments.writeFloat(
                                        normedSeg,
                                        dst + off,
                                        k == 0
                                                ? prod
                                                : Segments.readFloat(normedSeg, dst + off) + prod);
                            }
                        }
                        Ops.siluInPlace(s.normed, out, wide);
                    });
        } finally {
            Reference.reachabilityFence(s.plePadded);
            Reference.reachabilityFence(s.pleTaps);
            Reference.reachabilityFence(s.normed);
        }
        Convert.copyF32(s.plePadded, (long) rows * wide, s.pleHistory, 0, (long) hist * wide);
        if (s.probe != null) s.probe.accept("ple_conv_out", layer, s.normed, rows, wide);
        Parallel.forLoop(
                rows,
                row -> {
                    long at = (long) row * wide;
                    Ops.addInPlace(s.gate, at, s.normed, at, wide);
                    Ops.addInPlace(s.residual, at, s.gate, at, wide);
                });
    }

    /**
     * Gated DeltaNet (qwen4exp.cpp:1095): Qwen3.5's layer but for the output gate, a sigmoid where
     * Qwen3.5 has a SiLU (qwen4exp.cpp:721).
     */
    private void delta(State s, Layer w, int layer, int rows) {
        Configuration c = configuration;
        int dim = c.embeddingLength, inner = c.ssmInnerSize, heads = c.ssmTimeStepRank;
        int headDim = c.ssmStateSize, channels = c.convChannels();
        w.qkv.apply(s.mixed, dim, s.ssmQkv, 0, channels, rows, dim);
        w.z.apply(s.mixed, dim, s.z, 0, inner, rows, dim);
        w.beta.apply(s.mixed, dim, s.betaProjection, 0, heads, rows, dim);
        w.alpha.apply(s.mixed, dim, s.alpha, 0, heads, rows, dim);
        Convolutions.causalDepthwiseSilu(
                s.ssmQkv,
                w.ssmConv1d,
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
                s.alpha, s.betaProjection, w.ssmDtBias, w.ssmA, s.ssmGate, s.ssmBeta, rows, heads);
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
        Norms.rmsnormRows(s.ssmTmp, s.ssmOutput, w.ssmNorm, rows * heads, headDim, c.rmsNormEps);
        GatedDeltaNet.sigmoidMultiply(s.ssmTmp, s.z, rows, inner);
        if (s.probe != null) s.probe.accept("final_output", layer, s.ssmTmp, rows, inner);
        MatMul.gemm(w.ssmOut, s.ssmTmp, s.branch, rows);
        if (s.probe != null) s.probe.accept("linear_attn_out", layer, s.branch, rows, dim);
    }

    /**
     * Gated full attention (qwen4exp.cpp:1018) over the cells the QSA indexer keeps
     * (qwen4exp.cpp:821).
     */
    private void attention(State s, Layer w, int layer, int start, int rows) {
        Configuration c = configuration;
        int qDim = c.queryDim(), kvDim = c.kvDim(), lanes = weights.ropeHalf;
        boolean indexed = w.indexK != null;
        if (indexed) indexerKeys(s, w, layer, start, rows);
        MatMul.gemm(w.attnQ, s.mixed, s.packedQ, rows);
        MatMul.gemm(w.attnK, s.mixed, s.k, rows);
        MatMul.gemm(w.attnV, s.mixed, s.v, rows);
        GatedDeltaNet.unpackAttentionQGate(
                s.packedQ, s.q, s.attentionGate, rows, c.numberOfHeads, c.headSize);
        Parallel.forLoop(
                rows,
                row -> {
                    for (int h = 0; h < c.numberOfHeads; h++) {
                        long off = (long) row * qDim + (long) h * c.headSize;
                        Norms.rmsnorm(s.q, off, s.q, off, w.attnQNorm, c.headSize, c.rmsNormEps);
                        RoPE.applyNeox(s.q, off, row, s.ropeCos, s.ropeSin, lanes);
                    }
                    for (int h = 0; h < c.numberOfKeyValueHeads; h++) {
                        long off = (long) row * kvDim + (long) h * c.headSize;
                        Norms.rmsnorm(s.k, off, s.k, off, w.attnKNorm, c.headSize, c.rmsNormEps);
                        RoPE.applyNeox(s.k, off, row, s.ropeCos, s.ropeSin, lanes);
                    }
                });
        long cacheOffset = (long) start * kvDim;
        Convert.f32ToF16Rows(s.k, s.keyCache[layer], cacheOffset, rows, kvDim);
        Convert.f32ToF16Rows(s.v, s.valueCache[layer], cacheOffset, rows, kvDim);
        int kvMul = c.numberOfHeads / c.numberOfKeyValueHeads;
        float scale = 1.0f / (float) Math.sqrt(c.headSize);
        // a token at rank r sees floor((r+1)/pool) complete pools and its open tail; while the
        // budget covers every visible pool the selection is the whole causal prefix
        int dense = indexed ? Math.clamp(c.denseRows() - start, 0, rows) : rows;
        if (rows == 1 && dense == 1)
            FlashAttention.flashDecode(
                    s.q,
                    s.attentionOut,
                    s.keyCache[layer],
                    s.valueCache[layer],
                    null,
                    null,
                    c.numberOfHeads,
                    start,
                    0,
                    c.headSize,
                    kvDim,
                    kvMul,
                    scale,
                    0,
                    null,
                    s.decodeScratch);
        else if (dense > 0)
            FlashAttention.causalPrefill(
                    s.q,
                    s.attentionOut,
                    s.keyCache[layer],
                    s.valueCache[layer],
                    c.numberOfHeads,
                    start,
                    dense,
                    c.headSize,
                    kvDim,
                    qDim,
                    kvMul);
        if (dense < rows) selected(s, w, layer, start, dense, rows, kvMul, scale);
        if (s.probe != null) s.probe.accept("attn_pregate", layer, s.attentionOut, rows, qDim);
        GatedDeltaNet.sigmoidMultiply(s.attentionOut, s.attentionGate, rows, qDim);
        MatMul.gemm(w.attnOutput, s.attentionOut, s.branch, rows);
        if (s.probe != null)
            s.probe.accept("attn_output", layer, s.branch, rows, c.embeddingLength);
    }

    /**
     * Rows {@code [first, rows)} of a batch, each past the dense prefix: the indexer scores every
     * visible pool, {@code top_k / pool} of them stay, and the row attends to their cells and its
     * tail (qwen4exp.cpp:821 build_qsa_sel, llama-memory-hybrid-idx.cpp:937).
     */
    private void selected(
            State s, Layer w, int layer, int start, int first, int rows, int kvMul, float scale) {
        Configuration c = configuration;
        int width = c.indexerKeyLength, heads = c.indexerHeadCount, pool = c.poolSize;
        int kvDim = c.kvDim(), lanes = weights.ropeHalf;
        int budget = c.indexerTopK / pool, stride = heads * width;
        float weight = 1f / (float) Math.sqrt(width);
        MatMul.gemm(w.indexQ, s.mixed, s.indexQ, rows);
        if (rows * heads <= 8) {
            for (int i = 0; i < rows * heads; i++)
                normAndRopeIndexQ(s, w, i, i / heads, width, c.rmsNormEps, lanes);
        } else {
            Parallel.forLoop(
                    rows * heads,
                    i -> normAndRopeIndexQ(s, w, i, i / heads, width, c.rmsNormEps, lanes));
        }
        if (s.probe != null) s.probe.accept("indexer_q", layer, s.indexQ, rows, stride);
        long keyBytes = (long) kvDim * Short.BYTES;
        MemorySegment keys = s.keyCache[layer].memory().base();
        MemorySegment values = s.valueCache[layer].memory().base();
        long keysAt = s.keyCache[layer].byteOffset(), valuesAt = s.valueCache[layer].byteOffset();
        MemorySegment pickedKeys = s.pickedKeys.memory().base();
        MemorySegment pickedValues = s.pickedValues.memory().base();
        long pickedKeysAt = s.pickedKeys.byteOffset(), pickedValuesAt = s.pickedValues.byteOffset();
        for (int chunk = first; chunk < rows; chunk += s.scoreRows) {
            int n = Math.min(s.scoreRows, rows - chunk);
            int pools = (start + chunk + n) / pool; // what the last row of the chunk sees
            // one pooled key per pool, in the second half of its last member's cache row
            MatMul.mm(
                    s.indexCache[layer],
                    (long) (pool - 1) * 2 * width + width,
                    pool * 2 * width,
                    s.indexQ,
                    (long) chunk * stride,
                    width,
                    s.indexScore,
                    0,
                    pools,
                    pools,
                    n * heads,
                    width);
            Ops.clampInPlace(s.indexScore, 0, n * heads * pools, 0f, Float.MAX_VALUE);
            for (int row = chunk; row < chunk + n; row++) {
                int cell = start + row, visible = (cell + 1) / pool;
                // the rectified head scores, unweighted but for 1/sqrt(key length)
                long scores = (long) (row - chunk) * heads * pools;
                Convert.copyF32(s.indexScore, scores, s.rowScore, 0, visible);
                for (int h = 1; h < heads; h++)
                    Ops.addInPlace(s.rowScore, 0, s.indexScore, scores + (long) h * pools, visible);
                Ops.multiplyInPlace(s.rowScore, 0, visible, weight);
                Views.copyToArray(s.rowScore, 0, s.score, 0, visible, "score");
                if (s.probe != null) s.probe.accept("indexer_score", layer, null, row, visible);
                Qwen4ExpTopK.select(s.score, visible, budget, s.picked);
                Arrays.sort(s.picked, 0, budget);
                if (s.probe != null) s.probe.accept("indexer_top_k", layer, null, row, budget);
                long run = pool * keyBytes;
                for (int i = 0; i < budget; i++) {
                    long from = (long) s.picked[i] * run;
                    MemorySegment.copy(
                            keys, keysAt + from, pickedKeys, pickedKeysAt + i * run, run);
                    MemorySegment.copy(
                            values, valuesAt + from, pickedValues, pickedValuesAt + i * run, run);
                }
                int tail = cell + 1 - visible * pool, cells = budget * pool + tail;
                long tailFrom = (long) visible * run, tailTo = (long) budget * run;
                MemorySegment.copy(
                        keys,
                        keysAt + tailFrom,
                        pickedKeys,
                        pickedKeysAt + tailTo,
                        tail * keyBytes);
                MemorySegment.copy(
                        values,
                        valuesAt + tailFrom,
                        pickedValues,
                        pickedValuesAt + tailTo,
                        tail * keyBytes);
                FlashAttention.flashDecode(
                        rows == 1 && row == 0 ? s.q : s.q.slice(0, row, row + 1),
                        rows == 1 && row == 0
                                ? s.attentionOut
                                : s.attentionOut.slice(0, row, row + 1),
                        s.pickedKeys,
                        s.pickedValues,
                        null,
                        null,
                        c.numberOfHeads,
                        cells - 1,
                        0,
                        c.headSize,
                        kvDim,
                        kvMul,
                        scale,
                        0,
                        null,
                        s.decodeScratch);
            }
        }
    }

    private static void normAndRopeIndexQ(
            State s, Layer w, int headIdx, int row, int width, float eps, int lanes) {
        long at = (long) headIdx * width;
        Norms.rmsnorm(s.indexQ, at, s.indexQ, at, w.indexQNorm, width, eps);
        RoPE.applyNeox(s.indexQ, at, row, s.ropeCos, s.ropeSin, lanes);
    }

    /**
     * The indexer cache rows of a batch (qwen4exp.cpp:839): each cell stores its raw key, and the
     * last cell of a pool the pool's key beside it - the mean of the members' raw keys as the cache
     * holds them, normed and rotated to the first member's position (qwen4exp.cpp:862).
     */
    private void indexerKeys(State s, Layer w, int layer, int start, int rows) {
        Configuration c = configuration;
        int width = c.indexerKeyLength, pool = c.poolSize, lanes = weights.ropeHalf;
        MemoryView<MemorySegment> cache = s.indexCache[layer];
        MatMul.gemm(w.indexK, s.mixed, s.indexRaw, rows);
        if (s.probe != null) s.probe.accept("indexer_k_raw", layer, s.indexRaw, rows, width);
        Parallel.forLoop(
                rows,
                row ->
                        Convert.f32ToF16(
                                s.indexRaw,
                                (long) row * width,
                                cache,
                                (long) (start + row) * 2 * width,
                                width));
        for (int p = start / pool; p * pool + pool <= start + rows; p++) {
            Ops.fillInPlace(s.poolKey, 0, width, 0f);
            for (int member = 0; member < pool; member++) {
                Convert.f16ToF32(
                        cache, (long) (p * pool + member) * 2 * width, s.poolKey, width, width);
                Ops.addInPlace(s.poolKey, 0, s.poolKey, width, width);
            }
            Ops.multiplyInPlace(s.poolKey, 0, width, 1f / pool);
            Norms.rmsnorm(s.poolKey, 0, s.poolKey, 0, w.indexKNorm, width, c.rmsNormEps);
            fillRope(
                    s,
                    s.poolCos,
                    s.poolSin,
                    0,
                    s.cellPosition[p * pool * 3],
                    s.cellPosition[p * pool * 3 + 1],
                    s.cellPosition[p * pool * 3 + 2]);
            RoPE.applyNeox(s.poolKey, 0, 0, s.poolCos, s.poolSin, lanes);
            Convert.f32ToF16(
                    s.poolKey, 0, cache, (long) (p * pool + pool - 1) * 2 * width + width, width);
        }
        if (s.probe != null) s.probe.accept("indexer_k", layer, null, (start + rows) / pool, width);
    }

    /** Routed experts plus the gated shared expert (qwen4exp.cpp:1227). */
    private void moe(State s, Layer w, int layer, int rows) {
        Configuration c = configuration;
        int dim = c.embeddingLength, expertFfn = c.expertFeedForwardLength;
        MatMul.gemm(w.moeRouter, s.mixed, s.moeRouter, rows);
        if (s.probe != null)
            s.probe.accept("ffn_moe_logits", layer, s.moeRouter, rows, c.expertCount);
        Moe.softmaxSelectTopK(
                s.moeRouter,
                rows,
                c.expertCount,
                c.expertUsedCount,
                s.moeRowTopE,
                s.moeRowTopP,
                s.moeExpertCounts);
        Moe.dispatch(
                s.moeRouting,
                rows,
                dim,
                s.mixed,
                s.moeGather,
                s.moeDown,
                s.branch,
                null,
                (expert, n, gather, out) -> {
                    MatMul.gemm(w.moeExpertGate[expert], gather, s.moeHidden, n);
                    MatMul.gemm(w.moeExpertUp[expert], gather, s.moeHidden2, n);
                    Activations.siluMultiplyRows(s.moeHidden, s.moeHidden2, n, expertFfn);
                    MatMul.gemm(w.moeExpertDown[expert], s.moeHidden, out, n);
                });
        if (s.probe != null) {
            s.probe.accept("ffn_moe_topk", layer, null, rows, c.expertUsedCount);
            s.probe.accept("ffn_moe_out", layer, s.branch, rows, dim);
        }
        int shared = c.expertSharedFeedForwardLength;
        MatMul.gemm(w.moeSharedGate, s.mixed, s.sharedGate, rows);
        MatMul.gemm(w.moeSharedUp, s.mixed, s.sharedUp, rows);
        Activations.siluMultiplyRows(s.sharedGate, s.sharedUp, rows, shared);
        MatMul.gemm(w.moeSharedDown, s.sharedGate, s.moeDown, rows);
        if (rows == 1) addSharedExpertRow(s, w, 0, dim);
        else Parallel.forLoop(rows, row -> addSharedExpertRow(s, w, row, dim));
    }

    private static void addSharedExpertRow(State s, Layer w, int row, int dim) {
        long off = (long) row * dim;
        float sharedScale =
                Activations.sigmoid(Ops.dot(w.moeSharedInputGate, 0, s.mixed, off, dim));
        Ops.saxpyInPlace(s.branch, off, s.moeDown, off, dim, sharedScale);
    }

    /**
     * The draft block's input rows (qwen4exp.cpp:642-650): for every stream, the normed embedding
     * of the row's token beside that stream of the normed hidden {@code h}, through {@code
     * eh_proj}. Row 0 pairs with the one wide residual in {@code first}, row {@code r > 0} with row
     * {@code r - 1} of {@code rest}.
     */
    private void mtpInput(
            State s, int rows, MemoryView<MemorySegment> first, MemoryView<MemorySegment> rest) {
        Configuration c = configuration;
        int dim = c.embeddingLength, hc = c.hcCount;
        groupedNorm(s.normed, 0, first, 0, mtp.hiddenNorm, 1);
        if (rows > 1) groupedNorm(s.normed, 1, rest, 0, mtp.hiddenNorm, rows - 1);
        Parallel.forLoop(
                rows,
                row -> {
                    long concat = (long) row * hc * 2 * dim;
                    Norms.rmsnorm(
                            s.mtpConcat,
                            concat,
                            s.mtpEmbedding,
                            (long) row * dim,
                            mtp.embeddingNorm,
                            dim,
                            c.rmsNormEps);
                    for (int k = 0; k < hc; k++) {
                        long at = concat + (long) k * 2 * dim;
                        if (k > 0) Convert.copyF32(s.mtpConcat, concat, s.mtpConcat, at, dim);
                        Convert.copyF32(
                                s.normed, ((long) row * hc + k) * dim, s.mtpConcat, at + dim, dim);
                    }
                });
        MatMul.gemm(mtp.inputProjection, s.mtpConcat, s.mtpResidual, rows * hc);
        if (s.probe != null)
            s.probe.accept("mtp_eh_proj", mtpLayer(), s.mtpResidual, rows, c.wide());
    }

    /** The draft block itself (qwen4exp.cpp:652-660), over the rows in {@code mtpResidual}. */
    private void mtpBlock(State s, int start, int rows) {
        int layer = mtpLayer();
        Layer w = mtp.layer;
        mix(s, w.hcAttn, s.mtpResidual, 0, rows, layer);
        attention(s, w, layer, start, rows);
        combine(s, s.mtpResidual, rows, layer);
        mix(s, w.hcFfn, s.mtpResidual, 0, rows, layer);
        moe(s, w, layer, rows);
        if (s.probe != null)
            s.probe.accept("ffn_out", layer, s.branch, rows, configuration.embeddingLength);
        combine(s, s.mtpResidual, rows, layer);
        if (s.probe != null)
            s.probe.accept("h_nextn", layer, s.mtpResidual, rows, configuration.wide());
    }

    /** The cache slot and the block index of the draft block: the one after the trunk's. */
    private int mtpLayer() {
        return configuration.numberOfLayers;
    }

    /**
     * After the trunk: the draft block's own caches for the batch, so its prefix stays aligned with
     * every committed row. Row {@code p} pairs its token with the trunk's wide residual of row
     * {@code p - 1} (common/speculative.cpp:1947, "pair (h_p, x_{p+1}) at MTP pos p+1"), the first
     * row of a batch with the one the previous batch left, zero at position 0.
     */
    private void synchronizeMtp(State s, int start, int rows) {
        int wide = configuration.wide();
        if (s.probe != null) s.probe.accept("h_nextn", -1, s.residual, rows, wide);
        mtpInput(s, rows, s.pendingHidden, s.residual);
        Convert.copyF32(s.residual, (long) (rows - 1) * wide, s.pendingHidden, 0, wide);
        mtpBlock(s, start, rows);
    }

    /**
     * Fills {@code candidates[1..depth]} from the exact target seed in {@code candidates[0]}: each
     * step runs the draft block on the last token and the hidden before it, reads the next token
     * off the block's own head (qwen4exp.cpp:669-678), and hands its residual to the next step
     * (qwen4exp.cpp:662). The draft rows it leaves in the block's caches are overwritten when the
     * verified tokens are ingested.
     */
    void draft(State s, int depth, int[] candidates) {
        int position = s.position();
        Convert.copyF32(s.pendingHidden, 0, s.mtpHidden, 0, configuration.wide());
        for (int i = 1; i <= depth; i++) {
            draftStep(s, position + i - 1, candidates[i - 1]);
            candidates[i] = Ops.argmax(s.logits, 0, configuration.vocabularySize);
        }
    }

    /**
     * One draft step: {@code token} at cache cell {@code cell} beside the hidden in {@code
     * mtpHidden}, leaving the draft head's logits in {@code logits} and the block's residual in
     * {@code mtpHidden} for the next step.
     */
    void draftStep(State s, int cell, int token) {
        Configuration c = configuration;
        int dim = c.embeddingLength, wide = c.wide();
        int at = Math.addExact(cell, s.ropeDelta);
        fillRope(s, s.ropeCos, s.ropeSin, 0, at, at, at);
        Arrays.fill(s.cellPosition, cell * 3, cell * 3 + 3, at);
        Convert.copyToF32(mtp.tokenEmbedding, (long) token * dim, s.mtpEmbedding, 0, dim);
        mtpInput(s, 1, s.mtpHidden, null);
        mtpBlock(s, cell, 1);
        Convert.copyF32(s.mtpResidual, 0, s.mtpHidden, 0, wide);
        mix(s, mtp.head, s.mtpResidual, 0, 1, mtpLayer());
        MatMul.gemv(mtp.outputWeight, s.mixed, s.logits);
    }

    /** The draft head's logits of every row of the last batch, {@code [rows][vocabulary]}. */
    void draftLogitsAll(State state, MemoryView<MemorySegment> destination) {
        state.exclusively(
                () -> {
                    int rows = state.lastBatchSize();
                    mix(state, mtp.head, state.mtpResidual, 0, rows, mtpLayer());
                    MatMul.gemm(mtp.outputWeight, state.mixed, destination, rows);
                });
        Reference.reachabilityFence(this);
    }

    @Override
    public boolean speculationReady() {
        return mtp != null;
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
        SpeculationResult result =
                state.exclusively(
                        () -> {
                            int remaining = state.contextCapacity() - state.position();
                            int budget =
                                    constraints.maxOutputTokens() == Constraints.UNLIMITED
                                            ? remaining
                                            : Math.min(constraints.maxOutputTokens(), remaining);
                            return Qwen4ExpSpeculative.generate(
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
        Reference.reachabilityFence(this);
        return result;
    }

    /**
     * Returns a model sharing this trunk's weights with the vision tower of the {@code
     * mmproj-*.gguf} sidecar attached: image rows enter as embeddings at their 3D positions
     * (qwen4exp.cpp:480), and the PLE hashes each as the image token (llama-kv-cache.cpp:1204).
     *
     * <p>The sidecar borrows {@code arena}: close it once, after the model.
     */
    public Qwen4Exp withMedia(Path mmprojPath, Arena arena) throws IOException {
        Objects.requireNonNull(mmprojPath, "mmprojPath");
        Objects.requireNonNull(arena, "arena");
        try (FileChannel channel = FileChannel.open(mmprojPath, StandardOpenOption.READ)) {
            GGUF gguf = ModelLoader.readGguf(channel, mmprojPath.toString());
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
            return new Qwen4Exp(configuration, tokenizer, weights, tower, mtp);
        }
    }

    /**
     * Returns a model sharing this trunk's weights with the draft block of an {@code mtp-*.gguf}
     * sidecar attached: one more QSA attention block with its own token embedding, output head and
     * caches, which {@link #speculate} drafts with.
     */
    public Qwen4Exp withSpeculation(Path mtpPath, Arena arena) throws IOException {
        Objects.requireNonNull(mtpPath, "mtpPath");
        Objects.requireNonNull(arena, "arena");
        Configuration c = configuration;
        try (FileChannel channel = FileChannel.open(mtpPath, StandardOpenOption.READ)) {
            GGUF gguf = ModelLoader.readGguf(channel, mtpPath.toString());
            String arch = gguf.getValueOrDefault(String.class, "general.architecture", "");
            if (!ARCH.equals(arch))
                throw bad(mtpPath + " is not a Qwen4 draft sidecar: its architecture is " + arch);
            if (gguf.getValueOrDefault(int.class, ARCH + ".nextn_predict_layers", 0) != 1)
                throw bad(
                        mtpPath
                                + " carries no draft block (nextn_predict_layers is not 1): pass"
                                + " the mtp-*.gguf published beside the model");
            Configuration side = readConfiguration(gguf, c.vocabularySize);
            // the draft block reads the trunk's residual and shares its positions and caches' shape
            if (side.numberOfLayers != c.numberOfLayers
                    || side.embeddingLength != c.embeddingLength
                    || side.hcCount != c.hcCount
                    || side.hcLowRank != c.hcLowRank
                    || side.numberOfHeads != c.numberOfHeads
                    || side.numberOfKeyValueHeads != c.numberOfKeyValueHeads
                    || side.headSize != c.headSize
                    || side.ropeDimensionCount != c.ropeDimensionCount
                    || side.ropeTheta != c.ropeTheta
                    || !Arrays.equals(side.ropeDimensionSections, c.ropeDimensionSections)
                    || side.indexerHeadCount != c.indexerHeadCount
                    || side.indexerKeyLength != c.indexerKeyLength
                    || side.indexerTopK != c.indexerTopK
                    || side.expertCount != c.expertCount
                    || side.expertUsedCount != c.expertUsedCount
                    || side.expertFeedForwardLength != c.expertFeedForwardLength
                    || side.expertSharedFeedForwardLength != c.expertSharedFeedForwardLength)
                throw bad(mtpPath + " was made for a different checkpoint than this model");
            long[] ratios =
                    perLayer(
                            gguf, ARCH + ".attention.compress_ratios", c.numberOfLayers + 1, false);
            boolean indexed = ratios != null && ratios[c.numberOfLayers] > 0;
            // qwen4exp.cpp:835: one pool size for the whole model
            if (indexed && ratios[c.numberOfLayers] != c.poolSize)
                throw bad(
                        "the draft block pools "
                                + ratios[c.numberOfLayers]
                                + " cells where the model pools "
                                + c.poolSize);
            Map<String, MemoryView<MemorySegment>> t =
                    ModelLoader.loadTensors(channel, gguf, arena);
            int dim = c.embeddingLength;
            String block = "blk." + c.numberOfLayers + ".";
            MemoryView<MemorySegment> embedding = ModelLoader.require(t, "token_embd.weight");
            requireShape(embedding, "token_embd.weight", c.vocabularySize, dim);
            MemoryView<MemorySegment> output =
                    ModelLoader.find(t, "output.weight").orElse(embedding);
            requireShape(output, "output.weight", c.vocabularySize, dim);
            Mtp loaded =
                    new Mtp(
                            loadLayer(t, c, block, false, indexed, false),
                            embedding,
                            output,
                            shaped(t, block + "nextn.eh_proj.weight", dim, 2L * dim),
                            shapedF32(t, block + "nextn.enorm.weight", dim),
                            streams(t, block + "nextn.hnorm.weight", c),
                            headMixer(t, c, block + "nextn.hc_head"));
            return new Qwen4Exp(c, tokenizer, weights, vision, loaded);
        }
    }

    @Override
    public MemoryView<?> logits(State state, int output) {
        MemoryView<?> result =
                state.exclusively(
                        () -> {
                            if (output < 0 || output >= state.outputCount())
                                throw new IllegalArgumentException(
                                        "output "
                                                + output
                                                + " outside [0,"
                                                + state.outputCount()
                                                + ")");
                            int row = state.lastBatchSize() - state.outputCount() + output;
                            mix(state, weights.hcHead, state.residual, row, 1, -1);
                            MatMul.gemv(weights.outputWeight, state.mixed, state.logits);
                            return state.logits;
                        });
        Reference.reachabilityFence(this);
        return result;
    }

    /** The logits of every retained row of the last batch, {@code [rows][vocabulary]}. */
    void logitsAll(State state, MemoryView<MemorySegment> destination) {
        state.exclusively(
                () -> {
                    int rows = state.outputCount();
                    mix(
                            state,
                            weights.hcHead,
                            state.residual,
                            state.lastBatchSize() - rows,
                            rows,
                            -1);
                    MatMul.gemm(weights.outputWeight, state.mixed, destination, rows);
                });
        Reference.reachabilityFence(this);
    }

    /** Where a test reads the graph tensors llama.cpp names (qwen4exp.cpp's {@code cb} calls). */
    interface Probe {
        void accept(String name, int layer, MemoryView<MemorySegment> rows, int count, int width);
    }

    /**
     * The hyperparameters as the GGUF states them, checked the way {@code
     * llama_model_qwen4exp::load_arch_hparams} checks them (qwen4exp.cpp:26).
     *
     * @param isRecurrent per layer: a Gated DeltaNet layer ({@code true}) or full attention
     * @param compressRatios per layer: the QSA pool size, {@code 0} for dense attention
     * @param poolSize the one pool size every QSA layer shares, {@code 0} with no QSA layer
     * @param pleLayer the one layer that takes the n-gram hash embeddings, {@code -1} for none
     */
    public record Configuration(
            int embeddingLength,
            int numberOfLayers,
            int numberOfHeads,
            int numberOfKeyValueHeads,
            int headSize,
            int vocabularySize,
            int maxContextLength,
            float rmsNormEps,
            float ropeTheta,
            int ropeDimensionCount,
            int[] ropeDimensionSections,
            boolean[] isRecurrent,
            int ssmInnerSize,
            int ssmGroupCount,
            int ssmTimeStepRank,
            int ssmStateSize,
            int ssmConvKernel,
            int hcCount,
            int hcLowRank,
            int indexerHeadCount,
            int indexerKeyLength,
            int indexerTopK,
            int[] compressRatios,
            int poolSize,
            int pleLayer,
            int pleNgramSize,
            int pleHeadsPerNgram,
            int pleConvKernel,
            int pleEosToken,
            int pleImageToken,
            int pleHeadDim,
            long[] pleMultipliers,
            int[] pleHeadOffsets,
            int[] pleHeadVocabSizes,
            int expertCount,
            int expertUsedCount,
            int expertFeedForwardLength,
            int expertSharedFeedForwardLength)
            implements ContextConfiguration {

        /** The hyper-connected residual: {@code hc} streams of {@code n_embd} (qwen4exp.cpp:54). */
        int wide() {
            return hcCount * embeddingLength;
        }

        int queryDim() {
            return numberOfHeads * headSize;
        }

        int kvDim() {
            return numberOfKeyValueHeads * headSize;
        }

        /** {@code 2 * key_dim + value_dim} (qwen4exp.cpp:281). */
        int convChannels() {
            return 2 * ssmGroupCount * ssmStateSize + ssmTimeStepRank * ssmStateSize;
        }

        int pleHeads() {
            return pleLayer < 0 ? 0 : (pleNgramSize - 1) * pleHeadsPerNgram;
        }

        int pleHistoryRows() {
            return (pleConvKernel - 1) * pleNgramSize;
        }

        /** What an embedding row hashes as (qwen4exp.cpp:118). */
        int pleEmbeddingToken() {
            return pleImageToken != 0 ? pleImageToken : pleEosToken;
        }

        /**
         * How many leading positions QSA attends densely: rank {@code r} sees {@code (r+1)/pool}
         * pools and the budget holds {@code topK/pool} (qwen4exp.cpp:885).
         */
        int denseRows() {
            return poolSize == 0 ? Integer.MAX_VALUE : indexerTopK + poolSize - 1;
        }
    }

    /** Rows {@code [first, first + rows)} of a projection: one of two that share a matmul. */
    record Rows(MemoryView<MemorySegment> weight, int first, int rows) {
        void apply(
                MemoryView<MemorySegment> a,
                int aStride,
                MemoryView<MemorySegment> c,
                long cOffset,
                int cStride,
                int n,
                int k) {
            MatMul.mm(weight, (long) first * k, k, a, 0, aStride, c, cOffset, cStride, rows, n, k);
        }
    }

    /** One hyper-connection module: per-stream gammas, the low-rank gate, the scatter rows. */
    record Mixer(
            MemoryView<MemorySegment>[] norm,
            Rows down,
            Rows inject,
            MemoryView<MemorySegment> up) {}

    /** One block; the fields of the other attention kind, and of a non-PLE layer, are null. */
    record Layer(
            Mixer hcAttn,
            Mixer hcFfn,
            MemoryView<MemorySegment> attnQ,
            MemoryView<MemorySegment> attnK,
            MemoryView<MemorySegment> attnV,
            MemoryView<MemorySegment> attnOutput,
            MemoryView<MemorySegment> attnQNorm,
            MemoryView<MemorySegment> attnKNorm,
            MemoryView<MemorySegment> indexQ,
            MemoryView<MemorySegment> indexK,
            MemoryView<MemorySegment> indexQNorm,
            MemoryView<MemorySegment> indexKNorm,
            Rows qkv,
            Rows z,
            Rows beta,
            Rows alpha,
            MemoryView<MemorySegment> ssmConv1d,
            MemoryView<MemorySegment> ssmDtBias,
            MemoryView<MemorySegment> ssmA,
            MemoryView<MemorySegment> ssmNorm,
            MemoryView<MemorySegment> ssmOut,
            MemoryView<MemorySegment> pleKey,
            MemoryView<MemorySegment> pleValue,
            MemoryView<MemorySegment>[] pleNormKey,
            MemoryView<MemorySegment>[] pleNormQuery,
            MemoryView<MemorySegment>[] pleNormConv,
            MemoryView<MemorySegment> pleConv1d,
            MemoryView<MemorySegment> moeRouter,
            MemoryView<MemorySegment>[] moeExpertGate,
            MemoryView<MemorySegment>[] moeExpertUp,
            MemoryView<MemorySegment>[] moeExpertDown,
            MemoryView<MemorySegment> moeSharedGate,
            MemoryView<MemorySegment> moeSharedUp,
            MemoryView<MemorySegment> moeSharedDown,
            MemoryView<MemorySegment> moeSharedInputGate) {}

    /**
     * The draft block of the sidecar (qwen4exp.cpp:324-333): block {@code n_layer} with its {@code
     * nextn} projections, and the sidecar's own embedding and output head.
     */
    record Mtp(
            Layer layer,
            MemoryView<MemorySegment> tokenEmbedding,
            MemoryView<MemorySegment> outputWeight,
            MemoryView<MemorySegment> inputProjection,
            MemoryView<MemorySegment> embeddingNorm,
            MemoryView<MemorySegment>[] hiddenNorm,
            Mixer head) {}

    public record Weights(
            MemoryView<MemorySegment> tokenEmbedding,
            MemoryView<MemorySegment> outputWeight,
            Mixer hcHead,
            MemoryView<MemorySegment> pleTable,
            float pleTableScale,
            Layer[] layers,
            RoPE.Schedule rope,
            int ropeHalf) {}

    public static final class State extends ContextState {
        final MemoryView<MemorySegment> residual, normed, gate, low, mixed, branch, logits;
        final MemoryView<MemorySegment> packedQ, q, k, v, attentionGate, attentionOut;
        final MemoryView<MemorySegment> ropeCos, ropeSin, poolCos, poolSin;
        final MemoryView<MemorySegment> indexRaw, poolKey;
        final MemoryView<MemorySegment> indexQ, indexScore, rowScore;
        final MemoryView<MemorySegment> pickedKeys, pickedValues;
        final float[] score;
        final int[] picked;
        final int scoreRows;
        final MemoryView<MemorySegment> ssmQkv, convOut, qGroup, kGroup, ssmQ, ssmK, ssmV;
        final MemoryView<MemorySegment> z, alpha, betaProjection, ssmGate, ssmBeta;
        final MemoryView<MemorySegment> ssmOutput, ssmTmp, ssmSk, ssmDelta;
        final MemoryView<MemorySegment> pleEmbedding, plePadded, pleTaps, pleHistory;
        final FlashAttention.DecodeScratch decodeScratch =
                new FlashAttention.DecodeScratch(memoryArena());
        final MemoryView<MemorySegment>[] keyCache, valueCache, indexCache;
        final MemoryView<MemorySegment>[] convState, recurrentState;
        final MemoryView<MemorySegment> moeRouter, moeGather, moeDown, moeHidden, moeHidden2;
        final MemoryView<MemorySegment> sharedGate, sharedUp;
        final int[] moeExpertCounts, moeRowTopE, rowToken, rowPosition, pleRows;
        final float[] moeRowTopP, inject;
        final float[][] ropeAngles;
        final Moe.Routing moeRouting;

        /** The last {@code ngram - 1} tokens before the frontier, oldest first; -1 for none. */
        final int[] history;

        final long[] pleCtx;

        /** The 3D position of every cell: a pooled key rotates to its first member's. */
        final int[] cellPosition;

        /** The draft block's rows, null without a sidecar. */
        final MemoryView<MemorySegment> mtpEmbedding, mtpConcat, mtpResidual, mtpHidden;

        /** The trunk's wide residual at the last position: the next draft row pairs with it. */
        final MemoryView<MemorySegment> pendingHidden;

        Qwen4ExpSpeculative.Scratch specScratch;

        MemoryAllocator<MemorySegment> specArena() {
            return memoryArena();
        }

        int ropeDelta;
        Probe probe;

        @SuppressWarnings("unchecked")
        State(
                Configuration c,
                Weights weights,
                Mtp mtp,
                int contextCapacity,
                int batchCapacity,
                MemoryArena<MemorySegment> arena,
                boolean ownsArena) {
            super(contextCapacity, batchCapacity, arena, ownsArena);
            if (contextCapacity > c.maxContextLength)
                throw new IllegalArgumentException(
                        "contextCapacity " + contextCapacity + " exceeds " + c.maxContextLength);
            var a = memoryArena();
            int b = batchCapacity, dim = c.embeddingLength, wide = c.wide();
            int qd = c.queryDim(), kvd = c.kvDim();
            int hd = c.ssmStateSize, heads = c.ssmTimeStepRank, channels = c.convChannels();
            residual = Views.allocateF32(a, b, wide);
            normed = Views.allocateF32(a, b, wide);
            gate = Views.allocateF32(a, b, wide);
            low = Views.allocateF32(a, b, c.hcLowRank + c.hcCount);
            mixed = Views.allocateF32(a, b, dim);
            branch = Views.allocateF32(a, b, dim);
            logits = Views.allocateF32(a, 1, c.vocabularySize);
            inject = new float[b * c.hcCount];
            packedQ = Views.allocateF32(a, b, 2 * qd);
            q = Views.allocateF32(a, b, qd);
            k = Views.allocateF32(a, b, kvd);
            v = Views.allocateF32(a, b, kvd);
            attentionGate = Views.allocateF32(a, b, qd);
            attentionOut = Views.allocateF32(a, b, qd);
            int lanes = c.ropeDimensionCount / 2;
            ropeCos = Views.allocateF32(a, b, lanes);
            ropeSin = Views.allocateF32(a, b, lanes);
            poolCos = Views.allocateF32(a, 1, lanes);
            poolSin = Views.allocateF32(a, 1, lanes);
            ropeAngles = new float[3][lanes];
            rowToken = new int[b];
            rowPosition = new int[b * 3];
            indexRaw = Views.allocateF32(a, b, c.indexerKeyLength);
            poolKey = Views.allocateF32(a, 2, c.indexerKeyLength);
            // the selection scratch, only when the context can outgrow the dense prefix
            int pools = c.poolSize == 0 ? 0 : contextCapacity / c.poolSize;
            if (c.poolSize > 0 && contextCapacity > c.denseRows()) {
                int budget = c.indexerTopK / c.poolSize, heads2 = c.indexerHeadCount;
                scoreRows = Math.clamp((4 << 20) / ((long) heads2 * pools), 1, b);
                indexQ = Views.allocateF32(a, b, (long) heads2 * c.indexerKeyLength);
                indexScore = Views.allocateF32(a, (long) scoreRows * heads2, pools);
                rowScore = Views.allocateF32(a, pools);
                pickedKeys = Views.allocateF16(a, c.indexerTopK + c.poolSize, kvd);
                pickedValues = Views.allocateF16(a, c.indexerTopK + c.poolSize, kvd);
                score = new float[pools];
                picked = new int[budget];
            } else {
                scoreRows = 0;
                indexQ = indexScore = rowScore = pickedKeys = pickedValues = null;
                score = null;
                picked = null;
            }
            ssmQkv = Views.allocateF32(a, b, channels);
            convOut = Views.allocateF32(a, b, channels);
            qGroup = Views.allocateF32(a, b, c.ssmGroupCount, hd);
            kGroup = Views.allocateF32(a, b, c.ssmGroupCount, hd);
            ssmQ = Views.allocateF32(a, b, heads, hd);
            ssmK = Views.allocateF32(a, b, heads, hd);
            ssmV = Views.allocateF32(a, b, heads, hd);
            z = Views.allocateF32(a, b, c.ssmInnerSize);
            alpha = Views.allocateF32(a, b, heads);
            betaProjection = Views.allocateF32(a, b, heads);
            ssmGate = Views.allocateF32(a, b, heads);
            ssmBeta = Views.allocateF32(a, b, heads);
            ssmOutput = Views.allocateF32(a, b, heads, hd);
            ssmTmp = Views.allocateF32(a, b, c.ssmInnerSize);
            ssmSk = Views.allocateF32(a, heads, hd);
            ssmDelta = Views.allocateF32(a, heads, hd);
            int n = c.numberOfLayers;
            // the draft block's caches take the slot after the trunk's
            keyCache = new MemoryView[n + 1];
            valueCache = new MemoryView[n + 1];
            indexCache = new MemoryView[n + 1];
            if (mtp != null) {
                keyCache[n] = Views.allocateF16(a, contextCapacity, kvd);
                valueCache[n] = Views.allocateF16(a, contextCapacity, kvd);
                if (mtp.layer.indexK != null)
                    indexCache[n] = Views.allocateF16(a, contextCapacity, 2L * c.indexerKeyLength);
                mtpEmbedding = Views.allocateF32(a, b, dim);
                mtpConcat = Views.allocateF32(a, (long) b * c.hcCount, 2L * dim);
                // one row per stream: eh_proj maps every stream on its own
                mtpResidual = Views.allocateF32(a, (long) b * c.hcCount, dim);
                mtpHidden = Views.allocateF32(a, 1, wide);
                pendingHidden = Views.allocateF32(a, 1, wide);
            } else {
                mtpEmbedding = mtpConcat = mtpResidual = mtpHidden = pendingHidden = null;
            }
            convState = new MemoryView[n];
            recurrentState = new MemoryView[n];
            for (int l = 0; l < n; l++) {
                if (c.isRecurrent[l]) {
                    convState[l] = Views.allocateF32(a, c.ssmConvKernel - 1, channels);
                    recurrentState[l] = Views.allocateF32(a, heads, hd, hd);
                } else {
                    keyCache[l] = Views.allocateF16(a, contextCapacity, kvd);
                    valueCache[l] = Views.allocateF16(a, contextCapacity, kvd);
                    // raw key | pooled key, as llama.cpp rows them (qwen4exp.cpp:81)
                    if (c.compressRatios[l] > 0)
                        indexCache[l] =
                                Views.allocateF16(a, contextCapacity, 2L * c.indexerKeyLength);
                }
            }
            cellPosition = new int[contextCapacity * 3];
            if (c.pleLayer >= 0) {
                int heads2 = c.pleHeads(), hist = c.pleHistoryRows();
                pleRows = new int[b * heads2];
                pleEmbedding = Views.allocateF32(a, b, (long) heads2 * c.pleHeadDim);
                plePadded = Views.allocateF32(a, (long) hist + b, wide);
                pleHistory = Views.allocateF32(a, hist, wide);
                // [channel][tap] in the file, one row of per-channel weights per tap here
                pleTaps = Views.allocateF32(a, c.pleConvKernel, wide);
                MemoryView<MemorySegment> taps = weights.layers[c.pleLayer].pleConv1d;
                Convert.copyToF32(taps, 0, plePadded, 0, wide * c.pleConvKernel);
                Ops.transposeCopy(plePadded, wide, c.pleConvKernel, pleTaps);
                history = new int[c.pleNgramSize - 1];
                pleCtx = new long[c.pleNgramSize];
            } else {
                pleRows = null;
                pleEmbedding = plePadded = pleHistory = pleTaps = null;
                history = new int[0];
                pleCtx = null;
            }
            int topK = c.expertUsedCount;
            moeRouter = Views.allocateF32(a, b, c.expertCount);
            moeGather = Views.allocateF32(a, b, dim);
            moeDown = Views.allocateF32(a, b, dim);
            moeHidden = Views.allocateF32(a, b, c.expertFeedForwardLength);
            moeHidden2 = Views.allocateF32(a, b, c.expertFeedForwardLength);
            sharedGate = Views.allocateF32(a, b, c.expertSharedFeedForwardLength);
            sharedUp = Views.allocateF32(a, b, c.expertSharedFeedForwardLength);
            moeExpertCounts = new int[c.expertCount];
            moeRowTopE = new int[b * topK];
            moeRowTopP = new float[b * topK];
            moeRouting = new Moe.Routing(moeRowTopE, moeRowTopP, moeExpertCounts, topK);
            clearHistory(); // the recurrent state starts at zero whatever the arena hands out
        }

        private void advance(Batch batch) {
            advanceContext(batch.count(), batch.outputs());
        }

        @Override
        protected void clearHistory() {
            ropeDelta = 0;
            Arrays.fill(history, -1);
            for (MemoryView<MemorySegment> state : convState) zero(state);
            for (MemoryView<MemorySegment> state : recurrentState) zero(state);
            zero(pleHistory);
            zero(pendingHidden);
        }

        private static void zero(MemoryView<MemorySegment> view) {
            if (view != null) Ops.fillInPlace(view, 0, Math.toIntExact(view.logicalSize()), 0f);
        }
    }

    public static Qwen4Exp loadModel(Path path, Arena arena) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            GGUF gguf = ModelLoader.readGguf(channel, path.toString());
            return loadModel(channel, gguf, arena, null);
        }
    }

    public static Qwen4Exp loadModel(
            FileChannel channel, GGUF gguf, Arena arena, Tokenizer tokenizer) throws IOException {
        if (tokenizer == null)
            tokenizer = GGUFTokenizerLoader.createBuilderWithBuiltins().build().fromGGUF(gguf);
        Configuration config = readConfiguration(gguf, tokenizer.vocabulary().size());
        Map<String, MemoryView<MemorySegment>> tensors =
                ModelLoader.loadTensors(channel, gguf, arena);
        return new Qwen4Exp(config, tokenizer, loadWeights(tensors, config));
    }

    static final String ARCH = "qwen4exp";

    private static IllegalArgumentException bad(String message) {
        return new IllegalArgumentException("Qwen4: " + message);
    }

    private static int positive(GGUF gguf, String key) {
        if (!gguf.containsKey(key)) throw bad("missing " + key);
        long value = integer(gguf.getValue(Object.class, key), key);
        // qwen4exp.cpp:10 qwen4exp_require_nonzero
        if (value <= 0 || value > Integer.MAX_VALUE)
            throw bad(key + " must be greater than zero, got " + value);
        return (int) value;
    }

    private static long integer(Object value, String key) {
        if (value instanceof Number number && !(value instanceof Float || value instanceof Double))
            return number.longValue();
        throw bad(key + " is not an integer");
    }

    /** An integer or boolean array, or null when the key is absent or holds a scalar. */
    private static long[] array(GGUF gguf, String key) {
        if (!gguf.containsKey(key)) return null;
        Object value = gguf.getValue(Object.class, key);
        if (value instanceof long[] longs) return longs.clone();
        if (value instanceof int[] ints) return Arrays.stream(ints).asLongStream().toArray();
        if (value instanceof short[] shorts) {
            long[] out = new long[shorts.length];
            for (int i = 0; i < out.length; i++) out[i] = shorts[i];
            return out;
        }
        if (value instanceof byte[] bytes) {
            long[] out = new long[bytes.length];
            for (int i = 0; i < out.length; i++) out[i] = bytes[i];
            return out;
        }
        if (value instanceof boolean[] flags) {
            long[] out = new long[flags.length];
            for (int i = 0; i < out.length; i++) out[i] = flags[i] ? 1 : 0;
            return out;
        }
        return null;
    }

    /** A per-layer value stored once or as an array of at least {@code n} (get_key_or_arr). */
    private static long[] perLayer(GGUF gguf, String key, int n, boolean required) {
        long[] values = array(gguf, key);
        if (values == null) {
            if (!gguf.containsKey(key)) {
                if (required) throw bad("missing " + key);
                return null;
            }
            values = new long[n];
            Arrays.fill(values, integer(gguf.getValue(Object.class, key), key));
        }
        if (values.length < n)
            throw bad(key + " has " + values.length + " entries, but " + n + " are required");
        return values;
    }

    static Configuration readConfiguration(GGUF gguf, int vocabularySize) {
        String arch = gguf.getString("general.architecture");
        if (!arch.equals(ARCH)) throw bad("unsupported architecture '" + arch + "'");
        String p = ARCH + ".";
        int nextn = gguf.getValueOrDefault(int.class, p + "nextn_predict_layers", 0);
        if (nextn < 0 || nextn > 1)
            throw bad("unsupported " + p + "nextn_predict_layers=" + nextn + " (expected 0 or 1)");
        int stored = positive(gguf, p + "block_count");
        int layers = stored - nextn;
        int context = positive(gguf, p + "context_length");
        int dim = positive(gguf, p + "embedding_length");
        int heads = positive(gguf, p + "attention.head_count");
        int kvHeads = positive(gguf, p + "attention.head_count_kv");
        if (layers <= 0 || vocabularySize <= 0) throw bad("invalid core dimensions");
        int headSize = gguf.getValueOrDefault(int.class, p + "attention.key_length", dim / heads);
        int valueSize = gguf.getValueOrDefault(int.class, p + "attention.value_length", headSize);
        if (!gguf.containsKey(p + "attention.layer_norm_rms_epsilon"))
            throw bad("missing " + p + "attention.layer_norm_rms_epsilon");
        float eps = gguf.getValue(float.class, p + "attention.layer_norm_rms_epsilon");
        float theta = gguf.getValueOrDefault(float.class, p + "rope.freq_base", 10_000f);
        int ropeDim = gguf.getValueOrDefault(int.class, p + "rope.dimension_count", headSize);
        long[] sections = array(gguf, p + "rope.dimension_sections");
        if (sections == null) throw bad("missing " + p + "rope.dimension_sections");
        long sectionTotal = 0;
        for (long section : sections) {
            if (section < 0) throw bad("invalid RoPE dimension sections");
            sectionTotal += section;
        }
        // qwen4exp.cpp:464 and the attention kernels' own preconditions
        if (heads % kvHeads != 0
                || headSize <= 0
                || valueSize != headSize
                || ropeDim <= 0
                || (ropeDim & 1) != 0
                || ropeDim > headSize
                || sections.length < 4
                || sectionTotal != ropeDim / 2
                || !(eps > 0f)
                || !Float.isFinite(eps)
                || !(theta > 0f)
                || !Float.isFinite(theta)) throw bad("inconsistent attention metadata");

        // qwen4exp.cpp:33-42
        int convKernel = positive(gguf, p + "ssm.conv_kernel");
        int inner = positive(gguf, p + "ssm.inner_size");
        int stateSize = positive(gguf, p + "ssm.state_size");
        int rank = positive(gguf, p + "ssm.time_step_rank");
        int groups = positive(gguf, p + "ssm.group_count");
        // qwen4exp.cpp:1112, and the group expansion of the delta kernel
        if ((long) stateSize * rank != inner || rank % groups != 0)
            throw bad(
                    "inconsistent SSM metadata: state_size "
                            + stateSize
                            + " x time_step_rank "
                            + rank
                            + " must equal inner_size "
                            + inner
                            + ", in whole groups of "
                            + groups);

        // qwen4exp.cpp:45-54
        if (!gguf.containsKey(p + "hyper_connection.count"))
            throw bad("missing " + p + "hyper_connection.count");
        long hc = integer(gguf.getValue(Object.class, p + "hyper_connection.count"), "count");
        if (hc <= 1 || hc > Integer.MAX_VALUE)
            throw bad(p + "hyper_connection.count must be greater than one, got " + hc);
        int lowRank = positive(gguf, p + "hyper_connection.low_rank");

        // qwen4exp.cpp:56-79
        int indexHeads = positive(gguf, p + "attention.indexer.head_count");
        int indexKey = positive(gguf, p + "attention.indexer.key_length");
        int topK = positive(gguf, p + "attention.indexer.top_k");
        long[] ratios = perLayer(gguf, p + "attention.compress_ratios", stored, false);
        int[] compress = new int[layers];
        int pool = 0;
        for (int il = 0; il < stored && ratios != null; il++) {
            long r = ratios[il];
            if (r == 0) continue;
            if (r < 0 || r > Integer.MAX_VALUE) throw bad("invalid compress ratio " + r);
            if (pool != 0 && r != pool)
                throw bad("QSA layers must share one compress ratio, got " + pool + " and " + r);
            pool = (int) r;
            if (il < layers) compress[il] = pool;
        }
        if (pool == 1 || (pool > 0 && topK % pool != 0))
            throw bad(
                    "QSA needs a compress ratio above 1 that divides the budget, got "
                            + pool
                            + " and "
                            + topK);
        if (indexKey < ropeDim) throw bad("indexer key length " + indexKey + " below RoPE width");

        // qwen4exp.cpp:85-149
        int pleLayer = -1, gram = 0, perGram = 0, pleKernel = 0, pleEos = 0, pleImage = 0;
        int pleDim = 0;
        long[] multipliers = new long[0];
        int[] offsets = new int[0], vocabs = new int[0];
        long[] pleLayers = array(gguf, p + "ple.layers");
        if (pleLayers != null && pleLayers.length > 0) {
            if (pleLayers.length != 1)
                throw bad(
                        p
                                + "ple.layers lists "
                                + pleLayers.length
                                + " layers, but only one PLE layer is supported");
            if (pleLayers[0] < 0 || pleLayers[0] >= stored)
                throw bad("PLE layer " + pleLayers[0] + " is out of range");
            pleLayer = (int) pleLayers[0];
            for (String key :
                    new String[] {"ple.ngram_size", "ple.heads_per_ngram", "ple.eos_token_id"})
                if (!gguf.containsKey(p + key)) throw bad("missing " + p + key);
            gram = gguf.getValue(int.class, p + "ple.ngram_size");
            perGram = gguf.getValue(int.class, p + "ple.heads_per_ngram");
            pleEos = gguf.getValue(int.class, p + "ple.eos_token_id");
            pleImage = gguf.getValueOrDefault(int.class, p + "ple.image_token_id", 0);
            pleKernel = positive(gguf, p + "ple.conv_kernel");
            pleDim = positive(gguf, p + "embedding_length_per_layer_input");
            if (gram < 2 || gram > MAX_PLE_NGRAM)
                throw bad("PLE n-gram size " + gram + " is out of range");
            long pleHeads = (long) (gram - 1) * perGram;
            if (pleHeads <= 0 || pleHeads > MAX_PLE_HEADS)
                throw bad("PLE head count " + pleHeads + " is out of range");
            multipliers = atLeast(gguf, p + "ple.layer_multipliers", gram);
            long[] headOffsets = atLeast(gguf, p + "ple.head_offsets", (int) pleHeads);
            long[] headVocabs = atLeast(gguf, p + "ple.head_vocab_sizes", (int) pleHeads);
            offsets = new int[(int) pleHeads];
            vocabs = new int[(int) pleHeads];
            for (int h = 0; h < pleHeads; h++) {
                if (headVocabs[h] <= 0
                        || headOffsets[h] < 0
                        || headOffsets[h] > Integer.MAX_VALUE
                        || headVocabs[h] > Integer.MAX_VALUE
                        || headOffsets[h] + headVocabs[h] > Integer.MAX_VALUE)
                    throw bad("PLE head " + h + " range does not fit the int32 row index");
                offsets[h] = (int) headOffsets[h];
                vocabs[h] = (int) headVocabs[h];
            }
        }

        // qwen4exp.cpp:151-159: an explicit mask, else every interval-th layer is full attention
        boolean[] recurrent = new boolean[layers];
        long[] mask = perLayer(gguf, p + "attention.recurrent_layers", stored, false);
        if (mask != null) {
            for (int i = 0; i < layers; i++) recurrent[i] = mask[i] != 0;
        } else {
            long interval = 4;
            if (gguf.containsKey(p + "full_attention_interval"))
                interval = positive(gguf, p + "full_attention_interval");
            for (int i = 0; i < layers; i++) recurrent[i] = (i + 1) % interval != 0;
        }
        // qwen4exp.cpp:161: the PLE conv history is a row of the recurrent cache
        if (pleLayer >= layers || (pleLayer >= 0 && !recurrent[pleLayer]))
            throw bad("PLE layer " + pleLayer + " is not a linear attention layer");
        for (int i = 0; i < layers; i++)
            if (recurrent[i] && compress[i] != 0)
                throw bad("layer " + i + " has a compress ratio but is not a full attention layer");

        int expertCount = gguf.getValueOrDefault(int.class, p + "expert_count", 0);
        int expertUsed = gguf.getValueOrDefault(int.class, p + "expert_used_count", 0);
        if (expertCount <= 0)
            throw bad(
                    "this checkpoint has a dense feed-forward (expert_count 0); only the"
                            + " mixture-of-experts layout of Qwen4-35B-A3B is ported");
        if (expertUsed <= 0 || expertUsed > expertCount)
            throw bad("expert_used_count " + expertUsed + " outside 1.." + expertCount);
        long[] expertFfn = perLayer(gguf, p + "expert_feed_forward_length", stored, true);
        for (long width : expertFfn)
            if (width != expertFfn[0] || width <= 0 || width > Integer.MAX_VALUE)
                throw bad("expert_feed_forward_length must be one positive width for all layers");
        int sharedFfn = positive(gguf, p + "expert_shared_feed_forward_length");
        if (gguf.getValueOrDefault(int.class, p + "vocab_size", vocabularySize) != vocabularySize)
            throw bad("tokenizer vocabulary does not match model");
        try {
            Math.multiplyExact(Math.multiplyExact(2, heads), headSize);
            Math.multiplyExact((int) hc, dim);
            Math.addExact(inner, Math.multiplyExact(2, Math.multiplyExact(groups, stateSize)));
            Math.multiplyExact(indexHeads, indexKey);
            Math.multiplyExact(Math.multiplyExact(Math.max(gram - 1, 0), perGram), pleDim);
        } catch (ArithmeticException overflow) {
            throw new IllegalArgumentException("Qwen4: model dimensions overflow", overflow);
        }
        return new Configuration(
                dim,
                layers,
                heads,
                kvHeads,
                headSize,
                vocabularySize,
                context,
                eps,
                theta,
                ropeDim,
                new int[] {(int) sections[0], (int) sections[1], (int) sections[2]},
                recurrent,
                inner,
                groups,
                rank,
                stateSize,
                convKernel,
                (int) hc,
                lowRank,
                indexHeads,
                indexKey,
                topK,
                compress,
                pool,
                pleLayer,
                gram,
                perGram,
                pleKernel,
                pleEos,
                pleImage,
                pleDim,
                multipliers,
                offsets,
                vocabs,
                expertCount,
                expertUsed,
                (int) expertFfn[0],
                sharedFfn);
    }

    /** qwen4exp.cpp:17 qwen4exp_require_arr_len. */
    private static long[] atLeast(GGUF gguf, String key, int n) {
        long[] values = array(gguf, key);
        int have = values == null ? 0 : values.length;
        if (have < n)
            throw bad(key + " has " + have + " entries, but at least " + n + " are required");
        return values;
    }

    static Weights loadWeights(Map<String, MemoryView<MemorySegment>> tensors, Configuration c) {
        int dim = c.embeddingLength;
        MemoryView<MemorySegment> embedding = ModelLoader.require(tensors, "token_embd.weight");
        requireShape(embedding, "token_embd.weight", c.vocabularySize, dim);
        MemoryView<MemorySegment> output =
                ModelLoader.find(tensors, "output.weight").orElse(embedding);
        requireShape(output, "output.weight", c.vocabularySize, dim);
        MemoryView<MemorySegment> table = null;
        float tableScale = 1f;
        if (c.pleLayer >= 0) {
            String name = "per_layer_token_embd.weight";
            table = ModelLoader.require(tensors, name);
            Shape shape = table.dataType().logicalShape(table.shape());
            long needed = 0;
            for (int h = 0; h < c.pleHeads(); h++)
                needed = Math.max(needed, (long) c.pleHeadOffsets[h] + c.pleHeadVocabSizes[h]);
            if (shape.flatRank() != 2 || shape.flatAt(1) != c.pleHeadDim)
                throw bad(name + " expected [rows, " + c.pleHeadDim + "] but was " + shape);
            // qwen4exp.cpp:209
            if (shape.flatAt(0) < needed)
                throw bad(
                        name
                                + " has "
                                + shape.flatAt(0)
                                + " rows, too few for the PLE head ranges ("
                                + needed
                                + ")");
            var scale = ModelLoader.findF32(tensors, "per_layer_token_embd.scale");
            if (scale.isPresent()) tableScale = Views.getFloat(scale.get(), 0, "ple scale");
        }
        Layer[] layers = new Layer[c.numberOfLayers];
        for (int i = 0; i < layers.length; i++)
            layers[i] =
                    loadLayer(
                            tensors,
                            c,
                            "blk." + i + ".",
                            c.isRecurrent[i],
                            c.compressRatios[i] > 0,
                            i == c.pleLayer);
        Mixer head = headMixer(tensors, c, "output_hc");
        return new Weights(
                embedding,
                output,
                head,
                table,
                tableScale,
                layers,
                RoPE.plain(c.ropeDimensionCount, c.ropeTheta),
                c.ropeDimensionCount / 2);
    }

    /** One block's tensors (qwen4exp.cpp:226 load_block). */
    static Layer loadLayer(
            Map<String, MemoryView<MemorySegment>> t,
            Configuration c,
            String p,
            boolean recurrent,
            boolean indexed,
            boolean ple) {
        int dim = c.embeddingLength, wide = c.wide(), query = c.queryDim(), kv = c.kvDim();
        int inner = c.ssmInnerSize, heads = c.ssmTimeStepRank, channels = c.convChannels();
        MemoryView<MemorySegment> none = null;
        Rows[] qkvz = {null, null}, betaAlpha = {null, null};
        if (recurrent) {
            qkvz =
                    merged(
                            t,
                            p + "attn_qkv_gate",
                            p + "attn_qkv",
                            p + "attn_gate",
                            channels,
                            inner,
                            dim);
            betaAlpha =
                    merged(
                            t,
                            p + "ssm_beta_alpha",
                            p + "ssm_beta",
                            p + "ssm_alpha",
                            heads,
                            heads,
                            dim);
        }
        MemoryView<MemorySegment> gateExps =
                shaped(
                        t,
                        p + "ffn_gate_exps.weight",
                        c.expertCount,
                        c.expertFeedForwardLength,
                        dim);
        MemoryView<MemorySegment> upExps =
                shaped(t, p + "ffn_up_exps.weight", c.expertCount, c.expertFeedForwardLength, dim);
        MemoryView<MemorySegment> downExps =
                shaped(
                        t,
                        p + "ffn_down_exps.weight",
                        c.expertCount,
                        dim,
                        c.expertFeedForwardLength);
        return new Layer(
                mixer(t, c, p + "hc_attn"),
                mixer(t, c, p + "hc_ffn"),
                recurrent ? none : shaped(t, p + "attn_q.weight", 2L * query, dim),
                recurrent ? none : shaped(t, p + "attn_k.weight", kv, dim),
                recurrent ? none : shaped(t, p + "attn_v.weight", kv, dim),
                recurrent ? none : shaped(t, p + "attn_output.weight", dim, query),
                recurrent ? none : shapedF32(t, p + "attn_q_norm.weight", c.headSize),
                recurrent ? none : shapedF32(t, p + "attn_k_norm.weight", c.headSize),
                !indexed
                        ? none
                        : shaped(
                                t,
                                p + "indexer.q_proj.weight",
                                (long) c.indexerHeadCount * c.indexerKeyLength,
                                dim),
                !indexed ? none : shaped(t, p + "indexer.k_proj.weight", c.indexerKeyLength, dim),
                !indexed ? none : shapedF32(t, p + "indexer.q_norm.weight", c.indexerKeyLength),
                !indexed ? none : shapedF32(t, p + "indexer.k_norm.weight", c.indexerKeyLength),
                qkvz[0],
                qkvz[1],
                betaAlpha[0],
                betaAlpha[1],
                !recurrent
                        ? none
                        : shapedF32(t, p + "ssm_conv1d.weight", channels, c.ssmConvKernel),
                !recurrent ? none : shapedF32(t, p + "ssm_dt.bias", heads),
                !recurrent ? none : shapedF32(t, p + "ssm_a", heads),
                !recurrent ? none : shapedF32(t, p + "ssm_norm.weight", c.ssmStateSize),
                !recurrent ? none : shaped(t, p + "ssm_out.weight", dim, inner),
                !ple ? none : shaped(t, p + "ple_key.weight", wide, dim),
                !ple ? none : shaped(t, p + "ple_value.weight", dim, dim),
                !ple ? null : streams(t, p + "ple_norm_key.weight", c),
                !ple ? null : streams(t, p + "ple_norm_query.weight", c),
                !ple ? null : streams(t, p + "ple_norm_conv.weight", c),
                !ple ? none : pleTaps(t, p + "ple_conv1d.weight", c),
                shapedF32(t, p + "ffn_gate_inp.weight", c.expertCount, dim),
                Views.sliceLeadingAxis(gateExps),
                Views.sliceLeadingAxis(upExps),
                Views.sliceLeadingAxis(downExps),
                shaped(t, p + "ffn_gate_shexp.weight", c.expertSharedFeedForwardLength, dim),
                shaped(t, p + "ffn_up_shexp.weight", c.expertSharedFeedForwardLength, dim),
                shaped(t, p + "ffn_down_shexp.weight", dim, c.expertSharedFeedForwardLength),
                vectorF32(t, p + "ffn_gate_inp_shexp.weight", dim));
    }

    /** {@code [kernel, hc_dim]}, or {@code [kernel, 1, hc_dim]} as newer converters write it. */
    private static MemoryView<MemorySegment> pleTaps(
            Map<String, MemoryView<MemorySegment>> t, String name, Configuration c) {
        MemoryView<MemorySegment> taps = ModelLoader.require(t, name);
        Shape shape = taps.dataType().logicalShape(taps.shape());
        if (shape.size() != (long) c.wide() * c.pleConvKernel
                || shape.flatAt(0) != c.wide()
                || shape.flatAt(shape.flatRank() - 1) != c.pleConvKernel)
            throw bad(
                    name
                            + " expected ["
                            + c.wide()
                            + ", "
                            + c.pleConvKernel
                            + "] but was "
                            + shape);
        return taps;
    }

    private static Mixer headMixer(
            Map<String, MemoryView<MemorySegment>> t, Configuration c, String p) {
        int wide = c.wide();
        return new Mixer(
                streams(t, p + "_norm.weight", c),
                new Rows(shaped(t, p + "_down.weight", c.hcLowRank, wide), 0, c.hcLowRank),
                null,
                shaped(t, p + "_up.weight", wide, c.hcLowRank));
    }

    private static Mixer mixer(
            Map<String, MemoryView<MemorySegment>> t, Configuration c, String p) {
        Rows[] rows =
                merged(
                        t,
                        p + "_down_inject",
                        p + "_down",
                        p + "_inject",
                        c.hcLowRank,
                        c.hcCount,
                        c.wide());
        return new Mixer(
                streams(t, p + "_norm.weight", c),
                rows[0],
                rows[1],
                shaped(t, p + "_up.weight", c.wide(), c.hcLowRank));
    }

    /**
     * Two projections of one input: the merged {@code [a | b]} weight the converter writes, else
     * the separate ones (qwen4exp.cpp:241 create_merged).
     */
    private static Rows[] merged(
            Map<String, MemoryView<MemorySegment>> t,
            String merged,
            String a,
            String b,
            int rowsA,
            int rowsB,
            int width) {
        var both = ModelLoader.find(t, merged + ".weight");
        if (both.isPresent()) {
            if (t.containsKey(a + ".weight") || t.containsKey(b + ".weight"))
                throw bad(merged + ".weight is present beside its separate halves");
            requireShape(both.get(), merged + ".weight", (long) rowsA + rowsB, width);
            return new Rows[] {new Rows(both.get(), 0, rowsA), new Rows(both.get(), rowsA, rowsB)};
        }
        return new Rows[] {
            new Rows(shaped(t, a + ".weight", rowsA, width), 0, rowsA),
            new Rows(shaped(t, b + ".weight", rowsB, width), 0, rowsB)
        };
    }

    /** A {@code [n_embd, hc]} gamma (stored flat or shaped) as one view per stream. */
    @SuppressWarnings("unchecked")
    private static MemoryView<MemorySegment>[] streams(
            Map<String, MemoryView<MemorySegment>> t, String name, Configuration c) {
        MemoryView<MemorySegment> gamma = ModelLoader.requireF32(t, name);
        if (gamma.shape().size() != c.wide())
            throw bad(name + " expected " + c.wide() + " values but was " + gamma.shape());
        MemoryView<MemorySegment> sv = Views.castToSegmentBacked(gamma, name);
        MemoryView<MemorySegment>[] out = new MemoryView[c.hcCount];
        long bytes = (long) c.embeddingLength * Float.BYTES;
        for (int k = 0; k < out.length; k++)
            out[k] =
                    Views.wrap(
                            sv.memory().base().asSlice(sv.byteOffset() + k * bytes, bytes),
                            sv.dataType(),
                            Shape.flat(c.embeddingLength));
        return out;
    }

    private static MemoryView<MemorySegment> vectorF32(
            Map<String, MemoryView<MemorySegment>> t, String name, int width) {
        MemoryView<MemorySegment> v = ModelLoader.requireF32(t, name);
        if (v.shape().size() != width) throw bad(name + " expected " + width + " values");
        return v;
    }

    private static MemoryView<MemorySegment> shaped(
            Map<String, MemoryView<MemorySegment>> t, String name, long... dimensions) {
        MemoryView<MemorySegment> view = ModelLoader.require(t, name);
        requireShape(view, name, dimensions);
        return view;
    }

    private static MemoryView<MemorySegment> shapedF32(
            Map<String, MemoryView<MemorySegment>> t, String name, long... dimensions) {
        MemoryView<MemorySegment> view = ModelLoader.requireF32(t, name);
        requireShape(view, name, dimensions);
        return view;
    }

    private static void requireShape(
            MemoryView<MemorySegment> value, String name, long... dimensions) {
        Shape actual = value.dataType().logicalShape(value.shape());
        Shape expected = Shape.flat(dimensions);
        if (!actual.equals(expected))
            throw bad(name + " expected " + expected + " but was " + actual);
    }
}
