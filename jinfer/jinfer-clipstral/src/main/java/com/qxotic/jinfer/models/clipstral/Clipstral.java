package com.qxotic.jinfer.models.clipstral;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextConfiguration;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.EmbeddingModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.kernels.MatMul;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.kernels.Norms;
import com.qxotic.jinfer.kernels.Ops;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.gguf.GGUFTokenizerLoader;
import com.qxotic.toknroll.hf.HuggingFaceTokenizerLoader;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.Consumer;

/**
 * Mistral Multimodal Embed, by Mistral's own name Clipstral ({@code general.architecture =
 * clipstral}, or the checkpoint's {@code mistral_contrastive} in the published GGUFs): two encoders
 * into one space, so a text's vector sits by the images and videos it describes. An input is ONE
 * text, image or video; the vectors are L2-normalized, so a dot product is the cosine.
 *
 * <p>The text tower is a causal transformer over {@code <s> text </s>}: the final-normed row of the
 * first {@code </s>} is projected into the shared space. Images and videos go through {@link
 * Vision}.
 *
 * <p>The layout is llama.cpp's: the text tower is the model's GGUF, named as a text model, and the
 * vision towers are an mmproj of their own, named as a clip encoder and attached with {@link
 * #withMedia}. A GGUF holding both towers under the official checkpoint's own names (the published
 * files) is read as those. Hyperparameters come from each file's keys, and for a file without them
 * from the published checkpoint's config.json, as constants here; widths are the tensors' own. The
 * tokenizer is Mistral's Tekken: the GGUF's own when it carries one ({@code tokenizer.ggml.pre =
 * tekken}), else the repository's {@code tokenizer.json} beside the file.
 *
 * <p>Text rows are STAGED by {@link #ingest} and encoded when an embedding is projected; {@link
 * #embedAll} packs whole sequences, each attending only to itself.
 */
public final class Clipstral
        implements EmbeddingModel<Clipstral.Configuration, Clipstral.Weights, Clipstral.State>,
                Multimodal {
    /** This port's converter writes the first; the published GGUFs carry the checkpoint's type. */
    static final Set<String> ARCHITECTURES = Set.of("clipstral", "mistral_contrastive");

    /** Sees each tower stage's rows as they are computed: the parity tests' window. */
    interface Probe {
        void accept(String stage, MemoryView<MemorySegment> rows, int count);

        /** An image as the vision tower reads it: normalized, interleaved RGB. */
        default void pixels(float[] rgb, int height, int width) {}
    }

    private final Configuration configuration;
    private final Weights weights;
    private final Tokenizer tokenizer;
    private final Encoder text;
    private final Vision vision; // null for a text model without its mmproj
    private final MemoryView<MemorySegment> tokenEmbedding, textNorm, textProjection;
    private final RoPE.Schedule rope;
    private final float logitScale;
    private Probe probe;

    final int bos, eos;

    /**
     * The towers of {@code tensors}, shaped by the GGUF's keys; a GGUF without them is the
     * published checkpoint, so each falls back to that one's config.json.
     */
    private Clipstral(
            Map<String, MemoryView<MemorySegment>> tensors, GGUF gguf, Tokenizer tokenizer) {
        this.tokenizer = tokenizer;
        weights = new Weights(Collections.unmodifiableMap(tensors));
        String a = gguf.getString("general.architecture") + ".";
        text =
                new Encoder(
                        tensors,
                        "blk.",
                        "attn_norm",
                        "attn_output",
                        "ffn_norm",
                        gguf.getValueOrDefault(int.class, a + "block_count", 14),
                        gguf.getValueOrDefault(int.class, a + "attention.key_length", 128),
                        gguf.getValueOrDefault(
                                float.class, a + "attention.layer_norm_rms_epsilon", 1e-5f));
        rope =
                RoPE.plain(
                        text.head, gguf.getValueOrDefault(float.class, a + "rope.freq_base", 1e6f));
        // a GGUF holding both towers (the published layout) needs no mmproj
        vision = tensors.containsKey("v.patch_embd.weight") ? new Vision(tensors, gguf) : null;
        tokenEmbedding = ModelLoader.require(tensors, "token_embd.weight");
        textNorm = ModelLoader.requireF32(tensors, "output_norm.weight");
        textProjection = ModelLoader.require(tensors, "dense_2.weight");
        // what a cosine is scaled by: a key of the text file, or the published layout's trained
        // log scale, a tensor
        logitScale =
                tensors.containsKey("logit_scale")
                        ? (float)
                                Math.exp(
                                        Views.getFloat(
                                                tensors.get("logit_scale"), 0, "logit_scale"))
                        : gguf.getValueOrDefault(float.class, a + "logit_scale", Float.NaN);
        int vocabulary = Encoder.rows(tokenEmbedding);
        if (tokenizer.vocabulary().size() != vocabulary)
            throw new IllegalArgumentException(
                    "the tokenizer has "
                            + tokenizer.vocabulary().size()
                            + " tokens, the model's embedding table "
                            + vocabulary);
        configuration = new Configuration(vocabulary, Encoder.rows(textProjection));
        bos = SpecialTokens.require(tokenizer, "<s>");
        eos = SpecialTokens.require(tokenizer, "</s>");
    }

    /** {@code text} with the vision towers of an mmproj attached. */
    private Clipstral(Clipstral text, Map<String, MemoryView<MemorySegment>> tensors, GGUF gguf) {
        configuration = text.configuration;
        tokenizer = text.tokenizer;
        this.text = text.text;
        tokenEmbedding = text.tokenEmbedding;
        textNorm = text.textNorm;
        textProjection = text.textProjection;
        rope = text.rope;
        logitScale = text.logitScale;
        bos = text.bos;
        eos = text.eos;
        vision = new Vision(tensors, gguf);
        Map<String, MemoryView<MemorySegment>> all = new HashMap<>(text.weights.tensors);
        all.putAll(tensors);
        weights = new Weights(Collections.unmodifiableMap(all));
    }

    /**
     * A model sharing these weights with the vision towers of {@code mmproj} attached: llama.cpp's
     * layout keeps them in a file of their own ({@code general.architecture = clip}, {@code
     * clip.projector_type = clipstral}).
     */
    public Clipstral withMedia(Path mmproj, Arena arena) throws IOException {
        try (FileChannel channel = FileChannel.open(mmproj, StandardOpenOption.READ)) {
            GGUF gguf = ModelLoader.readGguf(channel, mmproj.toString());
            String projector = gguf.getStringOrDefault("clip.projector_type", "none");
            if (!"clip".equals(gguf.getString("general.architecture"))
                    || !"clipstral".equals(projector))
                throw new IllegalArgumentException(
                        mmproj.getFileName()
                                + " is not Clipstral's mmproj (clip.projector_type = "
                                + projector
                                + ")");
            return new Clipstral(this, ModelLoader.loadTensors(channel, gguf, arena), gguf);
        }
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

    /**
     * What the official model multiplies a text-to-media cosine by for its logits ({@code
     * logits_per_text}): the exponential of the trained {@code logit_scale}. A text GGUF of
     * llama.cpp's converter does not carry it.
     */
    public float logitScale() {
        if (Float.isNaN(logitScale))
            throw new IllegalStateException("this GGUF does not carry the model's logit_scale");
        return logitScale;
    }

    /**
     * No tower projects into a language model: media are embedded whole, through {@link #embed}.
     */
    @Override
    public <R extends Media> Optional<MediaProjector<R>> projector(Class<R> modality) {
        return Optional.empty();
    }

    @Override
    public boolean supports(Class<? extends Media> modality) {
        return vision != null
                && (modality == Media.Image.class
                        || modality == Media.Video.class && vision.readsVideo());
    }

    void probe(Probe probe) {
        this.probe = probe;
        if (vision != null) vision.probe = probe;
    }

    @Override
    public State newState(
            int contextCapacity, int batchCapacity, MemoryArena<MemorySegment> arena) {
        return new State(this, contextCapacity, batchCapacity, arena, false);
    }

    @Override
    public State newState(int contextCapacity, int batchCapacity) {
        return Arenas.createOwned(
                arena -> new State(this, contextCapacity, batchCapacity, arena, true));
    }

    // === Embedding ===

    /** Stages token rows; packed sequences go through {@link #embedAll}. */
    @Override
    public void ingest(State state, Batch batch) {
        state.exclusively(
                () -> {
                    if (!(batch.input() instanceof Batch.Input.Tokens tokens))
                        throw new UnsupportedOperationException(
                                "Clipstral ingests tokens: packed sequences go"
                                        + " through embedAll, media through embed");
                    int rows = batch.count(), at = state.position();
                    if (rows <= 0 || rows > state.batchCapacity())
                        throw new IllegalArgumentException("invalid batch size " + rows);
                    if (at + rows > state.contextCapacity())
                        throw new IllegalArgumentException(
                                "ingest of "
                                        + rows
                                        + " at "
                                        + at
                                        + " exceeds contextCapacity "
                                        + state.contextCapacity());
                    System.arraycopy(tokens.ids(), 0, state.ids, at, rows);
                    state.advance(batch);
                });
    }

    /** The staged rows' embedding, whichever retained output is asked for: they are one text. */
    @Override
    public void projectEmbedding(State state, int outputIndex, Consumer<MemoryView<?>> consumer) {
        Objects.requireNonNull(consumer, "consumer");
        try {
            state.exclusively(
                    () -> {
                        if (outputIndex < 0 || outputIndex >= state.outputCount())
                            throw new IllegalArgumentException(
                                    "output "
                                            + outputIndex
                                            + " outside [0,"
                                            + state.outputCount()
                                            + ")");
                        int[] lengths = {state.position()};
                        forward(state, state.ids, 0, lengths);
                        consumer.accept(pool(state, state.ids, 0, 0, lengths[0]));
                    });
        } finally {
            Reference.reachabilityFence(this);
        }
    }

    /**
     * Packs whole sequences into context-sized groups, one pass per group, and delivers one
     * embedding per sequence in input order. Each sequence is {@code <s> ... </s>}.
     */
    @Override
    public void embedAll(
            State state, Batch.Input.Sequences sequences, Consumer<MemoryView<?>> sink) {
        Objects.requireNonNull(sink, "sink");
        int[] lengths = sequences.seqLen(), ids = sequences.tokens().ids();
        long total = 0;
        for (int i = 0; i < lengths.length; i++) {
            if (lengths[i] <= 0 || lengths[i] > state.contextCapacity())
                throw new IllegalArgumentException(
                        "sequence "
                                + i
                                + " has "
                                + lengths[i]
                                + " tokens, outside 1.."
                                + state.contextCapacity()
                                + " (contextCapacity)");
            total += lengths[i];
        }
        if (total != ids.length)
            throw new IllegalArgumentException(
                    "packed token count " + ids.length + " != sequence lengths " + total);
        try {
            state.exclusively(
                    () -> {
                        state.reset();
                        for (int first = 0, at = 0; first < lengths.length; ) {
                            int last = first, rows = 0;
                            while (last < lengths.length
                                    && rows + lengths[last] <= state.contextCapacity())
                                rows += lengths[last++];
                            forward(state, ids, at, Arrays.copyOfRange(lengths, first, last));
                            for (int i = first, row = 0; i < last; row += lengths[i++])
                                sink.accept(pool(state, ids, at + row, row, lengths[i]));
                            at += rows;
                            first = last;
                        }
                    });
        } finally {
            Reference.reachabilityFence(this);
        }
    }

    /**
     * Embeds one input: a {@link String}, a {@link Media.Image} or a {@link Media.Video}, alone. An
     * image is resized as the reference processor resizes it, its longer side to 448 pixels; a
     * video is the frames given, in order, each resized to 224 (the reference samples 16 from the
     * first frame to the last). The state is reset first; the embedding is a state-owned view, live
     * until {@code consumer} returns. Returns the positions the input took: a text's tokens, or the
     * image tokens pooled.
     */
    @Override
    public int embed(State state, List<?> parts, Consumer<MemoryView<?>> consumer) {
        Objects.requireNonNull(parts, "parts");
        Objects.requireNonNull(consumer, "consumer");
        if (parts.size() != 1)
            throw new IllegalArgumentException(
                    "Clipstral takes one text, image or video per input, not "
                            + parts.size()
                            + " parts: embed each alone, their vectors share one space");
        int[] positions = new int[1];
        try {
            state.exclusively(
                    () -> {
                        state.reset();
                        positions[0] =
                                switch (parts.getFirst()) {
                                    case String string -> embedText(state, string);
                                    case Media.Image image ->
                                            vision().embed(image, state.embedding);
                                    case Media.Video video ->
                                            vision().embed(video, state.embedding);
                                    case null, default ->
                                            throw new IllegalArgumentException(
                                                    "Clipstral reads text, images"
                                                            + " and video, not "
                                                            + parts.getFirst());
                                };
                        consumer.accept(state.embedding);
                    });
        } finally {
            Reference.reachabilityFence(this);
        }
        return positions[0];
    }

    private Vision vision() {
        if (vision == null)
            throw new UnsupportedOperationException(
                    "this model was loaded without its vision towers: attach the mmproj as the"
                            + " \"media\" companion");
        return vision;
    }

    private int embedText(State state, String string) {
        int[] body = tokenizer.encodeToArray(string);
        int[] ids = new int[body.length + 2];
        ids[0] = bos;
        System.arraycopy(body, 0, ids, 1, body.length);
        ids[ids.length - 1] = eos;
        if (ids.length > state.contextCapacity())
            throw new IllegalArgumentException(
                    "input exceeds context capacity ("
                            + ids.length
                            + " positions, "
                            + state.contextCapacity()
                            + " available - raise contextCapacity)");
        forward(state, ids, 0, new int[] {ids.length});
        pool(state, ids, 0, 0, ids.length);
        return ids.length;
    }

    /** The text tower over {@code ids} from {@code from}, as sequences of {@code lengths}. */
    private void forward(State state, int[] ids, int from, int[] lengths) {
        Encoder.Scratch s = state.scratch;
        int rows = 0;
        for (int length : lengths)
            for (int position = 0; position < length; position++)
                state.positions[rows++] = position;
        for (int i = from; i < from + rows; i++)
            if (ids[i] < 0 || ids[i] >= configuration.vocabularySize)
                throw new IllegalArgumentException("token id outside the vocabulary: " + ids[i]);
        RoPE.fill(s.cos, s.sin, state.positions, rows, text.head / 2, rope);
        Views.checkAlive(tokenEmbedding, "tokenEmbedding");
        Convert.gatherToF32(tokenEmbedding, ids, from, rows, s.x, 0, text.width);
        text.forward(s, lengths, true, "text", probe);
    }

    /**
     * The embedding of the sequence at rows {@code [row, row + length)}, whose tokens start at
     * {@code ids[from]}: its first {@code </s>} row final-normed, projected and L2-normalized.
     */
    private MemoryView<MemorySegment> pool(State state, int[] ids, int from, int row, int length) {
        int end = 0;
        while (end < length && ids[from + end] != eos) end++;
        if (end == length)
            throw new IllegalArgumentException(
                    "a text must end in </s> (token " + eos + "): its row is the embedding");
        Norms.rmsnorm(
                state.pooled,
                0,
                state.scratch.x,
                (long) (row + end) * text.width,
                textNorm,
                text.width,
                text.eps);
        if (probe != null) probe.accept("text.norm", state.pooled, 1);
        MatMul.gemv(textProjection, state.pooled, state.embedding);
        normalize(state.embedding);
        return state.embedding;
    }

    /** L2-normalizes one row in place. */
    static void normalize(MemoryView<MemorySegment> row) {
        int size = (int) row.shape().size();
        float squares = Norms.sumOfSquares(row, 0, size);
        Ops.multiplyInPlace(row, 0, size, squares > 0 ? (float) (1 / Math.sqrt(squares)) : 0f);
    }

    // === Configuration, weights, state ===

    /**
     * {@code embeddingLength} is the shared space's width.
     *
     * <p>{@code maxContextLength} is NOT a limit of the original model, whose rotary positions and
     * card name none: it is a practical one. The model was trained on captions, a text's vector
     * mostly reflects its first few hundred tokens, and past some 10,000 tokens the vectors
     * degrade.
     */
    public record Configuration(int vocabularySize, int embeddingLength)
            implements ContextConfiguration {
        @Override
        public int maxContextLength() {
            return 8192;
        }
    }

    /** The GGUF's tensors by their llama.cpp names. */
    public record Weights(Map<String, MemoryView<MemorySegment>> tensors) {}

    /** The text tower's rows, sized to the context: a pass sees every staged or packed row. */
    public static final class State extends ContextState {
        final Encoder.Scratch scratch;
        final MemoryView<MemorySegment> pooled, embedding;
        final int[] ids, positions;

        State(
                Clipstral model,
                int contextCapacity,
                int batchCapacity,
                MemoryArena<MemorySegment> arena,
                boolean ownsArena) {
            super(contextCapacity, batchCapacity, arena, ownsArena);
            int maximum = model.configuration.maxContextLength();
            if (contextCapacity > maximum)
                throw new IllegalArgumentException(
                        "contextCapacity "
                                + contextCapacity
                                + " exceeds the model's maxContextLength "
                                + maximum);
            scratch = model.text.scratch(memoryArena(), contextCapacity);
            pooled = Views.allocateF32(memoryArena(), 1, model.text.width);
            embedding = Views.allocateF32(memoryArena(), 1, model.configuration.embeddingLength);
            ids = new int[contextCapacity];
            positions = new int[contextCapacity];
        }

        private void advance(Batch batch) {
            advanceContext(batch.count(), batch.outputs());
        }

        /** Staged ids past the cursor are dead: the next ingest overwrites them. */
        @Override
        protected void clearHistory() {}
    }

    // === Loading ===

    /** Loads a GGUF: one carrying its tokenizer, or with {@code tokenizer.json} beside it. */
    public static Clipstral loadModel(Path path, Arena arena) throws IOException {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            GGUF gguf = ModelLoader.readGguf(channel, path.toString());
            return loadModel(channel, gguf, path, arena, null);
        }
    }

    /**
     * Loads over an already-parsed header. A null {@code tokenizer} takes the GGUF's own, or for a
     * GGUF without one the repository's {@code tokenizer.json} beside {@code path}.
     */
    public static Clipstral loadModel(
            FileChannel channel, GGUF gguf, Path path, Arena arena, Tokenizer tokenizer)
            throws IOException {
        String architecture = gguf.getString("general.architecture");
        if (!ARCHITECTURES.contains(architecture))
            throw new IllegalArgumentException("unsupported architecture: " + architecture);
        if (tokenizer == null) tokenizer = tokenizer(gguf, path);
        Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
        ModelLoader.loadTensors(channel, gguf, arena)
                .forEach((name, tensor) -> tensors.put(CheckpointNames.standard(name), tensor));
        return new Clipstral(tensors, gguf, tokenizer);
    }

    /** The GGUF's own tokenizer, or for a GGUF without one the {@code tokenizer.json} beside it. */
    private static Tokenizer tokenizer(GGUF gguf, Path path) {
        if (gguf.containsKey("tokenizer.ggml.tokens"))
            return GGUFTokenizerLoader.createBuilderWithBuiltins().build().fromGGUF(gguf);
        Path json = path.resolveSibling("tokenizer.json");
        if (!Files.exists(json))
            throw new IllegalArgumentException(
                    path.getFileName()
                            + " carries no tokenizer: put its repository's tokenizer.json"
                            + " beside it ("
                            + json
                            + "), or pass a Tokenizer");
        return HuggingFaceTokenizerLoader.fromLocal(json);
    }
}
