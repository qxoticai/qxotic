package com.qxotic.jinfer.isolated;

import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.LoadedEmbedder;
import com.qxotic.jinfer.chat.LoadedReranker;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jota.runtime.isolated.SharedMemoryMappings;
import com.qxotic.jota.runtime.isolated.spi.CallContext;
import com.qxotic.jota.runtime.isolated.spi.IsolatedService;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * The child side of {@link IsolatedModel}: the {@code llm} service, holding the loaded models by
 * the id the parent chose.
 *
 * <p>Methods: {@code load(id, kind, spec) -> model info}; {@code complete(id, request) -> STREAM of
 * deltas and media, then the completion}; {@code prepare} / {@code prepareRaw -> handle}, {@code
 * completePrepared(handle)}, {@code release(handle)}; {@code servingState}; {@code embedAll(id,
 * dimension, texts) -> tokens and vectors}; {@code embed(id, dimension, parts) -> tokens and
 * vector}; {@code score(id, instruction, query, documents) -> tokens and scores}; {@code
 * unload(id)}. All but {@code load} and {@code unload} arrive in an {@link Envelope}. A cancel from
 * the parent ends a generation as {@code ReplySink.cancelled} does locally, and the cancelled
 * completion is still returned.
 */
public final class LlmService implements IsolatedService {

    public static final String NAME = "llm";

    /** An embedder, the state it embeds with and the arena holding its weights. */
    private record Embedding(LoadedEmbedder<?> loaded, ContextState state, Arena arena)
            implements AutoCloseable {
        @Override
        public void close() {
            try {
                state.close();
            } finally {
                arena.close();
            }
        }
    }

    /** A reranker, the state it scores with and the arena holding its weights. */
    private record Ranking(LoadedReranker<?> loaded, ContextState state, Arena arena)
            implements AutoCloseable {
        @Override
        public void close() {
            try {
                state.close();
            } finally {
                arena.close();
            }
        }
    }

    /** ChatEngine, Embedding or Ranking, by id. */
    private final Map<String, AutoCloseable> models = new ConcurrentHashMap<>();

    private final SharedMemoryMappings mappings = new SharedMemoryMappings(4);

    @Override
    public String name() {
        return NAME;
    }

    @Override
    public byte[] invoke(String method, byte[] payload, CallContext context) throws Exception {
        if (method.equals("load")) {
            Wire.Reader r = Wire.reader(payload);
            String id = r.string();
            int kind = r.i32();
            return load(id, IsolatedModel.Kind.values()[kind], ChatWire.readSpec(r));
        }
        if (method.equals("unload")) {
            String id = Wire.reader(payload).string();
            releaseAll(id);
            AutoCloseable model = models.remove(id);
            if (model != null) model.close();
            return new byte[0];
        }
        try (Envelope.Incoming in = Envelope.Incoming.open(payload, mappings)) {
            Wire.Reader b = in.body();
            String id = b.string();
            return switch (method) {
                case "complete" ->
                        complete(model(id, ChatEngine.class), ChatWire.readRequest(b), context);
                case "prepare" -> prepare(id, model(id, ChatEngine.class), ChatWire.readRequest(b));
                case "prepareRaw" ->
                        prepareRaw(id, model(id, ChatEngine.class), ChatWire.readRawPrompt(b));
                case "servingState" -> {
                    ChatEngine engine = model(id, ChatEngine.class);
                    Wire.Writer w = Wire.writer();
                    ChatWire.writeServingState(
                            w,
                            new ChatWire.ServingState(
                                    engine.speculationDepth(),
                                    engine.cacheSample(),
                                    engine.mediaCacheSample()));
                    yield w.toByteArray();
                }
                case "completePrepared" -> completePrepared(id, b.i64(), context);
                case "release" -> {
                    release(id, b.i64());
                    yield new byte[0];
                }
                case "requireThinkingRenderable" -> {
                    model(id, ChatEngine.class).requireThinkingRenderable(b.bool());
                    yield new byte[0];
                }
                case "definePrompt" -> {
                    model(id, ChatEngine.class).definePrompt(ChatWire.readConversation(b));
                    yield new byte[0];
                }
                case "freezePrompts" -> {
                    model(id, ChatEngine.class).freezePrompts(java.nio.file.Path.of(b.string()));
                    yield new byte[0];
                }
                case "speculationDepth" -> {
                    model(id, ChatEngine.class).speculationDepth(b.i32());
                    yield new byte[0];
                }
                case "mediaPositions" ->
                        Wire.writer()
                                .i32(
                                        model(id, ChatEngine.class)
                                                .mediaPositions(ChatWire.readMedia(b)))
                                .toByteArray();
                case "embedAll" -> embedAll(model(id, Embedding.class), b, in.output());
                case "embed" -> embed(model(id, Embedding.class), b);
                case "score" -> score(model(id, Ranking.class), b);
                default -> throw new UnsupportedOperationException("llm." + method);
            };
        }
    }

    private byte[] load(String id, IsolatedModel.Kind kind, LoadSpec spec) throws Exception {
        EngineFactory factory = EngineFactory.of(spec);
        Wire.Writer w = Wire.writer();
        AutoCloseable model =
                switch (kind) {
                    case CHAT -> {
                        ChatEngine engine = factory.open(spec);
                        ChatWire.writeInfo(
                                w,
                                new ChatWire.ModelInfo(
                                        engine.modelName(),
                                        engine.samplingDefaults(),
                                        engine.thinkingPolicy(),
                                        engine.plansMediaPositions(),
                                        engine.facts()));
                        yield engine;
                    }
                    case EMBEDDER -> {
                        Arena arena = Arena.ofShared();
                        try {
                            LoadedEmbedder<?> loaded = factory.openEmbedder(spec, arena);
                            int capacity =
                                    capacity(
                                            spec,
                                            loaded.model().configuration().maxContextLength());
                            Embedding e =
                                    new Embedding(loaded, loaded.model().newState(capacity), arena);
                            RetrievalWire.writeInfo(
                                    w,
                                    new RetrievalWire.EmbedderInfo(
                                            loaded.name(),
                                            loaded.dimension(),
                                            loaded.minimumDimension(),
                                            capacity,
                                            loaded.queryPrefix(),
                                            loaded.documentPrefix(),
                                            modalities(loaded.model())));
                            yield e;
                        } catch (Exception | Error e) {
                            arena.close();
                            throw e;
                        }
                    }
                    case RERANKER -> {
                        Arena arena = Arena.ofShared();
                        try {
                            LoadedReranker<?> loaded = factory.openReranker(spec, arena);
                            int capacity =
                                    capacity(
                                            spec,
                                            loaded.model().configuration().maxContextLength());
                            Ranking r =
                                    new Ranking(loaded, loaded.model().newState(capacity), arena);
                            RetrievalWire.writeInfo(
                                    w,
                                    new RetrievalWire.RerankerInfo(
                                            loaded.name(),
                                            capacity,
                                            loaded.reranker().defaultInstruction(),
                                            loaded.reranker().hasInstructionSlot()));
                            yield r;
                        } catch (Exception | Error e) {
                            arena.close();
                            throw e;
                        }
                    }
                };
        AutoCloseable previous = models.put(id, model);
        if (previous != null) previous.close();
        return w.toByteArray();
    }

    /** The spec's context capacity: 0 or absent = the default, -1 = the model's maximum. */
    private static int capacity(LoadSpec spec, int maximum) {
        int requested = spec.contextCapacity() == null ? 0 : spec.contextCapacity();
        return PromptCache.Options.contextCapacity(
                requested, maximum, PromptCache.Options.DEFAULT_CONTEXT_CAPACITY);
    }

    /** {@code "text"}, and the media the model's projector reads. */
    private static List<String> modalities(Object model) {
        List<String> modalities = new ArrayList<>(List.of("text"));
        if (model instanceof Multimodal media) {
            if (media.supports(Media.Image.class)) {
                modalities.add("image");
                if (media.supports(Media.Video.class)) modalities.add("video");
            }
            if (media.supports(Media.Audio.class)) modalities.add("audio");
        }
        return modalities;
    }

    /** A request prepared in this child, kept until completed or released. */
    private record Pending(String modelId, ChatEngine engine, ChatEngine.Prepared prepared) {}

    private final Map<Long, Pending> prepared = new ConcurrentHashMap<>();
    private final java.util.concurrent.atomic.AtomicLong nextHandle =
            new java.util.concurrent.atomic.AtomicLong(1);

    /** {@code request -> (handle, promptTokens)}; the prepared request stays here. */
    private byte[] prepare(String id, ChatEngine engine, ChatEngine.Request request) {
        return keep(id, engine, engine.prepare(request));
    }

    /** {@code raw prompt -> (handle, promptTokens)}, as {@link #prepare}. */
    private byte[] prepareRaw(String id, ChatEngine engine, ChatWire.RawPrompt raw) {
        ChatEngine.Prepared p =
                engine.prepareRaw(
                        raw.promptTokens(),
                        raw.sampling(),
                        raw.maxOutputTokens(),
                        raw.timeout(),
                        raw.grammar(),
                        raw.stops());
        return keep(id, engine, p);
    }

    private byte[] keep(String id, ChatEngine engine, ChatEngine.Prepared p) {
        long handle = nextHandle.getAndIncrement();
        prepared.put(handle, new Pending(id, engine, p));
        return Wire.writer().i64(handle).i32(p.promptTokens()).toByteArray();
    }

    /** Completes and releases a prepared request. */
    private byte[] completePrepared(String id, long handle, CallContext context) {
        Pending p = prepared.remove(handle);
        if (p == null || !p.modelId().equals(id)) {
            throw new IllegalStateException(
                    "no prepared request " + handle + " (released, or prepared in another child)");
        }
        try {
            return completion(p.engine().complete(p.prepared(), sink(context)));
        } finally {
            p.prepared().close();
        }
    }

    private void release(String id, long handle) {
        Pending p = prepared.get(handle);
        if (p != null && p.modelId().equals(id) && prepared.remove(handle, p)) {
            p.prepared().close();
        }
    }

    private void releaseAll(String id) {
        prepared.entrySet()
                .removeIf(
                        e -> {
                            if (!e.getValue().modelId().equals(id)) return false;
                            e.getValue().prepared().close();
                            return true;
                        });
    }

    private static byte[] complete(
            ChatEngine engine, ChatEngine.Request request, CallContext context) {
        return completion(engine.complete(request, sink(context)));
    }

    private static byte[] completion(ChatEngine.Completion completion) {
        Wire.Writer w = Wire.writer();
        ChatWire.writeCompletion(w, completion);
        return w.toByteArray();
    }

    private static ChatEngine.ReplySink sink(CallContext context) {
        return new ChatEngine.ReplySink() {
            @Override
            public void on(ChatEngine.Delta delta) {
                context.emit(ChatWire.delta(delta));
            }

            @Override
            public void onMedia(Media part) {
                context.emit(ChatWire.media(part));
            }

            @Override
            public boolean cancelled() {
                return context.isCancelled();
            }
        };
    }

    /**
     * {@code (dimension, texts) -> (tokens, count, inShm[, vectors])}: the vectors go into the
     * envelope's output region when the parent reserved one, inline otherwise.
     */
    private static byte[] embedAll(Embedding e, Wire.Reader b, MemorySegment output) {
        int dimension = dimension(e, b.i32());
        List<String> texts = RetrievalWire.readStrings(b);
        List<float[]> vectors = new ArrayList<>(texts.size());
        long[] written = {0};
        int tokens =
                e.loaded()
                        .embedAll(
                                e.state(),
                                texts,
                                dimension,
                                v -> {
                                    if (output == null) {
                                        vectors.add(v);
                                    } else {
                                        MemorySegment.copy(
                                                v,
                                                0,
                                                output,
                                                ValueLayout.JAVA_FLOAT_UNALIGNED,
                                                written[0],
                                                v.length);
                                        written[0] += (long) v.length * Float.BYTES;
                                    }
                                });
        Wire.Writer w = Wire.writer().i32(tokens).i32(texts.size()).bool(output != null);
        if (output == null) {
            for (float[] v : vectors) ChatWire.writeFloats(w, v);
        }
        return w.toByteArray();
    }

    /** {@code (dimension, parts) -> (tokens, vector)}. */
    private static byte[] embed(Embedding e, Wire.Reader b) {
        int dimension = dimension(e, b.i32());
        List<Object> parts = RetrievalWire.readParts(b);
        float[][] vector = new float[1][];
        int tokens = e.loaded().embed(e.state(), parts, dimension, v -> vector[0] = v);
        Wire.Writer w = Wire.writer().i32(tokens);
        ChatWire.writeFloats(w, vector[0]);
        return w.toByteArray();
    }

    /** {@code (instruction or null, query, documents) -> (tokens, scores)}. */
    private static byte[] score(Ranking r, Wire.Reader b) {
        String instruction = b.string();
        String query = b.string();
        List<String> documents = RetrievalWire.readStrings(b);
        if (instruction == null) instruction = r.loaded().reranker().defaultInstruction();
        double[] scores = new double[documents.size()];
        int[] at = {0};
        int tokens =
                r.loaded()
                        .scoreAll(
                                r.state(), instruction, query, documents, s -> scores[at[0]++] = s);
        Wire.Writer w = Wire.writer().i32(tokens).i32(scores.length);
        for (double s : scores) w.f64(s);
        return w.toByteArray();
    }

    /** 0 = the embedder's native width. */
    private static int dimension(Embedding e, int requested) {
        return requested == 0 ? e.loaded().dimension() : requested;
    }

    private <T> T model(String id, Class<T> type) {
        AutoCloseable model = models.get(id);
        if (model == null) {
            throw new IllegalStateException("no model loaded as '" + id + "'");
        }
        if (!type.isInstance(model)) {
            throw new IllegalStateException("model '" + id + "' is not a " + type.getSimpleName());
        }
        return type.cast(model);
    }

    @Override
    public void close() {
        prepared.values().forEach(p -> p.prepared().close());
        prepared.clear();
        for (AutoCloseable model : models.values()) {
            try {
                model.close();
            } catch (Exception e) {
                // shutting down: keep closing the others
            }
        }
        models.clear();
        mappings.close();
    }
}
