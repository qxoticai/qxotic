package com.qxotic.jinfer.chat;

import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.LeakWatch;
import com.qxotic.jinfer.RuntimeFlags;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.llm.Generator;
import com.qxotic.jinfer.llm.Sampler;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.jinfer.llm.SpeculativeDecoding;
import com.qxotic.jinfer.llm.SpeechOutput;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jinfer.telemetry.CacheSample;
import com.qxotic.jinfer.telemetry.DecodeEvent;
import com.qxotic.jinfer.telemetry.InferenceEvent;
import com.qxotic.jinfer.telemetry.MediaCacheSample;
import com.qxotic.jinfer.telemetry.Telemetry;
import com.qxotic.jota.DataType;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Tokenizer;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.EnumSet;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.SplittableRandom;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import java.util.concurrent.locks.ReentrantLock;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.random.RandomGenerator;

/**
 * The framework-neutral provider runtime: one loaded model, the two-tier template stack (native
 * codec first, hardened Jinja whole-render fallback), the single-stream generation lock (a jinfer
 * model runs one generation at a time; concurrent calls queue), and the one {@link PromptCache} -
 * retained sessions, block tree and catalog behind definePrompt / freezePrompts / savePrompts.
 * Integrations adapt only what is genuinely theirs: message/tool mapping into {@link Conversation}s
 * and framework exception types.
 *
 * <p>Everything here speaks jinfer types - no framework classes, no cache internals (the cache's
 * content addressing stays its own law).
 *
 * <pre>{@code
 * try (ChatEngine engine = new ChatEngine(modelPath, Map.of(), PromptCache.Options.DEFAULTS)) {
 *     ChatEngine.Request request = ChatEngine.Request.of(
 *             List.of(Message.user("Explain HTTP/3 in two sentences.")),
 *             engine.loaded().samplingDefaults().resolve(null, null, null, null, null));
 *     ChatEngine.Completion completion = engine.complete(request, ChatEngine.ReplySink.NONE);
 *     System.out.println(completion.reply().text());
 * }
 * }</pre>
 *
 * <p>Pass a {@link ReplySink} instead of {@link ReplySink#NONE} to stream {@link Delta}s as they
 * are decoded. The engine is thread-safe: concurrent requests queue on the generation lock, and
 * {@link #close()} blocks until the pipeline is quiescent.
 */
public final class ChatEngine implements AutoCloseable {

    /**
     * The smallest completion budget a think span fits: below it, thinking is disabled per request
     * regardless of the model default - silently spending a tiny budget on reasoning scaffold would
     * return empty visible text. A model that cannot render a non-thinking turn keeps its span open
     * and the reasoning cap (half the budget) bounds it instead.
     */
    public static final int THINK_FLOOR = 16;

    // prompt-encode chunk width; Generator re-chunks to the STATE's batchCapacity before ingest,
    // so this only decides how many Batch objects a prompt arrives as (the cache's block
    // boundaries are the codec's turn boundaries, one per batch)
    private static final int ENCODE_BATCH = RuntimeFlags.BATCH_CAPACITY;

    private final LoadedModel<?> loaded;
    private final String modelName;
    private final JinjaChatTemplate jinja;
    private final ReentrantLock lock = new ReentrantLock(true);
    // Preparing a request (encode, sampler) reads the weights and the caches but never the
    // generation state, so it runs beside a generation: a text prepare then costs a caller
    // nothing while a reply generates, which is what lets a stream be enqueued without waiting
    // (a media projection is a Parallel region and queues on the pool behind the generation
    // anyway). What a prepare must exclude is close()'s teardown of those weights: prepares
    // share the read side, teardown takes the write side.
    private final ReentrantReadWriteLock lifecycle = new ReentrantReadWriteLock();
    // THE cache: retained sessions + block tree + optional catalog, one front door (all access
    // under the generation lock - the facade is single-threaded by design, like the tree)
    private final PromptCache<?> cache;
    private final MediaEncodingCache mediaCache = new MediaEncodingCache();
    // the streaming driver: at most ONE lazy platform thread, reused while streams keep coming,
    // gone after an idle minute. One is enough - generations serialize on the engine lock anyway,
    // and a fresh thread per request would just park extras on that lock. The queue is BOUNDED so
    // concurrent streaming requests cannot accumulate without limit behind a long generation (an
    // accidental memory-pressure failure); excess work is rejected loudly instead.
    // -Djinfer.chat.streamQueueCapacity: -1 unbounded (the old behavior), >= 1 bounded FIFO.
    // validated when the class loads: a bad flag fails here, before any weights are mapped (an
    // instance-field check ran after the constructor's load(...) argument and leaked the arena)
    private static final int STREAM_QUEUE_CAPACITY = streamQueueCapacity();

    private static int streamQueueCapacity() {
        int capacity = Integer.getInteger("jinfer.chat.streamQueueCapacity", 1024);
        if (capacity == 0) {
            // 0 admits nothing, not even the one generating stream - a config bug, say so
            throw new IllegalArgumentException(
                    "jinfer.chat.streamQueueCapacity=0 leaves no room for any stream; use -1"
                            + " (unbounded) or >= 1");
        }
        return capacity;
    }

    private static BlockingQueue<Runnable> streamQueue() {
        return STREAM_QUEUE_CAPACITY < 0
                ? new LinkedBlockingQueue<>()
                : new LinkedBlockingQueue<>(STREAM_QUEUE_CAPACITY);
    }

    private final ThreadPoolExecutor streamDriver =
            new ThreadPoolExecutor(
                    0, 1, 60, TimeUnit.SECONDS, streamQueue(), r -> new Thread(r, "jinfer-stream"));
    private final AtomicReference<Thread> streamThread = new AtomicReference<>();
    private volatile boolean closed;
    // self-speculation drafts per verify block when the model carries a draft head. Off unless
    // asked for: on prose half the drafts are rejected and decode halves (Qwen3.5-27B Q4_K_M 4.9
    // -> 2.6 t/s); 4 is the depth to try on code, lists and JSON. Only read on the generation path
    private volatile int speculationDepth = 0;
    // owned: freed at close(), never shared. null when the CALLER loaded the model and keeps the
    // arena - then close() quiesces and frees this engine's own memory, and nothing else
    private final Arena weights;
    private final Runnable leakWatch; // -Djinfer.leakDetection: reports a GC'd unclosed engine
    // held STRONGLY here on purpose: the telemetry registry keeps only a weak reference, so this
    // field is what keeps the gauge alive exactly as long as the engine it samples
    private final Telemetry.CacheGauge cacheGauge;
    // Published by the generation thread UNDER THE LOCK and read by the JFR sampler. PromptCache
    // is single-threaded by design, so the sampler must never touch it: it reads this immutable
    // snapshot instead. Stale while idle, which is exactly right for a gauge - an idle cache is
    // not changing.
    private volatile PromptCache.Sample cacheSnapshot;

    /** A loaded model with the arena this engine owns - {@code weights} null = the caller's. */
    private record Owned(LoadedModel<?> loaded, Arena weights) {}

    /**
     * Loads {@code modelPath} into an arena the engine will own. The engine OWNS that arena and
     * nothing outside it holds a reference, so close() can free the weights deterministically after
     * quiescence - mmap pages were always kernel-reclaimable, but load-time conversions/repacks are
     * anonymous memory that a GC-managed arena would only free at a GC that a native-heavy JVM
     * never runs.
     */
    private static Owned load(Path modelPath, Map<String, Path> companions) {
        Arena weights = Arenas.newCrossThread();
        try {
            return new Owned(
                    companions.isEmpty()
                            ? Models.load(modelPath, weights)
                            : Models.load(modelPath, weights, companions),
                    weights);
        } catch (IOException e) {
            Arenas.close(weights);
            throw new UncheckedIOException("failed to load model: " + e.getMessage(), e);
        } catch (RuntimeException | Error e) {
            Arenas.close(weights);
            throw e;
        }
    }

    /** Loads a model with no companions and the default prompt-cache policy. */
    public ChatEngine(Path modelPath) {
        this(modelPath, Map.of(), PromptCache.Options.DEFAULTS);
    }

    public ChatEngine(
            Path modelPath, Map<String, Path> companions, PromptCache.Options cacheOptions) {
        // Refuse invalid options before allocating owned weights.
        if (cacheOptions == null) throw new IllegalArgumentException("null cache options");
        this(
                // null = none, as everywhere else companions are accepted: "no companions" and
                // "an empty map" must not be two states, and this threw NullPointerException
                load(modelPath, companions == null ? Map.of() : Map.copyOf(companions)),
                Models.name(modelPath),
                cacheOptions);
    }

    /**
     * Over a model the CALLER loaded: the seam for a hand-built {@link LoadedModel}, or a model
     * whose weights are shared with something else in the process.
     *
     * <p>The caller owns the weights arena. {@link #close()} frees this engine's states and blobs
     * and is still the quiescence certificate, but it does NOT free weights it did not allocate -
     * close your arena after this engine, never before.
     *
     * <p>The cache is {@link PromptCache.Options}, which says everything there is to say about it:
     * how many live conversations stay resident, the block layer's RAM budget (0 = blocks off), the
     * catalog file (null = RAM only) and whether that file is served or also written.
     */
    public ChatEngine(LoadedModel<?> loaded, String modelName, PromptCache.Options cacheOptions) {
        this(new Owned(loaded, null), modelName, cacheOptions);
    }

    private ChatEngine(Owned owned, String modelName, PromptCache.Options cacheOptions) {
        if (owned.loaded() == null) throw new IllegalArgumentException("null model");
        if (modelName == null) throw new IllegalArgumentException("null modelName");
        this.weights = owned.weights();
        this.loaded = owned.loaded();
        this.modelName = modelName;
        if (cacheOptions == null) throw new IllegalArgumentException("null cache options");
        PromptCache<?> built = null;
        try {
            // PromptCache.of reads the model's capabilities itself (codec-less = sessions-only;
            // excessive checkpoint overhead = define-only writes); a zero budget is the block
            // layer's off-switch. An
            // explicit catalog against a codec-less model is REFUSED there - the caller pointed
            // at an artifact nothing could ever be written to
            built = PromptCache.of(loaded.model(), loaded.seed(), cacheOptions);
            this.cache = built;
            // inside the try: a malformed chat template in the GGUF throws at compile, and an
            // OWNED weights arena must not outlive a constructor that never returns
            this.jinja = new JinjaChatTemplate(loaded.tokenizer(), loaded.chatTemplateSource());
        } catch (RuntimeException | Error e) {
            if (built != null) built.close(); // a failed ctor must not read as a store leak
            freeOwnedWeights();
            throw e;
        }
        // the first reading exists from construction, so the gauge never reports a null "no data
        // yet" state distinct from an empty cache (single-threaded here: nothing else can touch
        // the just-built cache)
        this.cacheSnapshot = cache.sample();
        // registered after the cache exists, and after every throwing step: publishing `this`
        // to a registry from a constructor that may still fail would hand out a half-built engine.
        this.cacheGauge =
                new Telemetry.CacheGauge(
                        modelName,
                        () -> sample(cacheSnapshot),
                        () -> mediaSample(mediaCache.sample()));
        Telemetry.register(cacheGauge);
        // armed last: a ctor throw already cleaned up above and must not read as a leak
        this.leakWatch =
                LeakWatch.arm(
                        this,
                        weights == null
                                ? "ChatEngine (borrowed weights)"
                                : "ChatEngine (owns the weights arena)");
    }

    /** Frees the weights arena iff this engine allocated it. */
    private void freeOwnedWeights() {
        if (weights != null) Arenas.close(weights);
    }

    /** Telemetry's vocabulary for the cache's own sample - mapped here, at the only seam. */
    private static CacheSample sample(PromptCache.Sample s) {
        return new CacheSample(
                s.retainedSessions(),
                s.retainedSessionLimit(),
                s.sessionHits(),
                s.stateAllocations(),
                s.sessionSnapshotBytes(),
                s.blocks(),
                s.bytes(),
                s.budgetBytes(),
                s.blockHits(),
                s.blockMisses(),
                s.blockEvictions(),
                s.blockDiscards(),
                s.blockRefusals());
    }

    /** The media cache's sample in telemetry's vocabulary - same seam, same law. */
    private static MediaCacheSample mediaSample(MediaEncodingCache.Sample s) {
        return new MediaCacheSample(
                s.entries(), s.bytes(), s.budgetBytes(), s.hits(), s.misses(), s.refusals());
    }

    public LoadedModel<?> loaded() {
        return loaded;
    }

    public String modelName() {
        return modelName;
    }

    /**
     * Drafts per verify block; 0, the default, selects plain decoding. Embedded draft state may
     * still be maintained so cached sessions remain valid if the depth changes later.
     */
    public int speculationDepth() {
        return speculationDepth;
    }

    /** Sets the self-speculation depth, 0..8 (0 selects plain decoding); returns this engine. */
    public ChatEngine speculationDepth(int depth) {
        if (depth < 0 || depth > 8) {
            throw new IllegalArgumentException("speculation depth " + depth + " outside 0..8");
        }
        this.speculationDepth = depth;
        return this;
    }

    /**
     * Idempotent, blocking: waits out any in-flight preparation or generation (the lock) and the
     * stream driver, closes every pooled state (each frees its owned arena NOW - deterministic, not
     * GC-eventual), and frees the tree's blobs; later use fails loudly. Returning is the quiescence
     * certificate: no kernel of this engine touches state memory afterwards. Interruption does not
     * shorten the wait; the interrupted status is restored before returning.
     */
    @Override
    public void close() {
        if (Thread.currentThread() == streamThread.get()) {
            throw new IllegalStateException(
                    "cannot close the model from its streaming callback; cancel the stream and"
                            + " close after it ends");
        }
        // the BLOCKING path's twin of the guard above: a ReplySink callback runs on the caller's
        // own thread while it holds this reentrant lock - close() would proceed mid-decode and
        // free state memory under the suspended loop
        if (lock.isHeldByCurrentThread()) {
            throw new IllegalStateException(
                    "cannot close the model from inside its own generation; return from the"
                            + " callback and close after the call ends");
        }
        lock.lock();
        lifecycle.writeLock().lock(); // no prepare mid-encode while the caches go
        try {
            if (!closed) {
                closed = true;
                leakWatch.run(); // disarm: this engine was closed properly
                Telemetry.unregister(cacheGauge); // stop sampling a cache that is about to be freed
                cache.close(); // every retained state and block blob - NOW
                mediaCache.clear();
            }
        } finally {
            lifecycle.writeLock().unlock();
            lock.unlock();
        }
        // no interrupt: an in-flight generation finishes; queued streams fail loudly at checkOpen
        streamDriver.shutdown();
        boolean interrupted = false;
        try {
            while (!streamDriver.isTerminated()) {
                try {
                    // a live stream may still be preparing outside the generation lock
                    streamDriver.awaitTermination(Long.MAX_VALUE, TimeUnit.NANOSECONDS);
                } catch (InterruptedException ignored) {
                    interrupted = true;
                }
            }
            // Multiple close callers may wait above; serialize their idempotent arena close.
            lock.lock();
            lifecycle.writeLock().lock(); // and no prepare reads the weights as they are freed
            try {
                freeOwnedWeights();
            } finally {
                lifecycle.writeLock().unlock();
                lock.unlock();
            }
        } finally {
            if (interrupted) Thread.currentThread().interrupt();
        }
    }

    /** Runs a streaming generation on the engine's single lazy driver thread. */
    public void stream(Runnable generation) {
        try {
            streamDriver.execute(
                    () -> {
                        streamThread.set(Thread.currentThread());
                        try {
                            generation.run();
                        } finally {
                            streamThread.compareAndSet(Thread.currentThread(), null);
                        }
                    });
        } catch (RejectedExecutionException rejected) {
            // rejection has two causes now: the driver was shut down, or the bounded queue is full
            if (closed) throw new IllegalStateException("the model is closed");
            throw new IllegalStateException(
                    "the model is busy: one stream is generating and "
                            + STREAM_QUEUE_CAPACITY
                            + " more are already queued - raise -Djinfer.chat.streamQueueCapacity,"
                            + " run concurrent streams on a second ChatEngine over the same loaded"
                            + " model, or retry when the current stream ends");
        }
    }

    private void checkOpen() {
        if (closed) throw new IllegalStateException("the model is closed");
    }

    /**
     * The encoded prompt, the reply parser seeded with the prompt-owned reply prefix (null = raw
     * completions: no scaffold exists, so call {@link #prepareRaw} instead), and that prefix itself
     * - the trailing ids grammatically part of the reply, co-produced with the prompt so parser
     * state can never disagree with the tail. {@code replyPrefix} is informational: it already
     * rides the prompt's last batch and the parser already consumed it.
     */
    public record Encoded(List<Batch> prompt, ReplyParser parser, IntSequence replyPrefix) {

        /** This prompt extended by prompt-owned reply tokens, which the reply's record carries. */
        Encoded seeded(int... ids) {
            List<Batch> extended = new ArrayList<>(prompt);
            extended.add(Batch.prefill(ids));
            return new Encoded(
                    List.copyOf(extended),
                    parser,
                    IntSequence.concatAll(replyPrefix, IntSequence.of(ids)));
        }
    }

    /** Whether a request forces the reply to be a tool call, and to which offered tool. */
    public sealed interface ForcedTool {

        /** No forcing; the reply is whatever the model writes. */
        enum Simple implements ForcedTool {
            NONE,
            /** Any offered tool; the model picks which. */
            ANY
        }

        ForcedTool NONE = Simple.NONE;
        ForcedTool ANY = Simple.ANY;

        /** Exactly this tool - its name is prefix-pinned while every offered tool stays framed. */
        record Named(String name) implements ForcedTool {
            public Named {
                if (name == null || name.isEmpty()) {
                    throw new IllegalArgumentException("a named forced tool needs a name");
                }
            }
        }
    }

    /**
     * One request in jinfer terms - what every integration means once its own option types are
     * mapped away. The framework-specific parts stay in the adapters: validating their own knobs,
     * compiling a {@code grammar} from their schema type, and resolving their defaults into these
     * fields. Direct, framework-free callers: {@link #of(List, Sampling)} covers the common case
     * without the 12 positional slots.
     *
     * @param messages the conversation so far, tool results matched to their calls (see {@link
     *     Conversation})
     * @param tools tools offered to the model; with a {@code grammar} the family's reply language
     *     offers a call OR the document (a family without a combined language refuses the pair)
     * @param thinking the caller's intent; {@link #prepare} still applies the {@link #THINK_FLOOR}
     *     and a forced call's override, so a request cannot ask for a think span it cannot afford
     * @param maxOutputTokens completion budget, {@link Generator.Constraints#UNLIMITED} = bounded
     *     only by the context
     * @param maxReasoningTokens think-span cap override: null = the model family's default policy,
     *     -1 = uncapped, else the cap
     * @param reasoningCutoffMessage forced as the model's own words when the think-span cap fires,
     *     before the close marker; null or blank = a bare paragraph break
     * @param timeout wall-clock budget for the whole pass (prefill AND decode); {@link
     *     Duration#ZERO} = none
     * @param sampling temperature, top-p, top-k, min-p and seed; see {@link
     *     LoadedModel.SamplingDefaults#resolve} for the model-recommended values
     * @param grammar constrains decoding to a GBNF grammar (JSON schema, ...); null = free; with
     *     tools offered the reply is a call or the grammar's document, see {@code tools}
     * @param forcedTool seed the family's call marker so the reply IS a tool call; mutually
     *     exclusive with {@code grammar} - a forced call contradicts a stated format
     * @param stops extra stop strings on the content lane; the reply keeps the full text and the
     *     caller truncates with {@link TextStops#apply}; empty strings are refused
     * @param templateKwargs extra variables for the Jinja whole-render (chat_template_kwargs);
     *     {@link #encode} skips the native codec when any key it does not understand is present. A
     *     boolean {@code enable_thinking} here overrides {@code thinking}
     * @param output what the reply is made of, see {@link Modality}; null = text alone, which never
     *     switches into speech. Allowing audio refuses offered tools, a grammar and a forced call
     */
    public record Request(
            List<Message> messages,
            List<Tool> tools,
            boolean thinking,
            int maxOutputTokens,
            Integer maxReasoningTokens,
            String reasoningCutoffMessage,
            Duration timeout,
            Sampling sampling,
            String grammar,
            ForcedTool forcedTool,
            List<String> stops,
            Map<String, Object> templateKwargs,
            Set<Modality> output) {

        // ranges, not taste: this is a positional record, so a transposed pair of same-typed
        // knobs would otherwise run silently
        public Request {
            if (messages == null || messages.isEmpty()) {
                throw new IllegalArgumentException("a request needs at least one message");
            }
            if (sampling == null) throw new IllegalArgumentException("sampling is required");
            if (maxOutputTokens < Generator.Constraints.UNLIMITED) {
                throw new IllegalArgumentException("maxOutputTokens " + maxOutputTokens);
            }
            if (maxReasoningTokens != null && maxReasoningTokens < -1) {
                throw new IllegalArgumentException("maxReasoningTokens " + maxReasoningTokens);
            }
            if (timeout == null || timeout.isNegative()) {
                throw new IllegalArgumentException("timeout " + timeout);
            }
            messages = List.copyOf(messages);
            tools = tools == null ? List.of() : List.copyOf(tools);
            Set<String> names = new HashSet<>();
            for (Tool tool : tools)
                if (!names.add(tool.name()))
                    throw new IllegalArgumentException(
                            "tool \"" + tool.name() + "\" is offered twice: a call names its tool");
            stops = TextStops.checked(stops);
            forcedTool = forcedTool == null ? ForcedTool.NONE : forcedTool;
            if (grammar != null && forcedTool != ForcedTool.NONE) {
                // offered tools may share a request with constrained output (the family's
                // language then offers a call OR the document); a FORCED call contradicts it
                throw new IllegalArgumentException(
                        "a forced tool call and constrained output cannot be used in the same"
                                + " request");
            }
            if (forcedTool != ForcedTool.NONE) {
                if (tools.isEmpty()) {
                    throw new IllegalArgumentException("forcing a tool call needs offered tools");
                }
                if (forcedTool instanceof ForcedTool.Named named
                        && namedTool(tools, named.name()) == null) {
                    throw new IllegalArgumentException(
                            "forced tool \"" + named.name() + "\" is not among the offered tools");
                }
            }
            // not Map.copyOf: a null value is a legitimate Jinja None, not a request error
            templateKwargs =
                    templateKwargs == null
                            ? null
                            : Collections.unmodifiableMap(new LinkedHashMap<>(templateKwargs));
            // the per-request kwarg IS the thinking switch: lowered here so the native codec
            // (which never sees kwargs), the whole-render and the sampler act on one decision
            if (templateKwargs != null
                    && templateKwargs.get("enable_thinking") instanceof Boolean on) thinking = on;
            output = output == null ? Set.of(Modality.TEXT) : Set.copyOf(output);
            if (output.isEmpty()) throw new IllegalArgumentException("a reply needs an output");
            // ponytail: speech beside tool calls, a grammar or a forced call is untested, so it is
            // refused until the transcript lane is shown to carry them
            if (output.contains(Modality.AUDIO) && (!tools.isEmpty() || grammar != null))
                throw new IllegalArgumentException(
                        "a spoken reply cannot offer tools or follow a grammar");
        }

        /** As the canonical constructor, answered in text. */
        public Request(
                List<Message> messages,
                List<Tool> tools,
                boolean thinking,
                int maxOutputTokens,
                Integer maxReasoningTokens,
                String reasoningCutoffMessage,
                Duration timeout,
                Sampling sampling,
                String grammar,
                ForcedTool forcedTool,
                List<String> stops,
                Map<String, Object> templateKwargs) {
            this(
                    messages,
                    tools,
                    thinking,
                    maxOutputTokens,
                    maxReasoningTokens,
                    reasoningCutoffMessage,
                    timeout,
                    sampling,
                    grammar,
                    forcedTool,
                    stops,
                    templateKwargs,
                    null);
        }

        /**
         * The conservative default request over {@code messages}: no tools, no thinking, an
         * unlimited token budget, no timeout, no grammar, no forced tool, no extra stops, no
         * template kwargs. {@code sampling} stays explicit - model metadata ships its own defaults
         * ({@link LoadedModel.SamplingDefaults}), so there is no honest engine-wide value.
         * Framework adapters mapping their own option types keep the full constructor; direct,
         * framework-free callers should start here instead of juggling 12 slots.
         */
        public static Request of(List<Message> messages, Sampling sampling) {
            return builder(messages, sampling).build();
        }

        /** Starts a request with the same conservative defaults as {@link #of}. */
        public static Builder builder(List<Message> messages, Sampling sampling) {
            return new Builder(messages, sampling);
        }

        /** Fluent construction for requests that need more than the conservative defaults. */
        public static final class Builder {
            private final List<Message> messages;
            private final Sampling sampling;
            private List<Tool> tools = List.of();
            private boolean thinking;
            private int maxOutputTokens = Generator.Constraints.UNLIMITED;
            private Integer maxReasoningTokens;
            private String reasoningCutoffMessage;
            private Duration timeout = Duration.ZERO;
            private String grammar;
            private ForcedTool forcedTool = ForcedTool.NONE;
            private List<String> stops = List.of();
            private Map<String, Object> templateKwargs;
            private Set<Modality> output;

            private Builder(List<Message> messages, Sampling sampling) {
                this.messages = messages;
                this.sampling = sampling;
            }

            public Builder tools(List<Tool> tools) {
                this.tools = tools;
                return this;
            }

            public Builder thinking(boolean thinking) {
                this.thinking = thinking;
                return this;
            }

            public Builder maxOutputTokens(int maxOutputTokens) {
                this.maxOutputTokens = maxOutputTokens;
                return this;
            }

            public Builder maxReasoningTokens(Integer maxReasoningTokens) {
                this.maxReasoningTokens = maxReasoningTokens;
                return this;
            }

            public Builder reasoningCutoffMessage(String reasoningCutoffMessage) {
                this.reasoningCutoffMessage = reasoningCutoffMessage;
                return this;
            }

            public Builder timeout(Duration timeout) {
                this.timeout = timeout;
                return this;
            }

            public Builder grammar(String grammar) {
                this.grammar = grammar;
                return this;
            }

            public Builder forcedTool(ForcedTool forcedTool) {
                this.forcedTool = forcedTool;
                return this;
            }

            public Builder stops(List<String> stops) {
                this.stops = stops;
                return this;
            }

            public Builder templateKwargs(Map<String, Object> templateKwargs) {
                this.templateKwargs = templateKwargs;
                return this;
            }

            /** What the reply is made of; text alone by default. See {@link Modality}. */
            public Builder output(Modality... output) {
                this.output = Set.of(output);
                return this;
            }

            public Request build() {
                return new Request(
                        messages,
                        tools,
                        thinking,
                        maxOutputTokens,
                        maxReasoningTokens,
                        reasoningCutoffMessage,
                        timeout,
                        sampling,
                        grammar,
                        forcedTool,
                        stops,
                        templateKwargs,
                        output);
            }
        }
    }

    private static Tool namedTool(List<Tool> tools, String name) {
        for (Tool tool : tools) {
            if (tool.name().equals(name)) return tool;
        }
        return null;
    }

    /**
     * Lowers an already-tokenized completion prompt through the same sampling, grammar, timeout,
     * stop, cache and telemetry path as chat, without inventing a synthetic conversation.
     */
    public Prepared prepareRaw(
            int[] promptTokens,
            Sampling sampling,
            int maxOutputTokens,
            Duration timeout,
            String grammar,
            List<String> stops) {
        lifecycle.readLock().lock();
        try {
            checkOpen();
            if (promptTokens == null || promptTokens.length == 0) {
                throw new IllegalArgumentException("a raw prompt needs at least one token");
            }
            IntSequence promptStart =
                    loaded.template().map(ChatTemplate::promptStart).orElse(IntSequence.empty());
            promptTokens = withPromptStart(promptTokens, promptStart);
            Sampler sampler = sampling.sampler(loaded.model().configuration().vocabularySize());
            if (grammar != null) {
                int end = endTurn(); // refused before the grammar compiles
                ReplyLanguage.Walk walk =
                        ReplyLanguage.Selection.of(
                                        ReplyLanguage.content(ReplyLanguage.gbnf(grammar)),
                                        loaded.tokenizer())
                                .walk();
                sampler = walk.sampler(sampler, end);
            }
            return Prepared.raw(
                    promptTokens, sampler, maxOutputTokens, timeout, TextStops.checked(stops));
        } finally {
            lifecycle.readLock().unlock();
        }
    }

    static int[] withPromptStart(int[] promptTokens, IntSequence promptStart) {
        IntSequence prompt = IntSequence.wrap(promptTokens);
        return promptStart.isEmpty() || prompt.startsWith(promptStart)
                ? promptTokens
                : promptStart.concat(prompt).toArray();
    }

    /**
     * A request lowered to everything a generation pass needs; see {@link #prepare}. Close it after
     * completion: multimodal prompts own their copied projector rows here.
     */
    public record Prepared(
            Encoded encoded,
            Sampler sampler,
            int maxOutputTokens,
            Duration timeout,
            int promptTokens,
            List<String> stops,
            Arena memory,
            Set<Modality> output,
            long seed)
            implements AutoCloseable {

        /** As the canonical constructor, for a text reply. */
        public Prepared(
                Encoded encoded,
                Sampler sampler,
                int maxOutputTokens,
                Duration timeout,
                int promptTokens,
                List<String> stops,
                Arena memory) {
            this(
                    encoded,
                    sampler,
                    maxOutputTokens,
                    timeout,
                    promptTokens,
                    stops,
                    memory,
                    Set.of(Modality.TEXT),
                    0);
        }

        /**
         * A pre-encoded prompt (raw completions: the caller already tokenized) lowered directly -
         * the one place the no-template sentinels are spelled: no reply parser (nothing scaffolded
         * the prompt), so the reply streams and finishes as plain text.
         */
        public static Prepared raw(
                int[] promptTokens,
                Sampler sampler,
                int maxOutputTokens,
                Duration timeout,
                List<String> stops) {
            return new Prepared(
                    new Encoded(List.of(Batch.prefill(promptTokens)), null, IntSequence.empty()),
                    sampler,
                    maxOutputTokens,
                    timeout,
                    promptTokens.length,
                    stops,
                    null);
        }

        @Override
        public void close() {
            if (memory != null) Arenas.close(memory);
        }
    }

    /**
     * Lowers a request to a prompt, a sampler and a seeded parser - the policy every integration
     * would otherwise duplicate:
     *
     * <ul>
     *   <li>the THINK FLOOR: a think span cannot fit a tiny completion budget, so below it (or on a
     *       forced call, whose reply is seeded into the call block) reasoning is disabled in the
     *       scaffold AND the sampler, and the budget buys visible text; a model that always reasons
     *       keeps the span and is bounded by the reasoning cap instead
     *   <li>encoding: the native codec, falling back to the hardened Jinja whole-render
     *   <li>the sampling stack, with the request's grammar layered on under the same think gating
     *   <li>a forced call's unsplittable recipe: marker seeded into the prompt, parser pre-fed, the
     *       header and an offered name written by the model under the walk's mask
     * </ul>
     */
    public Prepared prepare(Request request) {
        lifecycle.readLock().lock();
        try {
            checkOpen();
            Arena memory = Arenas.newCrossThread();
            try {
                return prepare(request, memory);
            } catch (RuntimeException | Error failure) {
                Arenas.close(memory);
                throw failure;
            }
        } finally {
            lifecycle.readLock().unlock();
        }
    }

    /** How the loaded checkpoint reasons; {@code ALWAYS} refuses a request with thinking off. */
    public ChatTemplate.ThinkingPolicy thinkingPolicy() {
        return loaded.thinkingPolicy();
    }

    /**
     * Refuses thinking off on an {@link ChatTemplate.ThinkingPolicy#ALWAYS always-reasoning}
     * checkpoint. Masking the markers instead would not stop the reasoning, only its separation:
     * the model reasons on in visible text and starves the answer to LENGTH. Builders call this at
     * build with their default; {@link #prepare} calls it for every request.
     *
     * @throws UnsupportedOperationException naming the model and the remedy
     */
    public void requireThinkingRenderable(boolean thinking) {
        if (thinking || !alwaysReasons()) return;
        boolean cappable =
                SpecialTokens.find(loaded.tokenizer(), thinkMarkers().open()).isPresent();
        throw new UnsupportedOperationException(
                modelName
                        + " always reasons: its template has no non-thinking turn, so thinking off"
                        + " cannot be rendered. Reasoning arrives separated from the answer;"
                        + (cappable
                                ? " cap it with a reasoning budget (--max-reasoning-tokens,"
                                        + " maxReasoningTokens(n), max_reasoning_tokens), or"
                                : "")
                        + " pick a model with a thinking switch");
    }

    /** The family's own answer: only it can say ALWAYS, and it costs no tokenizer lookup. */
    private boolean alwaysReasons() {
        return loaded.template().map(ChatTemplate::thinkingPolicy).orElse(null)
                == ChatTemplate.ThinkingPolicy.ALWAYS;
    }

    /** The conversation a request encodes: one decision on thinking, shared by pin and pass. */
    private Conversation conversation(Request request) {
        boolean think =
                request.forcedTool() == ForcedTool.NONE
                        && thinks(request.thinking(), request.maxOutputTokens());
        return new Conversation(ownRecords(request.messages()), request.tools(), think);
    }

    /**
     * The messages with every record this load did not write dropped: a turn said by another model
     * renders from its parts, and templates never see a record they cannot replay.
     */
    private List<Message> ownRecords(List<Message> messages) {
        List<Message> own = new ArrayList<>(messages.size());
        for (Message message : messages) {
            Verbatim record = message.verbatim();
            own.add(
                    record.isEmpty() || record.model().equals(loaded.seed())
                            ? message
                            : new Message(message.role(), message.content()));
        }
        return List.copyOf(own);
    }

    /**
     * A completion budget under THINK_FLOOR switches thinking off, except where off cannot be
     * rendered: there the span stays open and the reasoning cap bounds it.
     */
    private boolean thinks(boolean thinking, int maxOutputTokens) {
        return thinking
                && (maxOutputTokens < 0 || maxOutputTokens >= THINK_FLOOR || alwaysReasons());
    }

    private Prepared prepare(Request request, Arena memory) {
        requireThinkingRenderable(request.thinking());
        Conversation conversation = conversation(request);
        Set<Modality> output = producible(request.output());
        boolean speaks = output.contains(Modality.AUDIO);
        if (speaks && conversation.thinking())
            throw new UnsupportedOperationException(
                    "a spoken reply does not reason: ask for it with thinking off");
        Encoded encoded =
                encode(conversation, request.templateKwargs(), MemoryAllocators.ofArena(memory));
        // the request picks the lane, as LiquidAI's generate() does: its opener ends the prompt,
        // speech with its transcript or speech alone
        if (speaks) encoded = encoded.seeded(voice().opener(output.contains(Modality.TEXT)));
        if (request.tools().isEmpty()) encoded.parser().disableToolCalls();
        else
            encoded =
                    new Encoded(
                            encoded.prompt(),
                            ReplyParser.typed(encoded.parser(), request.tools()),
                            encoded.replyPrefix());
        Sampler sampler =
                sampler(
                        request.sampling(),
                        conversation.thinking(),
                        request.maxOutputTokens(),
                        request.maxReasoningTokens(),
                        request.reasoningCutoffMessage(),
                        encoded.replyPrefix(),
                        speaks);
        if (request.grammar() != null && request.forcedTool() != ForcedTool.NONE) {
            throw new IllegalArgumentException(
                    "grammar cannot be combined with a forced tool call");
        }
        if (request.grammar() != null) {
            sampler =
                    constrained(
                            request.grammar(),
                            !request.tools().isEmpty(),
                            sampler,
                            encoded.replyPrefix());
        } else if (request.forcedTool() == ForcedTool.NONE && !speaks) {
            // a spoken reply offers no tools: there is no call scaffold to guard, and the guard's
            // walk would read the transcript's lane markers as the end of the turn
            sampler = guarded(sampler, encoded.replyPrefix(), request.tools().isEmpty());
        }
        if (request.forcedTool() != ForcedTool.NONE) {
            // a named choice pins that tool alone; the prompt still frames every offered tool
            List<Tool> pinned =
                    request.forcedTool() == ForcedTool.ANY
                            ? conversation.tools()
                            : List.of(
                                    namedTool(
                                            conversation.tools(),
                                            ((ForcedTool.Named) request.forcedTool()).name()));
            ReplyLanguage.Selection selection =
                    loaded.template()
                            .flatMap(t -> t.forcedCall(pinned))
                            .orElseThrow(
                                    () ->
                                            new UnsupportedOperationException(
                                                    "forcing a tool call is not supported by this"
                                                            + " model: it seeds the reply with the"
                                                            + " family's call marker, which needs a"
                                                            + " native codec that declares one"));
            // ONE walk holds the whole call: the seed is its marks, the model writes the header
            // and an OFFERED name under the mask, then the family's arguments
            int[] seed = selection.forcedPrefix();
            ReplyLanguage.Walk walk = selection.walk();
            walk.seed(IntSequence.of(seed));
            // the parser must start in the span state the prompt leaves the model in, or the
            // seeded scaffold parses as visible text
            encoded.parser().seed(IntSequence.of(seed));
            encoded = encoded.seeded(seed);
            sampler = walk.sampler(sampler, endTurn());
        }
        return new Prepared(
                encoded,
                sampler,
                request.maxOutputTokens(),
                request.timeout(),
                Batch.positions(encoded.prompt()),
                request.stops(),
                memory,
                output,
                // the speech codes draw from the request's seed, like its text; none = fresh
                request.sampling().seed() != null
                        ? request.sampling().seed()
                        : new SplittableRandom().nextLong());
    }

    /**
     * The allowed outputs this model can produce; refused when it can produce none of them. A reply
     * may hold any of them, so an allowed output the model lacks is simply never produced.
     */
    private Set<Modality> producible(Set<Modality> allowed) {
        boolean speaks = loaded.model() instanceof SpeechOutput<?> voice && voice.speaks();
        Set<Modality> output = EnumSet.noneOf(Modality.class);
        if (allowed.contains(Modality.TEXT)) output.add(Modality.TEXT);
        if (allowed.contains(Modality.AUDIO) && speaks) output.add(Modality.AUDIO);
        if (output.isEmpty() && allowed.contains(Modality.AUDIO)) voice(); // says why it cannot
        if (output.isEmpty())
            throw new UnsupportedOperationException(
                    modelName + " cannot produce " + allowed.toString().toLowerCase(Locale.ROOT));
        return Set.copyOf(output);
    }

    /** Whether a media companion is attached: the model holds a tower for some medium. */
    private boolean hasTowers() {
        return loaded.model() instanceof Multimodal media
                && (media.projector(Media.Image.class).isPresent()
                        || media.projector(Media.Audio.class).isPresent());
    }

    /** The loaded model's voice; refused when it has none. */
    private SpeechOutput<?> voice() {
        if (loaded.model() instanceof SpeechOutput<?> voice && voice.speaks()) return voice;
        throw new UnsupportedOperationException(
                modelName
                        + " cannot speak"
                        + (loaded.model() instanceof SpeechOutput<?>
                                ? ": attach the model's mmproj as the 'media' companion"
                                : ""));
    }

    /**
     * The id to EMIT when a decode must be ended from outside (a grammar's dead end, a forced
     * call's terminator): the stop set's FIRST element - the model's own end-of-turn, an order the
     * family establishes and {@link LoadedModel} preserves.
     */
    private int endTurn() {
        if (loaded.stopTokens().isEmpty())
            throw new UnsupportedOperationException(
                    modelName + " declares no end-of-turn token to end a constrained reply on");
        return loaded.stopTokens().iterator().next();
    }

    /**
     * The loaded family's think-span markers, {@link ChatTemplate.ThinkMarkers#GENERIC} by default.
     */
    private ChatTemplate.ThinkMarkers thinkMarkers() {
        return loaded.template()
                .map(ChatTemplate::thinkMarkers)
                .orElse(ChatTemplate.ThinkMarkers.GENERIC);
    }

    /**
     * The think-span cap a request with these knobs and no forced tool call gets: {@code -1}
     * uncapped, {@code 0} when it does not reason at all. A front end compares a span against it to
     * report reasoning that was cut rather than finished.
     */
    public int maxReasoningTokens(
            boolean thinking, int maxOutputTokens, Integer maxReasoningTokens) {
        return thinks(thinking, maxOutputTokens)
                ? reasoningBudget(maxOutputTokens, maxReasoningTokens)
                : 0;
    }

    private int reasoningBudget(int maxOutputTokens, Integer reasoningOverride) {
        if (reasoningOverride != null) return reasoningOverride;
        // under THINK_FLOOR only an always-reasoning model still thinks (off cannot be rendered):
        // a zero budget closes its span at once, so the few tokens left buy answer, not analysis
        if (maxOutputTokens >= 0 && maxOutputTokens < THINK_FLOOR) return 0;
        return loaded.template()
                .map(template -> template.defaultMaxReasoningTokens(maxOutputTokens))
                .orElse(maxOutputTokens >= 0 ? Math.max(1, maxOutputTokens / 2) : -1);
    }

    /**
     * The standard jinfer sampling stack: a resolved {@link Sampling} plus the reasoning policy -
     * thinking on applies the family default or caller override ({@code reasoningOverride}: null =
     * the family policy, -1 = uncapped; {@code reasoningCutoffMessage}: what the model "decides"
     * when the cap fires); thinking off masks the think markers outright.
     */
    private Sampler sampler(
            Sampling sampling,
            boolean think,
            int maxOutputTokens,
            Integer reasoningOverride,
            String reasoningCutoffMessage,
            IntSequence replyPrefix,
            boolean speaks) {
        Sampler sampler = sampling.sampler(loaded.model().configuration().vocabularySize());
        if (!speaks)
            sampler =
                    Sampler.banning(
                            sampler,
                            loaded.template().map(ChatTemplate::replyForbidden).orElse(Set.of()));
        ChatTemplate.ThinkMarkers markers = thinkMarkers();
        if (!think) {
            return Thinking.banMarkers(sampler, loaded.tokenizer(), markers);
        }
        int budget = reasoningBudget(maxOutputTokens, reasoningOverride);
        // prompt-opened spans (replyPrefix carries the open id): the cap must start ARMED - the
        // open token never passes through the sampler on those families
        boolean startInThink = false;
        OptionalInt open = SpecialTokens.find(loaded.tokenizer(), markers.open());
        if (open.isPresent()) {
            int openId = open.getAsInt();
            for (int i = 0; i < replyPrefix.length(); i++) {
                if (replyPrefix.intAt(i) == openId) {
                    startInThink = true;
                    break;
                }
            }
        }
        return Thinking.capBudget(
                sampler, loaded.tokenizer(), budget, startInThink, reasoningCutoffMessage, markers);
    }

    /**
     * The reply language as a GUARD on an otherwise free reply: a fresh walk of the family's own
     * parser, seeded like the parser, masks every position the language scaffolds - a call header,
     * a channel name, the marks around a span - while free holes stay the model's own. Without it a
     * control token the language never expects there (gpt-oss: a second {@code <|channel|>} right
     * after a recipient, a greedy near-tie after a tool result) is sampled, the control rule cuts
     * the reply, and the caller sees no answer at all. Whole-render families without a language
     * have nothing to guard with.
     */
    private Sampler guarded(Sampler base, IntSequence replyPrefix, boolean noTools) {
        // no end-of-turn to emit at a dead end: the reply runs unguarded rather than failing
        if (loaded.stopTokens().isEmpty()) return base;
        Optional<ReplyParser> parser = loaded.template().map(t -> t.parser(loaded.tokenizer()));
        if (parser.isEmpty() || !(parser.get() instanceof ReplyLanguage.Walk walk)) return base;
        walk.seed(replyPrefix);
        if (noTools) walk.disableToolCalls();
        return walk.sampler(base, endTurn());
    }

    private Sampler constrained(
            String grammar, boolean calls, Sampler base, IntSequence replyPrefix) {
        Optional<ReplyLanguage.Selection> family =
                loaded.template().flatMap(t -> t.constrainedReply(grammar, calls));
        if (calls && family.isEmpty()) {
            throw new UnsupportedOperationException(
                    modelName
                            + " has no reply language that offers tools together with constrained"
                            + " output: run the tool round first, then request the constrained"
                            + " answer without tools");
        }
        ReplyLanguage.Selection selection =
                family.orElseGet(
                        () -> {
                            ChatTemplate.ThinkMarkers markers = thinkMarkers();
                            return ReplyLanguage.Selection.of(
                                    ReplyLanguage.seq(
                                            ReplyLanguage.opt(
                                                    ReplyLanguage.think(
                                                            ReplyLanguage.mark(markers.open()),
                                                            ReplyLanguage.free(),
                                                            ReplyLanguage.mark(markers.close()))),
                                            ReplyLanguage.content(ReplyLanguage.gbnf(grammar))),
                                    loaded.tokenizer());
                        });
        ReplyLanguage.Walk walk = selection.walk();
        walk.seed(replyPrefix);
        return walk.sampler(base, endTurn());
    }

    /**
     * The sink-side copy the media contract demands: embedder chunks are borrowed views of the
     * per-encode scratch arena, dead the moment {@code MediaProjector#project} returns, while
     * prompt batches are ingested after {@code ChatTemplate#encode} returns. Non-media batches pass
     * through.
     */
    private static Batch own(Batch batch, MemoryArena<MemorySegment> arena) {
        if (!(batch.input() instanceof Batch.Input.Embeddings e)) return batch;
        MemoryView<MemorySegment> rows = Views.castToSegmentBacked(e.rows(), "embedding rows");
        Views.requireDense(rows, DataType.FP32, "embedding rows");
        MemoryView<MemorySegment> owned = Views.allocateF32(arena, rows.shape().toArray());
        MemorySegment.copy(
                rows.memory().base(),
                rows.byteOffset(),
                owned.memory().base(),
                owned.byteOffset(),
                rows.shape().size() * rows.dataType().byteSize());
        return Batch.embeddings(owned, e.count(), e.bidirectional(), e.contentKey(), e.positions());
    }

    /**
     * Native-first encode: the model's own codec when it can frame the conversation byte-exactly,
     * else the scrubbed Jinja whole-render over the OpenAI-shaped maps this engine derives itself.
     * Media never reaches the text-only fallback - it fails loudly ({@link
     * UnsupportedOperationException}) instead of being silently dropped; integrations map that to
     * their framework's exception type.
     */
    public Encoded encode(Conversation conversation, Map<String, Object> templateKwargs) {
        lifecycle.readLock().lock();
        try {
            checkOpen();
            return encode(conversation, templateKwargs, MemoryAllocators.ofArena(Arena.ofAuto()));
        } finally {
            lifecycle.readLock().unlock();
        }
    }

    private Encoded encode(
            Conversation conversation,
            Map<String, Object> templateKwargs,
            MemoryArena<MemorySegment> mediaRows) {
        Optional<ChatTemplate> template = loaded.template();
        UnsupportedConversation punted = null;
        // kwargs the codec has no equivalent for force the whole-render - taking the native path
        // would silently drop them. enable_thinking is the one key lowered separately (it is
        // Conversation.thinking by the time encoding happens), so it alone does not punt.
        if (template.isPresent() && !unknownKwargs(templateKwargs)) {
            try {
                List<Batch> prompt = new ArrayList<>();
                ChatTemplate.ReplyState state =
                        template.get()
                                .encode(
                                        conversation,
                                        ENCODE_BATCH,
                                        mediaCache,
                                        b -> prompt.add(own(b, mediaRows)));
                return new Encoded(List.copyOf(prompt), state.parser(), state.replyPrefix());
            } catch (UnsupportedConversation punt) {
                punted = punt; // fall through; the parser (same reply grammar) stays usable
            }
        }
        if (hasMedia(conversation)) {
            // the remedy rides the refusal: a bare load of a capable family is the common case;
            // a model whose mmproj is attached has its towers, and the media it takes, already
            throw new UnsupportedOperationException(
                    "image/audio/video input is not supported by this model"
                            + (punted != null ? ": " + punted.getMessage() : "")
                            + (hasTowers()
                                    ? ""
                                    : " - attach the model's mmproj as the 'media' companion"));
        }
        IntSequence ids =
                jinja.render(
                        RenderMaps.messages(conversation),
                        RenderMaps.tools(conversation.tools()),
                        true,
                        conversation.thinking(),
                        templateKwargs);
        // whole-render fallback: no codec co-produced a reply prefix. When the render's own tail
        // opens a think span (the template's scaffold), that tail IS the prefix - without it the
        // parser starts in the wrong span and a constraint walk constrains from token zero,
        // silencing the reasoning it must leave free. Request text CAN mint the marker (the
        // scrub exempts think markers on purpose), so the scaffold is the last open that no
        // end-of-turn or close follows: a content-minted one sits before its turn's end.
        IntSequence replyPrefix = IntSequence.empty();
        if (conversation.thinking()) {
            OptionalInt open = SpecialTokens.find(loaded.tokenizer(), thinkMarkers().open());
            OptionalInt close = SpecialTokens.find(loaded.tokenizer(), thinkMarkers().close());
            if (open.isPresent()) {
                int[] all = ids.toArray();
                int at = all.length;
                while (--at >= 0 && all[at] != open.getAsInt()) {}
                boolean scaffold = at >= 0;
                for (int i = at + 1; scaffold && i < all.length; i++) {
                    if (loaded.stopTokens().contains(all[i])
                            || (close.isPresent() && all[i] == close.getAsInt())) scaffold = false;
                }
                if (scaffold) replyPrefix = IntSequence.of(Arrays.copyOfRange(all, at, all.length));
            }
        }
        ReplyParser parser =
                template.map(t -> t.parser(loaded.tokenizer()))
                        .orElseGet(() -> ReplyParser.spans(loaded.tokenizer()));
        parser.seed(replyPrefix);
        return new Encoded(List.of(Batch.prefill(ids.toArray())), parser, replyPrefix);
    }

    /** Any key the native path has no equivalent for; template-encoding must punt on these. */
    private static boolean unknownKwargs(Map<String, Object> templateKwargs) {
        if (templateKwargs == null) return false;
        for (String key : templateKwargs.keySet()) {
            if (!"enable_thinking".equals(key)) return true;
        }
        return false;
    }

    private static boolean hasMedia(Conversation conversation) {
        return conversation.messages().stream()
                .flatMap(m -> m.content().stream())
                .anyMatch(part -> part instanceof Content.Media);
    }

    /**
     * {@code tier} says WHICH source served the prompt, which {@code restoredTokens} alone cannot:
     * a session hit and a block restore can reuse the same count at very different cost (the
     * session's state is already resident). It is the difference worth tuning the hot-session count
     * on.
     */
    public record Outcome(
            Generator.GenerationResult result,
            int restoredTokens,
            PromptCache.Tier tier,
            SpeculativeDecoding.SpeculationResult speculation) {

        /** Present when the pass ran self-speculation - carries the acceptance counters. */
        public Optional<SpeculativeDecoding.SpeculationResult> speculated() {
            return Optional.ofNullable(speculation);
        }
    }

    /**
     * One streamed fragment: the channel it belongs to, UTF-8-safe text, and the exact tokens that
     * produced it. Concatenating {@code tokens} over a pass gives the finished reply's generated
     * ids (a stop-sequence cut excluded - the holdback swallows the tail it never emits).
     */
    public record Delta(Channel channel, String text, IntSequence tokens) {
        public Delta {
            if (channel == null) throw new IllegalArgumentException("null channel");
            if (text == null || text.isEmpty()) throw new IllegalArgumentException("empty delta");
            if (tokens == null) throw new IllegalArgumentException("null tokens");
        }
    }

    /**
     * Where a running generation's deltas go. A blocking caller passes {@link #NONE} and reads the
     * finished {@link Completion}; a streaming one emits each delta and answers {@link #cancelled}.
     * Channels are separate because reasoning is not content: consumers show it differently, and
     * stop sequences arm on {@link Channel#CONTENT} only.
     */
    public interface ReplySink {

        ReplySink NONE = new ReplySink() {};

        /**
         * The reply's text as it arrives, as a lambda: media is dropped, the pass never cancelled.
         */
        static ReplySink of(Consumer<? super Delta> onDelta) {
            Objects.requireNonNull(onDelta, "onDelta");
            return new ReplySink() {
                @Override
                public void on(Delta delta) {
                    onDelta.accept(delta);
                }
            };
        }

        /** One fragment, already past the stop-sequence holdback on the content lane. */
        default void on(Delta delta) {}

        /**
         * Tool call {@code index} as the model writes it: raw text in the family's own call syntax,
         * without its opening and closing markers, and without what the prompt wrote of a forced
         * call. The parsed call arrives with the finished reply.
         */
        default void onToolCallText(int index, String text) {}

        /**
         * The reply's next part in a media {@link Modality}, as soon as it is decoded: a spoken
         * reply's next stretch of speech is a {@link Media.Audio}.
         */
        default void onMedia(Media part) {}

        /** Checked before every token: true ends the pass, and the caller gets no reply. */
        default boolean cancelled() {
            return false;
        }
    }

    /**
     * A finished generation in jinfer terms. {@link #cancelled} is derived: a cancelled pass has no
     * {@code reply} - there is no second boolean to disagree with; its {@code result} is null when
     * the cancel landed during prefill and the generator's own (aborted) result otherwise. {@code
     * stopped} means a stop sequence cut the content lane: the reply still carries the full text
     * and its record, and the caller truncates its own message with {@link TextStops#apply}. {@code
     * promptTokens} counts prepared model-input positions, including projected media rows and any
     * template scaffolding, special tokens, or implicit system text; {@code restoredTokens} is the
     * prefix of those positions restored from cache rather than recomputed. {@code reasoningTokens}
     * is what the reply spent in its reasoning span - part of the completion count, decoded at the
     * same rate as the visible answer and invisible in it; on a reasoning checkpoint a one-line
     * question can cost ten times its answer here, and this is the number that says so. Zero when
     * the pass was cancelled or the model did not reason.
     */
    public record Completion(
            Message reply,
            Generator.GenerationResult result,
            boolean stopped,
            int promptTokens,
            int restoredTokens,
            int reasoningTokens,
            PromptCache.Tier tier,
            SpeculativeDecoding.SpeculationResult speculation) {

        /** A cancelled pass has no reply; that is the whole of it. */
        public boolean cancelled() {
            return reply == null;
        }

        /** Present when the pass ran self-speculation - carries the acceptance counters. */
        public Optional<SpeculativeDecoding.SpeculationResult> speculated() {
            return Optional.ofNullable(speculation);
        }
    }

    /**
     * Runs a prepared request and parses the reply - the loop integrations would each write
     * (blocking and streaming): the parser seeded by encoding itself, the stop holdback that keeps
     * a could-still-be-a-stop suffix unemitted, cancellation checked per token, and ONE parse that
     * both streams the deltas and finishes the message (no second decode pass).
     *
     * <p>Blocking is streaming with a sink that discards: {@code complete(p, ReplySink.NONE)}.
     */
    public Completion complete(Prepared prepared, ReplySink out) {
        InferenceEvent event =
                InferenceEvent.started(modelName, InferenceEvent.CHAT, InferenceEvent.TEXT);
        long startedNanos = System.nanoTime();
        try {
            Completion completion = complete0(prepared, out, event, startedNanos);
            record(event, prepared, completion);
            return completion;
        } catch (RuntimeException | Error failure) {
            // the failures worth seeing are exactly the ones that would otherwise emit nothing
            event.errorType = failure.getClass().getSimpleName();
            throw failure;
        } finally {
            event.end();
            event.commit();
        }
    }

    /** Prepares, completes, and releases one request's copied media rows. */
    public Completion complete(Request request) {
        return complete(request, ReplySink.NONE);
    }

    /** Prepares, completes, and releases one request's copied media rows. */
    public Completion complete(Request request, ReplySink out) {
        try (Prepared prepared = prepare(request)) {
            return complete(prepared, out);
        }
    }

    /** Fills the telemetry event from a finished pass; a cancelled pass reports no reply. */
    private void record(InferenceEvent event, Prepared prepared, Completion completion) {
        event.inputTokens = prepared.promptTokens();
        event.cachedTokens = completion.restoredTokens();
        event.cacheTier = completion.tier().name().toLowerCase(Locale.ROOT);
        event.queueTime = Telemetry.takeQueueWait(); // 0 unless something queued this thread
        Generator.GenerationResult result = completion.result();
        if (result != null) {
            event.outputTokens = result.completionTokens();
            event.prefillTime = result.promptTime().toNanos();
            event.decodeTime = result.decodeTime().toNanos();
            event.finishReason = result.finishReason().name().toLowerCase(Locale.ROOT);
        }
        if (completion.cancelled()) event.finishReason = "cancelled";
        event.reasoningTokens = completion.reasoningTokens();
    }

    private Completion complete0(
            Prepared prepared, ReplySink out, InferenceEvent event, long startedNanos) {
        ReplyParser parser = prepared.encoded().parser();
        boolean speaks = prepared.output().contains(Modality.AUDIO);
        Spoken spoken = speaks ? new Spoken(voice(), prepared, out) : null;
        // the raw lane: no parser, decoded text only (pre-encoded completions)
        PendingUtf8 pending = parser == null ? new PendingUtf8() : null;
        StringBuilder rawText = parser == null ? new StringBuilder() : null;
        // over an empty stop list the holdback is a transparent pass-through, so there is no
        // "no stops" special case to carry. heldIds tracks the buffered fragments' tokens so a
        // flushed delta still re-encodes its text exactly.
        IntSequence.Builder[] heldIds = {IntSequence.newBuilder()};
        int[] reasoningTokens = {0};
        TextStops.Holdback watch =
                new TextStops.Holdback(
                        prepared.stops(),
                        text -> {
                            IntSequence tokens = heldIds[0].build();
                            heldIds[0] = IntSequence.newBuilder();
                            out.on(new Delta(Channel.CONTENT, text, tokens));
                        });
        Generator.GenerationListener listener =
                new Generator.GenerationListener() {
                    private boolean first = true;
                    private int call = -1; // the tool call being written, counted per reply
                    private PendingUtf8 callText;

                    @Override
                    public boolean onToken(int token) {
                        if (first) {
                            first = false;
                            event.timeToFirstToken = System.nanoTime() - startedNanos;
                        }
                        if (out.cancelled()) return false;
                        if (parser == null) {
                            if (loaded.stopTokens().contains(token)) return true;
                            PendingUtf8.Fragment fragment =
                                    pending.add(
                                            SpecialTokens.pieceBytes(loaded.tokenizer(), token),
                                            token);
                            if (fragment != null && !fragment.text().isEmpty()) {
                                rawText.append(fragment.text());
                                fragment.ids().forEachInt(heldIds[0]::add);
                                watch.accept(fragment.text());
                            }
                        } else {
                            boolean inCall = parser.channel() == Channel.TOOL_CALL;
                            int prevCall = parser.callIndex();
                            ReplyParser.Fragment fragment = parser.feed(token);
                            if (parser.channel() == Channel.TOOL_CALL) {
                                boolean reopened = parser.callIndex() != prevCall;
                                // opened by this token, re-opened, or seeded by the prompt
                                if (!inCall || reopened || callText == null) {
                                    flushCallText(out, call, callText);
                                    call++;
                                    callText = new PendingUtf8();
                                }
                                if (inCall && !reopened) {
                                    PendingUtf8.Fragment written =
                                            callText.add(
                                                    SpecialTokens.pieceBytes(
                                                            loaded.tokenizer(), token),
                                                    token);
                                    if (written != null && !written.text().isEmpty())
                                        out.onToolCallText(call, written.text());
                                }
                            } else if (inCall && callText != null) {
                                flushCallText(out, call, callText);
                                callText = null;
                            }
                            if (!fragment.text().isEmpty()) {
                                // the fragment's own lane, not the parser's post-feed channel:
                                // a marker flushes the pending bytes of the lane it CLOSES
                                if (!parser.reasoning()) {
                                    fragment.tokens().forEachInt(heldIds[0]::add);
                                    watch.accept(fragment.text());
                                } else {
                                    reasoningTokens[0] += fragment.tokens().length();
                                    out.on(
                                            new Delta(
                                                    Channel.REASONING,
                                                    fragment.text(),
                                                    fragment.tokens()));
                                }
                            }
                        }
                        // an ENDED reply grammar is the model's own end of turn: every further
                        // token is inert to the parse, so generating on only burns budget in
                        // silence - observed as whole completion halves lost to LENGTH after a
                        // stray control token
                        return !out.cancelled()
                                && !watch.stopped()
                                && (parser == null || !parser.ended());
                    }
                };
        Outcome outcome =
                generate(
                        prepared.encoded().prompt(),
                        prepared.sampler(),
                        prepared.maxOutputTokens(),
                        prepared.timeout(),
                        listener,
                        out::cancelled,
                        spoken);
        if (out.cancelled()) {
            // a cancelled pass ends silently: no reply, no completion callback upstream
            return new Completion(
                    null,
                    outcome.result(),
                    false,
                    prepared.promptTokens(),
                    outcome.restoredTokens(),
                    0,
                    outcome.tier(),
                    outcome.speculation());
        }
        watch.flush(); // release held-back chars (a stopped watch emits nothing past the cut)
        Generator.GenerationResult result = outcome.result();
        if (parser != null
                && parser.ended()
                && result.finishReason() == Generator.FinishReason.ABORT) {
            // the listener aborting FOR the ended grammar is a stop, not a client abort: the
            // family's reply language ended the turn exactly like a stop token would
            result =
                    new Generator.GenerationResult(
                            result.tokens(),
                            result.stopToken(),
                            Generator.FinishReason.STOP,
                            result.promptTime(),
                            result.decodeTime());
        }
        Message reply = finishReply(parser, pending, rawText);
        List<Content> content = new ArrayList<>(reply.content());
        if (spoken != null && spoken.spoke()) content.add(spoken.content(loaded.tokenizer()));
        reply = new Message(reply.role(), content, verbatim(prepared, result, spoken));
        return new Completion(
                reply,
                result,
                watch.stopped(),
                prepared.promptTokens(),
                outcome.restoredTokens(),
                reasoningTokens[0],
                outcome.tier(),
                outcome.speculation());
    }

    /**
     * The reply's record: the reply prefix the prompt owned, then every generated id, a speech
     * frame as {@link Verbatim#FRAME} with its codes aside, stamped with this load's seed.
     */
    private Verbatim verbatim(Prepared prepared, Generator.GenerationResult result, Spoken spoken) {
        IntSequence.Builder positions = IntSequence.newBuilder();
        positions.addAll(prepared.encoded().replyPrefix());
        IntSequence.Builder codes = IntSequence.newBuilder();
        int frame = 0;
        for (int id : result.tokens()) {
            if (spoken != null && id == spoken.placeholder) {
                positions.add(Verbatim.FRAME);
                for (int code : spoken.frames.get(frame++)) codes.add(code);
            } else {
                positions.add(id);
            }
        }
        return new Verbatim(loaded.seed(), positions.build(), codes.build());
    }

    private static void flushCallText(ReplySink out, int call, PendingUtf8 callText) {
        if (callText == null) return;
        PendingUtf8.Fragment tail = callText.flush();
        if (tail != null && !tail.text().isEmpty()) out.onToolCallText(call, tail.text());
    }

    /** The finished reply, from the same parse that streamed - or the raw lane's plain text. */
    private Message finishReply(ReplyParser parser, PendingUtf8 pending, StringBuilder rawText) {
        if (parser != null) return parser.finish();
        // a reply that ENDS mid-sequence leaves bytes buffered; without this drain they were
        // simply lost from the finished message (flush decodes permissively, so a genuinely
        // truncated character becomes U+FFFD rather than vanishing)
        PendingUtf8.Fragment tail = pending.flush();
        if (tail != null) rawText.append(tail.text());
        return new Message(Role.ASSISTANT, rawText.toString());
    }

    /**
     * One generation pass under the engine lock: {@link PromptCache#serve} picks the cheapest
     * source ({@link PromptCache.Tier}) and {@link #run} wires the pass. The listener's {@code
     * onIngested} is REPLACED by the cache's per-position tail hook - a listener cannot own it,
     * because the serving only exists for the pass's duration.
     */
    public Outcome generate(
            List<Batch> prompt,
            Sampler sampler,
            int maxOutputTokens,
            Duration timeout,
            Generator.GenerationListener listener) {
        return generate(prompt, sampler, maxOutputTokens, timeout, listener, () -> false, null);
    }

    /** As the public form, with the sink's cancellation consulted between prefill chunks. */
    Outcome generate(
            List<Batch> prompt,
            Sampler sampler,
            int maxOutputTokens,
            Duration timeout,
            Generator.GenerationListener listener,
            BooleanSupplier cancelled) {
        return generate(prompt, sampler, maxOutputTokens, timeout, listener, cancelled, null);
    }

    /** As above, the reply spoken when {@code spoken} is present. */
    Outcome generate(
            List<Batch> prompt,
            Sampler sampler,
            int maxOutputTokens,
            Duration timeout,
            Generator.GenerationListener listener,
            BooleanSupplier cancelled,
            Spoken spoken) {
        lock.lock();
        try {
            checkOpen();
            Outcome outcome =
                    run(prompt, sampler, maxOutputTokens, timeout, listener, cancelled, spoken);
            // sampled here, on the owning thread, while the lock still excludes other generations
            cacheSnapshot = cache.sample();
            return outcome;
        } finally {
            lock.unlock();
        }
    }

    /**
     * One generation pass, every model kind: the cache serves the prompt from the hottest thing
     * that matches (a live session it strictly extends, else the longest block prefix, else fresh
     * compute on a recycled state), then the pass decodes. The plain decoder joins each token to
     * the cache step-time through the {@code onIngested} hook, so the reply stays per-position
     * resumable and the retained stream stays in lockstep; a model with a ready draft head decodes
     * through its own verify loop instead, and its committed tokens join the cache in one bulk
     * adopt after the pass. A prefill cut short by cancellation or the deadline, or cancellation
     * landing after it, never decodes: cancellation yields no result, the deadline an empty TIMEOUT
     * one. Which layers exist (sessions-only, define-only, full) was decided once, at construction,
     * from the model and cache options.
     */
    @SuppressWarnings("unchecked")
    private <S extends ContextState> Outcome run(
            List<Batch> prompt,
            Sampler sampler,
            int maxOutputTokens,
            Duration timeout,
            Generator.GenerationListener listener,
            BooleanSupplier cancelled,
            Spoken spoken) {
        LanguageModel<?, ?, S> model = (LanguageModel<?, ?, S>) loaded.model();
        PromptCache<S> c = (PromptCache<S>) cache;
        // the facade validates the prompt (non-empty, fits the context) before any ingest
        long started = System.nanoTime();
        long timeoutNanos = timeout.isZero() ? 0L : timeout.toNanos();
        // the cooperative stop, consulted BETWEEN prefill chunks (never inside a forward):
        // client cancellation, or the pass's wall-clock deadline covering prefill AND decode
        BooleanSupplier interrupt =
                () ->
                        cancelled.getAsBoolean()
                                || (timeoutNanos > 0
                                        && System.nanoTime() - started >= timeoutNanos);
        return c.serve(
                prompt,
                (state, serving) -> {
                    if (!serving.prefillComplete()) {
                        // interrupted prefill: nothing generates from a partially-served state
                        return cancelled.getAsBoolean()
                                ? cancelledOutcome(serving)
                                : timeoutOutcome(serving);
                    }
                    // A fully restored prompt never consulted the prefill interrupt, and
                    // cancellation may arrive while the final chunk is in flight.
                    if (cancelled.getAsBoolean()) return cancelledOutcome(serving);

                    Duration remaining = timeout;
                    if (!timeout.isZero()) {
                        remaining = timeout.minusNanos(System.nanoTime() - started);
                        if (remaining.isNegative() || remaining.isZero()) {
                            return timeoutOutcome(serving);
                        }
                    }
                    Generator.Constraints constraints =
                            new Generator.Constraints(
                                    maxOutputTokens, remaining, loaded.stopTokens());
                    Generator.GenerationListener hook =
                            new Generator.GenerationListener() {
                                @Override
                                public boolean onToken(int token) {
                                    return listener.onToken(token);
                                }

                                @Override
                                public void onIngested(int token) {
                                    serving.tail(token);
                                }
                            };
                    // a model with a draft head decodes through its own verify loop instead of
                    // the plain one. Cache accounting differs: the plain loop ingests step-wise,
                    // so the per-token tail hook keeps the hot stream in lockstep; speculation
                    // verifies and ingests a whole BLOCK at once (the state is already past the
                    // tail when the listener runs), so its tokens join the cache in one bulk
                    // adopt after the pass - Serving.adopt exists for exactly this shape
                    SpeculativeDecoding.SpeculationResult speculation = null;
                    Generator.GenerationResult result;
                    if (spoken != null) {
                        result =
                                state.exclusively(
                                        () ->
                                                speak(
                                                        model,
                                                        state,
                                                        sampler,
                                                        constraints,
                                                        listener,
                                                        serving,
                                                        spoken));
                    } else if (model instanceof SpeculativeDecoding<?>
                            && ((SpeculativeDecoding<?>) model).speculationReady()
                            && speculationDepth > 0) {
                        Generator.GenerationListener tokenOnly =
                                new Generator.GenerationListener() {
                                    @Override
                                    public boolean onToken(int token) {
                                        return listener.onToken(token);
                                    }

                                    @Override
                                    public void onIngested(int token) {}
                                };
                        speculation =
                                ((SpeculativeDecoding<S>) model)
                                        .speculate(
                                                state,
                                                sampler,
                                                constraints,
                                                speculationDepth,
                                                tokenOnly);
                        serving.adopt(speculation.committed().toArray());
                        result =
                                new Generator.GenerationResult(
                                        speculation.emitted().toArray(),
                                        speculation.stopToken(),
                                        speculation.finishReason(),
                                        Duration.ZERO,
                                        speculation.decodeTime());
                    } else {
                        result =
                                Generator.generate(
                                        model, state, List.of(), sampler, constraints, hook);
                    }
                    result =
                            new Generator.GenerationResult(
                                    result.tokens(),
                                    result.stopToken(),
                                    result.finishReason(),
                                    serving.promptTime(),
                                    result.decodeTime());
                    return new Outcome(result, serving.restored(), serving.tier(), speculation);
                },
                interrupt);
    }

    /**
     * One reply that may speak, in the making: the speaker's inputs, and the record and audio it
     * leaves - every position the reply took and the speech as it streamed out. It speaks from its
     * first position, on the opener its request picked.
     */
    static final class Spoken {
        private final boolean transcribed;
        private final int rate, placeholder, mixedOpener;
        private final RandomGenerator random;
        private final ReplySink out;
        private final List<int[]> frames = new ArrayList<>();
        private final List<Media.Audio> audio = new ArrayList<>();
        // the transcript lane: the words spoken, between a mixed opener and its <|text_end|>
        private final IntSequence.Builder transcript = IntSequence.newBuilder();
        private boolean transcribing;

        Spoken(SpeechOutput<?> voice, Prepared prepared, ReplySink out) {
            this.transcribed = prepared.output().contains(Modality.TEXT);
            this.rate = voice.speechRate();
            this.placeholder = voice.framePlaceholder();
            this.mixedOpener = voice.opener(true);
            this.random = new SplittableRandom(prepared.seed());
            this.out = out;
            this.transcribing = transcribed;
        }

        /** A text token the reply took, in the lane the speaker gave it. */
        void text(int token, SpeechOutput.Lane lane) {
            if (lane == SpeechOutput.Lane.CONTROL) transcribing = token == mixedOpener;
            else if (transcribing) transcript.add(token);
        }

        /** Whether the reply spoke at all. */
        boolean spoke() {
            return !frames.isEmpty();
        }

        /** A frame the reply took: its audio out at once, its codes kept for the record. */
        void frame(SpeechOutput.Frame frame) {
            speak(frame.pcm());
            frames.add(frame.codes());
        }

        void speak(float[] pcm) {
            if (pcm.length == 0) return;
            Media.Audio chunk = new Media.Audio(pcm, rate, 1);
            audio.add(chunk);
            out.onMedia(chunk);
        }

        /** What was said: the whole clip, captioned with the transcript lane's words. */
        Content.Media content(Tokenizer tokenizer) {
            IntSequence words = transcript.build();
            return new Content.Media(
                    audio.isEmpty()
                            ? new Media.Audio(new float[0], rate, 1)
                            : Media.Audio.concat(audio),
                    null,
                    words.isEmpty() ? Optional.empty() : Optional.of(tokenizer.decode(words)));
        }
    }

    /**
     * The spoken decode loop, under {@link Generator}'s contract - every sampled token reaches the
     * listener, the final one is never ingested, the deadline gates new work, the context is the
     * wall - over positions that are either a text token this loop samples or a frame the model
     * speaks. Every ingested position joins the cache's stream, a frame by its row's fingerprint,
     * so the reply stays resumable like any other. Its tokens record a frame as the family's
     * placeholder id.
     */
    @SuppressWarnings("unchecked")
    private <S extends ContextState> Generator.GenerationResult speak(
            LanguageModel<?, ?, S> model,
            S state,
            Sampler sampler,
            Generator.Constraints constraints,
            Generator.GenerationListener listener,
            PromptCache.Serving serving,
            Spoken spoken) {
        int capacity = state.contextCapacity();
        int room = capacity - state.position();
        int max =
                constraints.maxOutputTokens() == Generator.Constraints.UNLIMITED
                        ? room
                        : Math.min(constraints.maxOutputTokens(), room);
        long start = System.nanoTime();
        long timeoutNanos = constraints.timeout().isZero() ? 0L : constraints.timeout().toNanos();
        int vocab = model.configuration().vocabularySize();
        IntSequence.Builder generated = IntSequence.newBuilder();
        Generator.FinishReason finish = Generator.FinishReason.LENGTH;
        OptionalInt stop = OptionalInt.empty();
        SpeechOutput<S> voice = (SpeechOutput<S>) model;
        try (SpeechOutput.Speaker speaker =
                voice.speaker(state, spoken.transcribed, spoken.random)) {
            boolean traced = new DecodeEvent().isEnabled(); // once, as Generator decides
            for (int n = 0; n < max; n++) {
                if (timeoutNanos > 0 && System.nanoTime() - start >= timeoutNanos) {
                    finish = Generator.FinishReason.TIMEOUT;
                    break;
                }
                DecodeEvent decode = traced ? new DecodeEvent() : null;
                if (decode != null) decode.begin();
                try {
                    if (!speaker.textNext()) {
                        if (state.position() >= capacity) break;
                        SpeechOutput.Frame frame = speaker.frame();
                        spoken.frame(frame); // its audio goes out before the backbone steps
                        model.ingest(state, frame.row());
                        serving.tail(frame.row());
                        generated.add(spoken.placeholder);
                        if (spoken.out.cancelled()) {
                            finish = Generator.FinishReason.ABORT;
                            break;
                        }
                        continue;
                    }
                    int token = sampler.sampleToken(model.logits(state));
                    if (token < 0 || token >= vocab)
                        throw new IllegalArgumentException(
                                "sampler returned token id "
                                        + token
                                        + " out of range [0, "
                                        + vocab
                                        + ")");
                    SpeechOutput.Lane lane =
                            constraints.stopTokens().contains(token)
                                    ? SpeechOutput.Lane.END
                                    : speaker.text(token);
                    boolean keepGoing =
                            lane == SpeechOutput.Lane.CONTROL
                                    ? !spoken.out.cancelled()
                                    : listener.onToken(token);
                    if (lane == SpeechOutput.Lane.END) {
                        finish = Generator.FinishReason.STOP;
                        stop = OptionalInt.of(token);
                        break;
                    }
                    generated.add(token);
                    if (!keepGoing) {
                        finish = Generator.FinishReason.ABORT;
                        break;
                    }
                    if (n + 1 >= max || state.position() >= capacity) break; // LENGTH: not fed
                    model.ingest(state, Batch.step(token));
                    serving.tail(token);
                    spoken.text(token, lane);
                } finally {
                    if (decode != null) {
                        decode.end();
                        decode.commit();
                    }
                }
            }
            // a cancelled reply hears nothing more: the decoder's tail goes out only on an end
            if (finish != Generator.FinishReason.ABORT) spoken.speak(speaker.flush());
        }
        return new Generator.GenerationResult(
                generated.build().toArray(),
                stop,
                finish,
                Duration.ZERO,
                Duration.ofNanos(System.nanoTime() - start));
    }

    /** Cancellation is silent: no reply and no generation result. */
    private static Outcome cancelledOutcome(PromptCache.Serving serving) {
        return new Outcome(null, serving.restored(), serving.tier(), null);
    }

    /** A whole-pass deadline exhausted by prefill never enters either decoder. */
    private static Outcome timeoutOutcome(PromptCache.Serving serving) {
        return new Outcome(
                new Generator.GenerationResult(
                        new int[0],
                        OptionalInt.empty(),
                        Generator.FinishReason.TIMEOUT,
                        serving.promptTime(),
                        Duration.ZERO),
                serving.restored(),
                serving.tier(),
                null);
    }

    // ---- cached prompts: define / freeze / save on the one PromptCache ----

    /**
     * Encode via the native codec only - cached prompts are a prefix-stability bet the Jinja
     * whole-render cannot honor. Throws {@link UnsupportedOperationException} when the model has no
     * native codec; integrations map it.
     */
    public Encoded encodeNative(Conversation conversation) {
        lock.lock();
        try {
            checkOpen();
            return encodeNative(conversation, MemoryAllocators.ofArena(Arena.ofAuto()));
        } finally {
            lock.unlock();
        }
    }

    private Encoded encodeNative(Conversation conversation, MemoryArena<MemorySegment> mediaRows) {
        ChatTemplate template =
                loaded.template()
                        .orElseThrow(
                                () ->
                                        new UnsupportedOperationException(
                                                "cached prompts need a native chat-template codec;"
                                                    + " this model only has the Jinja whole-render"
                                                    + " (no prefix-stability guarantee)"));
        List<Batch> prompt = new ArrayList<>();
        try {
            ChatTemplate.ReplyState state =
                    template.encode(conversation, ENCODE_BATCH, b -> prompt.add(own(b, mediaRows)));
            return new Encoded(List.copyOf(prompt), state.parser(), state.replyPrefix());
        } catch (UnsupportedConversation punt) {
            // a reply-codec-only family frames through the whole-render - no prefix stability
            throw new UnsupportedOperationException(
                    "cached prompts need a native chat-template codec; " + punt.getMessage());
        }
    }

    /** Pins exactly the prompt {@link #prepare} would encode for {@code request}. */
    public void definePrompt(Request request) {
        definePrompt(conversation(request));
    }

    /**
     * Defines (prefills) a cached prompt: dedups against the tree, commits one block per encoded
     * batch (turn boundaries), or one block for the reusable prefix when its fixed checkpoint
     * overhead exceeds the configured limit, then discards the working state: the blocks hold the
     * KV. A caller that will {@link #prepare} a request pins with {@link #definePrompt(Request)}
     * instead: the thinking floor can render a different prompt than the flag alone.
     */
    public void definePrompt(Conversation prefix) {
        Arena memory = Arenas.newCrossThread();
        lock.lock();
        try {
            checkOpen();
            cache.define(encodeNative(prefix, MemoryAllocators.ofArena(memory)).prompt());
            cacheSnapshot = cache.sample(); // a define changes blocks/bytes like a pass does
        } finally {
            lock.unlock();
            Arenas.close(memory);
        }
    }

    /**
     * A NEW artifact from the whole block layer (mounted base + everything computed) at {@code out}
     * - refuses this engine's own catalog ({@link #savePrompts} is that write-back).
     */
    public void freezePrompts(Path out) {
        lock.lock();
        try {
            checkOpen();
            cache.export(out);
        } finally {
            lock.unlock();
        }
    }

    /**
     * The accumulating write-back: appends every block computed since boot to this engine's own
     * catalog (append-only, safe against the mounted mapping). A no-op without a read-write
     * catalog. Holds the generation lock across the file IO - generations queue behind it, which is
     * why the server saves at shutdown.
     */
    public void savePrompts() {
        lock.lock();
        try {
            checkOpen();
            cache.save();
        } finally {
            lock.unlock();
        }
    }

    /** Test seam: the block layer's stats line (see {@link PromptCache#treeStats}). */
    public String promptStats() {
        lock.lock();
        try {
            return cache.treeStats();
        } finally {
            lock.unlock();
        }
    }

    /**
     * Test seam: retained-session occupancy, prefix-hit count, and how many contexts this engine
     * ever allocated.
     */
    public String sessionStats() {
        lock.lock();
        try {
            PromptCache.Sample s = cache.sample();
            return "sessions="
                    + s.retainedSessions()
                    + " hits="
                    + s.sessionHits()
                    + " allocations="
                    + s.stateAllocations();
        } finally {
            lock.unlock();
        }
    }

    /**
     * The block tree's latest health reading, or a zeroed sample when there is no tree (codec-less
     * model, or a zero block budget). Safe from any thread: the tree itself is confined to the
     * generation lock, so this returns the snapshot published after each pass - what the JFR gauge
     * samples and what a server's /props reports.
     */
    public PromptCache.Sample cacheSample() {
        return cacheSnapshot;
    }

    /** The projected-media cache's latest health reading (hits, misses, oversized refusals). */
    public MediaEncodingCache.Sample mediaCacheSample() {
        return mediaCache.sample();
    }

    /** Whether the block layer exists for this model (codec present, blocks not disabled). */
    public boolean blockCaching() {
        return cache.blockCaching();
    }

    /** Maximum prompt plus completion positions this engine instance serves. */
    public int contextCapacity() {
        return cache.contextCapacity();
    }

    /** Whether this loaded model has an attached, ready self-speculation companion. */
    public boolean speculationReady() {
        return loaded.model() instanceof SpeculativeDecoding<?> capable
                && capable.speculationReady();
    }
}
