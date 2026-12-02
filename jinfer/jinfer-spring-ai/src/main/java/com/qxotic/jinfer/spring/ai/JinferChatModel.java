package com.qxotic.jinfer.spring.ai;

import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.Channel;
import com.qxotic.jinfer.chat.ChatBackend;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.Modality;
import com.qxotic.jinfer.chat.TextStops;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.codecs.VideoSampler;
import com.qxotic.jinfer.hub.ModelStore;
import com.qxotic.jinfer.llm.Generator;
import com.qxotic.jinfer.llm.Grammar;
import com.qxotic.jinfer.media.Media;
import io.micrometer.observation.Observation;
import io.micrometer.observation.ObservationRegistry;
import io.micrometer.observation.contextpropagation.ObservationThreadLocalAccessor;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.part.MediaPart;
import org.springframework.ai.chat.messages.part.MessagePart;
import org.springframework.ai.chat.messages.part.ReasoningPart;
import org.springframework.ai.chat.messages.part.StreamingPartIndexer;
import org.springframework.ai.chat.messages.part.StreamingParts;
import org.springframework.ai.chat.messages.part.TextPart;
import org.springframework.ai.chat.messages.part.ToolCallPart;
import org.springframework.ai.chat.metadata.ChatGenerationMetadata;
import org.springframework.ai.chat.metadata.ChatResponseMetadata;
import org.springframework.ai.chat.metadata.DefaultUsage;
import org.springframework.ai.chat.metadata.EmptyRateLimit;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.model.MessageAggregator;
import org.springframework.ai.chat.observation.ChatModelObservationContext;
import org.springframework.ai.chat.observation.ChatModelObservationConvention;
import org.springframework.ai.chat.observation.ChatModelObservationDocumentation;
import org.springframework.ai.chat.observation.DefaultChatModelObservationConvention;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.model.tool.ToolCallingChatOptions;
import org.springframework.ai.tool.ToolCallback;
import reactor.core.publisher.Flux;
import reactor.core.publisher.FluxSink;

/**
 * Spring AI {@link ChatModel} backed by jinfer: in-process CPU inference over a local GGUF.
 * Prompting goes native-first through the model's hand-written, oracle-validated chat-template
 * codec (token-exact, injection-inert) and falls back to a scrubbed Jinja whole-render for unported
 * models or unframeable requests.
 *
 * <p>Concurrency contract: an instance is ONE serial inference pipeline - concurrent requests queue
 * fairly on it. For a second pipeline, load the weights once into YOUR arena ({@code
 * Models.load(path, arena)}) and build each pipeline with {@code model(loaded)}: pipelines share
 * the weights and nothing else, for the price of a context each. Footprint: an instance holds its
 * weights, up to the configured number of retained full-context states, plus the block layer's KV
 * (every served conversation, best-effort within a 2 GiB LRU-evicted RAM-only budget; defined
 * prompts are pinned intent within it).
 *
 * <p>Three cache controls with distinct jobs: {@code withCachedPrompt} defines a shared prefix
 * (prefilled once, restored per request - the system-prompt/tools/few-shot case); {@code
 * Builder.retainedSessions} keeps finished CONVERSATION states warm for append-only multi-turn
 * reuse (in-RAM, gone at close); {@code saveCachedPrompts}/{@code Builder.promptCache} persist the
 * defined prompts as an immutable artifact that mounts zero-prefill in later processes. None
 * changes output - byte-identity to a cold run is the law.
 *
 * <p>Run with jinfer's JVM flags: {@code --add-modules jdk.incubator.vector
 * --enable-native-access=ALL-UNNAMED}.
 */
public final class JinferChatModel implements ChatModel, AutoCloseable {

    private static final String PROVIDER = "jinfer";
    private static final Logger LOG = LoggerFactory.getLogger(JinferChatModel.class);
    private static final ChatModelObservationConvention DEFAULT_CONVENTION =
            new DefaultChatModelObservationConvention();

    final ChatBackend engine;
    final JinferChatOptions options;
    final ObservationRegistry observationRegistry;
    final ChatModelObservationConvention observationConvention; // null = the default convention
    // the engine's recent replies, shared by every view: an echo of one replays the exact tokens
    // the model generated
    final Replies replies;
    // cached-prompt view state: EMPTY for the base model. Converted to jinfer types ONCE at view
    // creation (media decoded once, not per request); a view's conversations all start with this
    // prefix, its KV restored from the engine's block tree instead of re-prefilled.
    final VideoSampler videoSampler;
    final CachedPrompt prefix;
    // per view (never copied): the first tools override warns once, then stays quiet
    private final AtomicBoolean warnedToolsOverride = new AtomicBoolean();

    /**
     * The builder's two cache knobs as the cache's own record. Read-only: this mounts a catalog to
     * SERVE, never to write - a provider embedded in an application must not append to a file the
     * application did not ask it to write.
     */
    private static PromptCache.Options cacheOptions(
            Path promptCache, int retainedSessions, int contextCapacity) {
        var options = PromptCache.Options.DEFAULTS.withRetainedSessions(retainedSessions);
        options =
                options.withContextCapacity(contextCapacity); // past the model\'s, refused at build
        return options.withCatalog(promptCache, true);
    }

    private JinferChatModel(Builder b) {
        PromptCache.Options cacheOptions =
                cacheOptions(b.promptCache, b.retainedSessions, b.contextCapacity);
        this.engine =
                b.backend != null
                        ? b.backend
                        : b.loaded == null
                                ? new ChatEngine(b.modelPath, b.companionPaths, cacheOptions)
                                : new ChatEngine(
                                        b.loaded,
                                        b.modelName == null
                                                ? b.loaded.model().getClass().getSimpleName()
                                                : b.modelName,
                                        cacheOptions);
        // the engine above is live (weights mapped) - anything that throws from here on must
        // free it, or a failed build() leaks a GB-scale ofShared arena with no backstop
        try {
            if (b.speculationDepth != null) {
                engine.speculationDepth(b.speculationDepth);
            }
            this.videoSampler = b.videoSampler;
            this.replies = new Replies();
            this.prefix = CachedPrompt.NONE;
            this.observationRegistry =
                    b.observationRegistry == null
                            ? ObservationRegistry.NOOP
                            : b.observationRegistry;
            this.observationConvention = b.observationConvention;
            // precedence: request > options > the container's recommendation (general.sampling.*)
            // > port author recommendation > the engine baseline (SamplingDefaults.DEFAULT_*)
            this.options =
                    resolveDefaults(engine.modelName(), engine.samplingDefaults(), b.options);
            validate(this.options);
        } catch (RuntimeException | Error e) {
            close(
                    engine::close,
                    e); // frees the engine-owned weights arena; borrowed weights stay alive
            throw e;
        }
    }

    /** Close-on-failure that keeps the ORIGINAL failure primary if close() itself throws. */
    private static void close(Runnable close, Throwable failure) {
        try {
            close.run();
        } catch (RuntimeException | Error e) {
            failure.addSuppressed(e);
        }
    }

    static JinferChatOptions resolveDefaults(
            String model, LoadedModel.SamplingDefaults recommended, JinferChatOptions configured) {
        JinferChatOptions.Builder effective =
                JinferChatOptions.builder()
                        .model(model)
                        .temperature(toDouble(recommended.temperature()))
                        .topP(toDouble(recommended.topP()))
                        .topK(recommended.topK())
                        .minP(toDouble(recommended.minP()));
        if (configured != null) effective.combineWith(configured.mutate());
        return effective.build();
    }

    private static Double toDouble(Float value) {
        return value == null ? null : value.doubleValue();
    }

    private JinferChatModel(JinferChatModel base, CachedPrompt prefix) {
        this.engine = base.engine;
        this.options = base.options;
        this.observationRegistry = base.observationRegistry;
        this.observationConvention = base.observationConvention;
        this.videoSampler = base.videoSampler;
        this.replies = base.replies;
        this.prefix = prefix;
    }

    /**
     * A model view whose conversations all start with {@code prefixMessages}, offering {@code
     * tools} as the view's DEFAULT tool set - both prefilled ONCE into the engine's block tree,
     * restored (not recomputed) on every call. Composable: calling this on a view branches on its
     * prefix. Immutable, shares the base engine; a view's prefix is pinned intent, where the base
     * model's traffic is cached best-effort.
     *
     * <p>Tools follow the standard parameter precedence, request over defaults: a request that
     * states none offers the welded set (a ChatClient re-stating the SAME set lands on the cache
     * too); a request that states a different set is served with ITS tools, byte-identical to the
     * base model - a cache changes latency, never behavior - but forfeits the prepaid prefill for
     * that call. The usage's cache-read count on every response tells which happened; the first
     * override also warns once on stderr.
     *
     * <p>There is deliberately NO messages-only overload: the prepaid frame includes the tool
     * declarations, so passing {@code List.of()} is the caller acknowledging this view welds no
     * tools - the cache is not tools-independent, and the signature should not suggest it is.
     *
     * <p>(The tree serves the BASE model too: every conversation on a codec model is resumed from
     * and committed to it, best-effort within the block budget. Defined views still work through an
     * explicitly mounted artifact.)
     *
     * <p>Typical shape:
     *
     * <pre>{@code
     * var base = JinferChatModel.builder().modelPath(gguf).build();
     * var support = base.withCachedPrompt(List.of(SYSTEM_PROMPT), TOOLS); // prefilled ONCE
     * support.chat(...);            // restores the prefix, ingests only the request
     * var billing = support.withCachedPrompt(List.of(BILLING_ADDENDUM), List.of()); // branches
     * }</pre>
     */
    public JinferChatModel withCachedPrompt(
            List<org.springframework.ai.chat.messages.Message> prefixMessages,
            List<ToolCallback> tools) {
        Objects.requireNonNull(prefixMessages, "prefixMessages");
        Objects.requireNonNull(tools, "tools");
        return withPrefix(
                prefix.merge(
                        JinferMappings.toMessages(prefixMessages, videoSampler, replies),
                        JinferMappings.toTools(tools)));
    }

    private JinferChatModel withPrefix(CachedPrompt merged) {
        engine.definePrompt(merged.conversation(options.getThinking() != Boolean.FALSE));
        return new JinferChatModel(this, merged);
    }

    /** Freezes every prompt defined so far (plus any mounted base) into one artifact. */
    public void saveCachedPrompts(Path out) {
        engine.freezePrompts(out);
    }

    @Override
    public JinferChatOptions getOptions() {
        return options;
    }

    /** Framework types mapped away; every policy below this line lives in {@link ChatEngine}. */
    private ChatBackend.PreparedRequest prepare(Prompt prompt) {
        return prepare(
                prompt, JinferMappings.toMessages(prompt.getInstructions(), videoSampler, replies));
    }

    /** As {@link #prepare(Prompt)}, the prompt's messages already mapped: media decoded once. */
    private ChatBackend.PreparedRequest prepare(Prompt prompt, List<Message> request) {
        JinferChatOptions options = JinferChatOptions.from(prompt.getOptions());
        validate(options);
        List<ToolCallback> callbacks = options.getToolCallbacks();
        // request > view default (CachedPrompt.resolveTools, THE precedence rule): an override
        // is served correctly (byte-identical to the base model) at full prefill - a cache
        // changes latency, never behavior - and warns once so a wiring bug stays discoverable
        List<Tool> tools =
                prefix.resolveTools(
                        callbacks == null || callbacks.isEmpty()
                                ? null
                                : JinferMappings.toTools(callbacks));
        boolean cached = prefix.serves(tools);
        if (!cached && !prefix.isEmpty() && warnedToolsOverride.compareAndSet(false, true)) {
            LOG.warn(prefix.toolsOverrideWarning(tools));
        }
        List<Message> messages = new ArrayList<>(prefix.messages());
        messages.addAll(request);
        // a spoken reply does not reason: allowing audio turns thinking off, as the server does,
        // so one option opens the voice
        boolean speaks =
                options.getOutputModalities() != null
                        && options.getOutputModalities().contains(Modality.AUDIO);
        ChatEngine.Request lowered =
                new ChatEngine.Request(
                        messages,
                        tools,
                        options.getThinking() != Boolean.FALSE && !speaks,
                        options.getMaxTokens() == null ? -1 : options.getMaxTokens(),
                        options.getMaxReasoningTokens(),
                        options.getReasoningCutoffMessage(),
                        options.getTimeout() == null ? Duration.ZERO : options.getTimeout(),
                        engine.samplingDefaults()
                                .resolve(
                                        options.getTemperature() == null
                                                ? null
                                                : options.getTemperature().floatValue(),
                                        options.getTopP() == null
                                                ? null
                                                : options.getTopP().floatValue(),
                                        options.getTopK(),
                                        options.getMinP() == null
                                                ? null
                                                : options.getMinP().floatValue(),
                                        options.getSeed()),
                        grammar(options),
                        ChatEngine.ForcedTool.NONE, // Spring AI has no forced-tool-call knob
                        options.getStopSequences(),
                        null, // Spring AI has no chat_template_kwargs equivalent
                        options.getOutputModalities()); // null = text alone
        return engine.prepare(lowered);
    }

    /**
     * Grammar-constrained output (llama.cpp-style token masking): the schema is compiled to a GBNF
     * grammar whose automaton masks the logits so invalid JSON is unrepresentable, not just
     * unlikely. Compiling it is the framework-shaped half (Spring AI spells a schema as JSON text);
     * the think gating and the dead-end stop token are the engine's. Specs are cached per (schema,
     * vocab), so repeated schemas reuse the compiled masks.
     *
     * <p>Grammar ONLY: this adapter never restates the schema in the prompt. Spring AI's own {@code
     * BeanOutputConverter} appends it as format instructions on the paths that use it, and where it
     * does not ({@code useProviderStructuredOutput}, or a caller setting {@code outputSchema}),
     * saying it is the caller's to do - see the package docs. (The langchain4j adapter is the other
     * way round: AiServices says nothing, so it appends one line, {@code describeSchema}.)
     *
     * <p>The constraint as GBNF source - a schema compiled to one, or a raw grammar as given; the
     * engine compiles the family's constrained selection. Both at once is a contradiction, refused.
     */
    static String grammar(JinferChatOptions options) {
        String schema = options.getOutputSchema(), grammar = options.getGrammar();
        if (schema != null && grammar != null) {
            throw new IllegalArgumentException(
                    "outputSchema and grammar both set: a schema compiles to a grammar, choose"
                            + " one");
        }
        if (grammar != null) return grammar;
        return schema == null ? null : Grammar.schemaGbnf(JinferMappings.jsonMap(schema));
    }

    @Override
    public ChatResponse call(Prompt prompt) {
        Prompt effective = effectivePrompt(prompt, options);
        ChatModelObservationContext observationContext =
                ChatModelObservationContext.builder()
                        .prompt(effective)
                        .provider(PROVIDER)
                        .streaming(false)
                        .build();
        return ChatModelObservationDocumentation.CHAT_MODEL_OPERATION
                .observation(
                        observationConvention,
                        DEFAULT_CONVENTION,
                        () -> observationContext,
                        observationRegistry)
                .observe(
                        () -> {
                            ChatResponse response = doCall(effective);
                            observationContext.setResponse(response);
                            return response;
                        });
    }

    /**
     * The complete request seen by observation, validation and execution: request values over the
     * model's defaults. Tools follow Spring AI's own rule ({@link
     * ToolCallingChatOptions#mergeToolCallbacks}): a request that names tools replaces the
     * defaults' list, one that names none inherits it. {@code combineWith} concatenates the two
     * lists instead, which declared every default tool twice (ChatClient already folds the defaults
     * into the request) and let no request drop them.
     */
    static Prompt effectivePrompt(Prompt requestedPrompt, JinferChatOptions defaults) {
        ChatOptions requested = requestedPrompt.getOptions();
        if (requested == null) return new Prompt(requestedPrompt.getInstructions(), defaults);
        JinferChatOptions request = JinferChatOptions.from(requested);
        JinferChatOptions effective =
                defaults.mutate()
                        .combineWith(request.mutate())
                        .toolCallbacks(
                                ToolCallingChatOptions.mergeToolCallbacks(
                                        request.getToolCallbacks(), defaults.getToolCallbacks()))
                        .toolContext(
                                ToolCallingChatOptions.mergeToolContext(
                                        request.getToolContext(), defaults.getToolContext()))
                        .build();
        return new Prompt(requestedPrompt.getInstructions(), effective);
    }

    private ChatResponse doCall(Prompt prompt) {
        try (ChatBackend.PreparedRequest p = prepare(prompt)) {
            ChatEngine.Completion done = engine.complete(p, ChatEngine.ReplySink.NONE);
            AssistantMessage ai = JinferMappings.toAssistantMessage(done.reply());
            if (done.stopped()) {
                ai = ai.mutate().content(TextStops.apply(ai.getText(), p.stops()).text()).build();
            } else {
                replies.remember(ai, done.reply().verbatim()); // the reply as delivered
            }
            return response(ai, done, UUID.randomUUID().toString());
        }
    }

    /**
     * Blocking, idempotent: waits out any in-flight request (including a live stream), then frees
     * the pooled session states' arenas and the cached-prompt blobs deterministically; later use of
     * this model (or any view sharing its engine) fails with IllegalStateException.
     *
     * <p>Weights are freed too, LAST and only if this model loaded them: mapped tensor pages are
     * kernel-reclaimable, but load-time conversions and repacks are anonymous memory that a
     * GC-managed arena would free only at a GC a native-heavy JVM never runs. A model built with
     * {@code model(...)} borrows its weights instead - close YOUR arena after it, never before.
     */
    @Override
    public void close() {
        engine.close();
    }

    /** The in-process engine, for tests reading its cache metrics; fails over another backend. */
    ChatEngine localEngine() {
        if (engine instanceof ChatEngine local) return local;
        throw new IllegalStateException("not an in-process engine: " + engine.getClass().getName());
    }

    /**
     * Streams delta chunks, each a {@link TextPart} or a {@link ReasoningPart} stamped with its
     * content block index ({@link StreamingParts}), so {@code ChatClient} and {@link
     * MessageAggregator} keep reasoning off the content lane; the final chunk carries the tool
     * calls, complete, with the finish reason and usage. Generation runs on the engine's single
     * lazy driver thread; cancellation aborts the pass silently.
     */
    @Override
    public Flux<ChatResponse> stream(Prompt prompt) {
        Prompt effective = effectivePrompt(prompt, options);
        // the media decoded once, for the validation below and every subscription
        List<Message> request =
                JinferMappings.toMessages(effective.getInstructions(), videoSampler, replies);
        // invalid requests throw here, not on the thread: prepare once eagerly and hand the
        // validated Prepared to the first subscription (re-subscriptions re-prepare fresh)
        AtomicReference<ChatBackend.PreparedRequest> initial =
                new AtomicReference<>(prepare(effective, request));
        // per-subscription observation state: a flux is re-subscribable, and a shared
        // Observation would race on start()/setResponse across subscriptions
        return Flux.deferContextual(
                view -> {
                    ChatModelObservationContext observationContext =
                            ChatModelObservationContext.builder()
                                    .prompt(effective)
                                    .provider(PROVIDER)
                                    .streaming(true)
                                    .build();
                    Observation observation =
                            ChatModelObservationDocumentation.CHAT_MODEL_OPERATION.observation(
                                    observationConvention,
                                    DEFAULT_CONVENTION,
                                    () -> observationContext,
                                    observationRegistry);
                    observation.parentObservation(
                            (Observation)
                                    view.getOrDefault(ObservationThreadLocalAccessor.KEY, null));
                    observation.start();
                    Flux<ChatResponse> events =
                            Flux.create(
                                    sink ->
                                            engine.stream(
                                                    () -> {
                                                        // prepare can fail on the driver thread
                                                        // (the engine closed while this was
                                                        // queued): the sink must hear it, or the
                                                        // subscriber waits forever
                                                        ChatBackend.PreparedRequest first =
                                                                initial.getAndSet(null);
                                                        try (ChatBackend.PreparedRequest p =
                                                                first != null
                                                                        ? first
                                                                        : prepare(
                                                                                effective,
                                                                                request)) {
                                                            streamInto(p, sink);
                                                        } catch (Throwable t) {
                                                            sink.error(t);
                                                        }
                                                    }));
                    return new MessageAggregator()
                            .aggregate(events, observationContext::setResponse)
                            .doOnError(observation::error)
                            .doFinally(signal -> observation.stop())
                            .contextWrite(
                                    c -> c.put(ObservationThreadLocalAccessor.KEY, observation));
                });
    }

    private void streamInto(ChatBackend.PreparedRequest p, FluxSink<ChatResponse> sink) {
        AtomicBoolean cancelled = new AtomicBoolean();
        sink.onCancel(() -> cancelled.set(true));
        sink.onDispose(() -> cancelled.set(true));
        // one response: its chunks share the id the aggregator groups indexed parts by, and
        // the indexer gives each run of deltas (reasoning, then text) its content block index
        String id = UUID.randomUUID().toString();
        StreamingPartIndexer indexer = new StreamingPartIndexer();
        try {
            ChatEngine.Completion done =
                    engine.complete(
                            p,
                            new ChatEngine.ReplySink() {
                                boolean reasoning; // a non-blank reasoning delta has streamed

                                @Override
                                public void on(ChatEngine.Delta delta) {
                                    if (delta.channel() == Channel.CONTENT) {
                                        sink.next(
                                                chunk(
                                                        indexer.stamp(TextPart.of(delta.text())),
                                                        id));
                                    } else if (delta.channel() == Channel.REASONING) {
                                        // reasoning streams too, as its own part; a span of
                                        // blanks is no reasoning (the parse drops it), so its
                                        // leading blanks open no run of their own
                                        if (!reasoning && delta.text().isBlank()) return;
                                        reasoning = true;
                                        sink.next(
                                                chunk(
                                                        indexer.stamp(
                                                                ReasoningPart.of(delta.text())),
                                                        id));
                                    }
                                    // other channels are structural: a claimed call span surfaces
                                    // nothing until the finished reply's parsed calls
                                }

                                @Override
                                public void onMedia(Media part) {
                                    // a stretch of speech is its own chunk, a WAV media part; not
                                    // stamped, as the aggregator carries no media: the words are
                                    // the transcript deltas above, the audio is for a subscriber
                                    // to collect
                                    if (part instanceof Media.Audio clip)
                                        sink.next(
                                                chunk(
                                                        MediaPart.of(JinferMappings.audio(clip)),
                                                        id));
                                }

                                @Override
                                public boolean cancelled() {
                                    return cancelled.get();
                                }
                            });
            if (done.cancelled()) return; // cancelled subscriptions end silently
            // the final chunk: no text (the deltas carried it), but the tool calls the stream
            // never showed, complete, and the metadata, from the same parse that streamed
            AssistantMessage parsed = JinferMappings.toAssistantMessage(done.reply());
            // what the chunks add up to, for a subscriber that aggregates them as ChatClient does
            if (!done.stopped()) replies.remember(parsed, done.reply().verbatim());
            List<MessagePart> calls = new ArrayList<>();
            for (AssistantMessage.ToolCall call : parsed.getToolCalls())
                calls.add(indexer.stamp(ToolCallPart.of(call)));
            if (calls.isEmpty()) calls.add(TextPart.of("")); // a chunk's text is never null
            AssistantMessage ai =
                    AssistantMessage.builder()
                            .parts(calls)
                            .properties(parsed.getMetadata())
                            .build();
            sink.next(response(ai, done, id));
            sink.complete();
        } catch (Throwable e) {
            sink.error(e);
        }
    }

    static ChatResponse chunk(MessagePart part, String id) {
        return new ChatResponse(
                List.of(new Generation(AssistantMessage.builder().part(part).build())),
                ChatResponseMetadata.builder().id(id).build());
    }

    // topK is NOT rejected here: it is a supported sampling knob (the builder exposes it, the
    // port's recommendation seeds it, the sampler receives it). A guard here once predated that
    // support and, because runtime options merge over the defaults, it rejected EVERY request on
    // a model whose port recommends a top_k - gemma4 does.
    private void validate(JinferChatOptions o) {
        if (o.getFrequencyPenalty() != null)
            throw new IllegalArgumentException("frequencyPenalty is not supported");
        if (o.getPresencePenalty() != null)
            throw new IllegalArgumentException("presencePenalty is not supported");
        if (o.getModel() != null && !o.getModel().equals(engine.modelName()))
            throw new IllegalArgumentException(
                    "per-request model is not supported: this model IS '"
                            + engine.modelName()
                            + "' (one loaded GGUF per instance)");
        checkRanges(o);
        try {
            engine.requireThinkingRenderable(o.getThinking() != Boolean.FALSE);
        } catch (UnsupportedOperationException e) {
            throw new IllegalArgumentException(e.getMessage(), e);
        }
    }

    /** The sampler's ranges, so a bad value fails naming the option, not with a bare message. */
    private static void checkRanges(JinferChatOptions o) {
        if (o.getTimeout() != null && o.getTimeout().isNegative())
            throw new IllegalArgumentException("timeout must not be negative");
        Double temperature = o.getTemperature();
        if (temperature != null && !(Double.isFinite(temperature) && temperature >= 0))
            throw new IllegalArgumentException("temperature must be >= 0: " + temperature);
        if (o.getTopP() != null && !(o.getTopP() > 0 && o.getTopP() <= 1))
            throw new IllegalArgumentException("topP must be within (0, 1]: " + o.getTopP());
        if (o.getTopK() != null && o.getTopK() < 0)
            throw new IllegalArgumentException("topK must be >= 0 (0 disables it): " + o.getTopK());
        if (o.getMinP() != null && !(o.getMinP() >= 0 && o.getMinP() <= 1))
            throw new IllegalArgumentException("minP must be within [0, 1]: " + o.getMinP());
    }

    /** How the loaded checkpoint reasons; {@code ALWAYS} models refuse {@code thinking=false}. */
    public ChatTemplate.ThinkingPolicy thinkingPolicy() {
        return engine.thinkingPolicy();
    }

    private ChatResponse response(AssistantMessage ai, ChatEngine.Completion done, String id) {
        Generator.GenerationResult result = done.result();
        String finishReason =
                done.stopped() // a stop-sequence cut IS a stop, not an abort
                        ? "stop"
                        : toFinishReason(result.finishReason(), ai.hasToolCalls());
        Generation generation =
                new Generation(
                        ai, ChatGenerationMetadata.builder().finishReason(finishReason).build());
        // cacheRead: tokens restored from the block tree (0 = uncached request -> null, the
        // observation convention omits nulls); cacheWrite stays null - the tree is written at
        // withCachedPrompt time, never per request. rateLimit: none exists in-process, but the
        // slot must not be null (framework consumers read it provider-agnostically).
        ChatResponseMetadata metadata =
                ChatResponseMetadata.builder()
                        .id(id)
                        .model(engine.modelName())
                        .usage(
                                new DefaultUsage(
                                        done.promptTokens(),
                                        result.completionTokens(),
                                        null,
                                        new JinferUsage(
                                                result.promptTime().toNanos(),
                                                result.decodeTime().toNanos(),
                                                done.reasoningTokens(),
                                                done.tier(),
                                                done.speculated()
                                                        .map(s -> (long) s.drafted())
                                                        .orElse(null),
                                                done.speculated()
                                                        .map(s -> (long) s.accepted())
                                                        .orElse(null),
                                                done.speculated()
                                                        .map(s -> (long) s.forwards())
                                                        .orElse(null)),
                                        done.restoredTokens() > 0
                                                ? Long.valueOf(done.restoredTokens())
                                                : null,
                                        null))
                        .rateLimit(new EmptyRateLimit())
                        .keyValue("prompt-eval-duration", result.promptTime())
                        .keyValue("eval-duration", result.decodeTime())
                        .build();
        return new ChatResponse(List.of(generation), metadata);
    }

    /**
     * Native usage detail: the exact phase timings of the generation pass, which cache tier served
     * the prompt ({@code FRESH} = nothing matched; note a partial restore still reports {@code
     * BLOCKS}, so the usage's cache-read COUNT is the ground truth for how much was saved), and -
     * when the pass ran self-speculation - its acceptance counters ({@code drafted} tokens proposed
     * by the draft head, {@code accepted} of them verified, {@code forwards} target model passes;
     * all null on a plain decode). {@code reasoningTokens} is the part of the completion spent in
     * the think span - decoded at the answer's rate and absent from it, so a slow one-line call is
     * explained here.
     */
    public record JinferUsage(
            long promptNanos,
            long predictedNanos,
            int reasoningTokens,
            PromptCache.Tier servedFrom,
            Long speculatedDrafted,
            Long speculatedAccepted,
            Long speculatedForwards) {}

    static String toFinishReason(Generator.FinishReason jinferReason, boolean hasToolCalls) {
        if (hasToolCalls) return "tool_calls";
        return switch (jinferReason) {
            case STOP -> "stop";
            case LENGTH -> "length";
            default -> "other";
        };
    }

    public static Builder builder() {
        return new Builder();
    }

    public static final class Builder {
        // Path | model-ref String | LoadedModel | ChatBackend: the last setter wins
        private Object source;
        private Path modelPath; // derived from source at build()
        private LoadedModel<?> loaded; // derived from source at build()
        private ChatBackend backend; // derived from source at build()
        private Map<String, Path> companionPaths; // resolved at build()
        private String modelName;
        private final Map<String, String> companionRefs = new LinkedHashMap<>();
        private final Map<String, Path> localCompanions = new LinkedHashMap<>();
        private VideoSampler videoSampler = VideoSampler.UNIFORM;
        private Path promptCache;
        private int retainedSessions = 1;
        private int contextCapacity; // 0: the default
        private JinferChatOptions options;
        private Integer speculationDepth;
        private ObservationRegistry observationRegistry;
        private ChatModelObservationConvention observationConvention;

        /** The GGUF to load. Required unless {@link #model}. */
        public Builder modelPath(Path modelPath) {
            this.source = modelPath;
            return this;
        }

        /**
         * The model as a model ref, resolved - downloading to the local cache on first use - by
         * {@link #build()}.
         *
         * <pre>{@code
         * model("unsloth/gemma-4-E2B-it-GGUF:Q8_0");
         * }</pre>
         *
         * <p>The full grammar - the default quant, pinned revisions, a file inside a repository,
         * ModelScope - is documented once in {@link com.qxotic.jinfer.hub.ModelRef}. For a file
         * already on disk use {@link #modelPath(Path)}. A URL is not a model ref: download it
         * first, then pass the path.
         */
        public Builder model(String modelRef) {
            ModelStore.requireRef(modelRef);
            this.source = modelRef;
            return this;
        }

        /**
         * A model you loaded yourself. Its weights arena stays yours; close the arena only after
         * every model built on it.
         */
        public Builder model(LoadedModel<?> loaded) {
            this.source = loaded;
            return this;
        }

        /**
         * A chat backend built elsewhere - e.g. {@code IsolatedChatEngine} from jinfer-isolated,
         * which runs the model in a supervised child JVM so a native crash fails the request
         * instead of the application. The backend was loaded with its own settings: {@link
         * #promptCache}, {@link #contextCapacity}, {@link #retainedSessions}, {@link #modelName}
         * and companions do not apply and are refused. This model takes ownership: {@link
         * JinferChatModel#close()} closes the backend.
         */
        public Builder backend(ChatBackend backend) {
            this.source = Objects.requireNonNull(backend, "backend");
            return this;
        }

        /**
         * Reported as the response's model name; defaults to the model class. {@link #model} only.
         */
        public Builder modelName(String modelName) {
            this.modelName = modelName;
            return this;
        }

        /**
         * How video content becomes frames - default {@link
         * com.qxotic.jinfer.codecs.VideoSampler#UNIFORM} (the reference policy: 32 frames uniform
         * across the whole duration). Any policy composes: {@code v -> VideoCodec.ffmpeg().span(v,
         * 8)}, a window of a long source, caller-curated timestamps.
         */
        public Builder videoSampler(VideoSampler videoSampler) {
            this.videoSampler = Objects.requireNonNull(videoSampler);
            return this;
        }

        /** Attaches a local companion file. This method never touches the network. */
        public Builder companionPath(String capability, Path companionPath) {
            Objects.requireNonNull(capability, "capability");
            Objects.requireNonNull(companionPath, "companionPath");
            companionRefs.remove(capability);
            localCompanions.put(capability, companionPath);
            return this;
        }

        /**
         * Attaches a companion from a supported model repository. The reference is resolved at
         * {@link #build()}.
         */
        public Builder companion(String capability, String companionRef) {
            Objects.requireNonNull(capability, "capability");
            if (companionRef != null && companionRef.contains("://")) {
                ModelStore.requireRef(companionRef); // refused, naming the ref a link spells
            }
            if (!ModelStore.isRef(companionRef)) {
                throw new IllegalArgumentException(
                        "'"
                                + companionRef
                                + "' is not a companion model ref. Use companionPath(...) for a"
                                + " local file.");
            }
            localCompanions.remove(capability);
            companionRefs.put(capability, companionRef);
            return this;
        }

        /**
         * Mounts one existing cached-prompt artifact read-only; missing or incompatible artifacts
         * fail the build loudly.
         */
        public Builder promptCache(Path promptCache) {
            this.promptCache = Objects.requireNonNull(promptCache, "promptCache");
            return this;
        }

        /**
         * Keeps the last {@code n} live conversation states resident, reused append-only when a
         * request's conversation strictly extends one (the multi-turn zero-restore tier). Each kept
         * conversation holds a full context of KV.
         *
         * <p>The default is 1. Zero retains no completed state: every request's state is closed
         * when the request ends and the next request allocates a fresh one. This does not disable
         * the separate block cache.
         */
        public Builder retainedSessions(int retainedSessions) {
            if (retainedSessions < 0)
                throw new IllegalArgumentException("retainedSessions " + retainedSessions);
            this.retainedSessions = retainedSessions;
            return this;
        }

        /**
         * Upper bound on the context available to each conversation, in tokens. {@code 0}, the
         * default, is min(4096, the model's {@code maxContextLength}), deliberately bounded because
         * a full-context state can consume substantial memory; {@link
         * PromptCache.Options#MAXIMUM_CONTEXT} (-1) is that length; any other value is exact, and
         * one past that length is refused at build.
         *
         * @throws IllegalArgumentException if {@code contextCapacity < -1}
         */
        public Builder contextCapacity(int contextCapacity) {
            // a negative refused here, the rest at build, against the model's maximum
            PromptCache.Options.contextCapacity(contextCapacity, Integer.MAX_VALUE, 0);
            this.contextCapacity = contextCapacity;
            return this;
        }

        /**
         * Model-wide generation defaults. Requests override them through Spring AI's standard
         * {@link ChatOptions} precedence; unset sampling fields use the GGUF/port defaults.
         */
        public Builder options(JinferChatOptions options) {
            this.options = Objects.requireNonNull(options, "options");
            return this;
        }

        /**
         * Draft tokens per verify block for self-speculative decoding, 0..8 (0 disables). Inert
         * unless the model carries a draft head (e.g. Gemma 4's MTP sidecar, attached with {@code
         * companion("speculation", ...)}); unset leaves the engine's default (0). Output is
         * byte-identical to plain greedy decode - speculation changes speed, never content; the
         * acceptance counters ride {@link JinferUsage}.
         */
        public Builder speculationDepth(Integer speculationDepth) {
            if (speculationDepth != null && (speculationDepth < 0 || speculationDepth > 8))
                throw new IllegalArgumentException(
                        "speculationDepth must be in [0, 8]: " + speculationDepth);
            this.speculationDepth = speculationDepth;
            return this;
        }

        /** Metrics/tracing registry; default {@link ObservationRegistry#NOOP} (zero cost). */
        public Builder observationRegistry(ObservationRegistry observationRegistry) {
            this.observationRegistry = observationRegistry;
            return this;
        }

        /** Custom observation convention; default {@link DefaultChatModelObservationConvention}. */
        public Builder observationConvention(ChatModelObservationConvention observationConvention) {
            this.observationConvention = observationConvention;
            return this;
        }

        public JinferChatModel build() {
            modelPath = null;
            loaded = null;
            backend = null;
            if (source == null)
                throw new IllegalArgumentException(
                        "a model is required: model(\"owner/repo:Q4_K_M\"),"
                                + " modelPath(...) or model(LoadedModel)");
            if (options != null) checkRanges(options); // before any download or load
            if (promptCache != null && !Files.isRegularFile(promptCache)) {
                throw new IllegalArgumentException("prompt cache does not exist: " + promptCache);
            }
            if (source instanceof ChatBackend chat) {
                if (!companionRefs.isEmpty()
                        || !localCompanions.isEmpty()
                        || promptCache != null
                        || contextCapacity != 0
                        || retainedSessions != 1
                        || modelName != null)
                    throw new IllegalArgumentException(
                            "companions, promptCache, contextCapacity, retainedSessions and"
                                    + " modelName are the backend's own settings; apply them when"
                                    + " you build the backend passed to backend(...)");
                backend = chat;
                companionPaths = Map.of();
                return new JinferChatModel(this);
            }
            if (source instanceof LoadedModel<?> l) {
                // contextCapacity stays legal here: state capacity is an ENGINE setting resolved
                // from the cache options, not a load-time one - pipelines over one load may differ
                if (!companionRefs.isEmpty() || !localCompanions.isEmpty())
                    throw new IllegalArgumentException(
                            "companions are load-time settings; apply them when you build the"
                                    + " LoadedModel passed to model(...)");
                loaded = l;
                companionPaths = Map.of();
                return new JinferChatModel(this);
            }
            // the model (when it is a string) and the companions resolve in ONE batch, so a cold
            // start pays the slowest download, not the sum
            List<String> wanted = new ArrayList<>();
            if (source instanceof String ref) wanted.add(ref);
            wanted.addAll(companionRefs.values());
            List<Path> resolved = ModelStore.standard().resolveAll(wanted);
            int at = 0;
            modelPath = source instanceof Path path ? path : resolved.get(at++);
            var resolvedCompanions = new LinkedHashMap<>(localCompanions);
            for (String capability : companionRefs.keySet()) {
                resolvedCompanions.put(capability, resolved.get(at++));
            }
            companionPaths = Collections.unmodifiableMap(resolvedCompanions);
            return new JinferChatModel(this);
        }
    }
}
