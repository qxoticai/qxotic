package com.qxotic.jinfer.isolated;

import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.Conversation;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.MediaEncodingCache;
import com.qxotic.jinfer.chat.ServingBackend;
import com.qxotic.jinfer.chat.TextStops;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jota.runtime.isolated.IsolatedException;
import com.qxotic.jota.runtime.isolated.IsolatedJvm;
import com.qxotic.jota.runtime.isolated.IsolatedSupervisor;
import com.qxotic.jota.runtime.isolated.IsolationConfig;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import com.qxotic.toknroll.Tokenizer;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * A {@link ChatEngine} running in a supervised child JVM: the same {@code complete} calls, but a
 * native crash while loading or generating (a kernel, a driver, a backend) fails the generations in
 * flight with an {@link com.qxotic.jota.runtime.isolated.IsolatedCrashException} instead of killing
 * this JVM.
 *
 * <p>The next call restarts the child, which loads the model again (a start hook replays the {@link
 * LoadSpec}), until the supervisor gives up after too many crashes. What lived in the child's
 * memory is lost with it: retained sessions, cached prompt blocks, the KV cache of the generation
 * that crashed. A prompt catalog on disk ({@link LoadSpec#withCatalog}) survives.
 *
 * <p>Deltas and media are handed to the {@link ChatEngine.ReplySink} on the calling thread, as with
 * a local engine; {@link ChatEngine.ReplySink#cancelled()} is checked on every item and every
 * {@value #POLL_MILLIS} ms, and a cancel stops the generation in the child, which still returns its
 * cancelled {@link ChatEngine.Completion}.
 *
 * <p>Model weights never cross the process boundary: the child loads them from the path. A request
 * travels in the message frame, or through shared memory above {@code
 * jinfer.isolated.inlineLimitBytes} (1 MiB: media); each streamed delta is one frame.
 */
public final class IsolatedChatEngine extends IsolatedModel<ChatWire.ModelInfo>
        implements ServingBackend {

    static final long POLL_MILLIS = 50;

    // null while the superclass constructor loads the first child (see afterLoad)
    private final List<Conversation> definedPrompts = new CopyOnWriteArrayList<>();
    private volatile Integer speculationDepth;
    private volatile Tokenizer tokenizer;
    private ExecutorService streamer;

    /**
     * Loads {@code spec} in a child started from {@code config} (see {@link #childConfig}),
     * allowing {@code maxRestarts} crashes within {@code window}.
     */
    public static IsolatedChatEngine open(
            LoadSpec spec, IsolationConfig config, int maxRestarts, Duration window) {
        return new IsolatedChatEngine(supervisor(config, maxRestarts, window), spec, true);
    }

    /** As {@link #open(LoadSpec, IsolationConfig, int, Duration)}: 3 crashes within 5 minutes. */
    public static IsolatedChatEngine open(LoadSpec spec) {
        return open(spec, IsolationConfig.defaults(), 3, Duration.ofMinutes(5));
    }

    /**
     * Over a supervisor the caller owns (e.g. shared with other models in the same child, or with a
     * warm spare enabled); {@link #close()} unloads the model but leaves the supervisor running.
     * Its config should come from {@link #childConfig}.
     */
    public IsolatedChatEngine(IsolatedSupervisor supervisor, LoadSpec spec) {
        this(supervisor, spec, false);
    }

    private IsolatedChatEngine(IsolatedSupervisor supervisor, LoadSpec spec, boolean owns) {
        super(supervisor, spec, owns, Kind.CHAT);
    }

    @Override
    ChatWire.ModelInfo readInfo(Wire.Reader r) {
        return ChatWire.readInfo(r);
    }

    /** The model's name, as the child's engine reports it. */
    public String modelName() {
        return info().modelName();
    }

    /** The model's recommended sampling, to resolve a request's {@code Sampling} with. */
    public LoadedModel.SamplingDefaults samplingDefaults() {
        return info().samplingDefaults();
    }

    /** As the child's engine reported them at load. */
    @Override
    public Facts facts() {
        return info().facts();
    }

    @Override
    public int speculationDepth() {
        return servingState().speculationDepth();
    }

    /** Asked of the child; a restarted child starts again from zero. */
    @Override
    public PromptCache.Sample cacheSample() {
        return servingState().cache();
    }

    /** Asked of the child; a restarted child starts again from zero. */
    @Override
    public MediaEncodingCache.Sample mediaCacheSample() {
        return servingState().media();
    }

    private ChatWire.ServingState servingState() {
        return call("servingState", body(), 0, (r, out) -> ChatWire.readServingState(r));
    }

    @Override
    public ChatTemplate.ThinkingPolicy thinkingPolicy() {
        return info().thinkingPolicy();
    }

    @Override
    public void requireThinkingRenderable(boolean thinking) {
        if (thinking) return; // only thinking off can be refused
        call("requireThinkingRenderable", body().bool(false), 0, (r, out) -> null);
    }

    @Override
    public boolean plansMediaPositions() {
        return info().plansMediaPositions();
    }

    @Override
    public int mediaPositions(Media media) {
        Objects.requireNonNull(media, "media");
        if (!plansMediaPositions()) {
            throw new UnsupportedOperationException("this model does not plan media positions");
        }
        Wire.Writer w = body();
        ChatWire.writeMedia(w, media);
        return call("mediaPositions", w, 0, (r, out) -> r.i32());
    }

    /**
     * The model's tokenizer, built in THIS process from the GGUF's metadata (no weights), or by the
     * spec's {@link EngineFactory#tokenizer}.
     */
    @Override
    public Tokenizer tokenizer() {
        Tokenizer t = tokenizer;
        if (t == null) {
            synchronized (this) {
                if (tokenizer == null) {
                    try {
                        tokenizer = EngineFactory.of(spec()).tokenizer(spec());
                    } catch (RuntimeException e) {
                        throw e;
                    } catch (Exception e) {
                        throw new IllegalStateException("cannot load the tokenizer: " + e, e);
                    }
                }
                t = tokenizer;
            }
        }
        return t;
    }

    /** Defined in the child, and again in every restarted child. */
    @Override
    public void definePrompt(Conversation prefix) {
        Objects.requireNonNull(prefix, "prefix");
        Wire.Writer w = body();
        ChatWire.writeConversation(w, prefix);
        call("definePrompt", w, 0, (r, out) -> null);
        definedPrompts.add(prefix);
    }

    /** Written by the child, which runs in this process's working directory. */
    @Override
    public void freezePrompts(Path out) {
        call("freezePrompts", body().string(out.toString()), 0, (r, o) -> null);
    }

    /** Set in the child, and again in every restarted child. */
    @Override
    public IsolatedChatEngine speculationDepth(int depth) {
        call("speculationDepth", body().i32(depth), 0, (r, out) -> null);
        speculationDepth = depth;
        return this;
    }

    @Override
    void afterLoad(IsolatedJvm jvm) {
        if (definedPrompts == null) {
            return; // the first child, from the superclass constructor: nothing set yet
        }
        Integer depth = speculationDepth;
        if (depth != null) {
            jvm.invoke(LlmService.NAME, "speculationDepth", envelope(body().i32(depth)));
        }
        for (Conversation prefix : definedPrompts) {
            Wire.Writer w = body();
            ChatWire.writeConversation(w, prefix);
            jvm.invoke(LlmService.NAME, "definePrompt", envelope(w));
        }
    }

    /** A small body, inline (hooks run outside the shared memory path). */
    private static byte[] envelope(Wire.Writer body) {
        return Wire.writer().bool(false).bytes(body.toByteArray()).toByteArray();
    }

    /** Runs {@code generation} on this engine's single streaming thread. */
    @Override
    public void stream(Runnable generation) {
        Objects.requireNonNull(generation, "generation");
        ExecutorService s;
        synchronized (this) {
            requireOpen();
            if (streamer == null) {
                streamer =
                        Executors.newSingleThreadExecutor(
                                Thread.ofPlatform()
                                        .daemon()
                                        .name("isolated-chat-stream")
                                        .factory());
            }
            s = streamer;
        }
        s.execute(generation);
    }

    /**
     * Prepares {@code request} in the child, where it stays until {@link #complete(PreparedRequest,
     * ChatEngine.ReplySink)} or its {@code close()}; request errors are thrown here.
     */
    @Override
    public PreparedRequest prepare(ChatEngine.Request request) {
        Objects.requireNonNull(request, "request");
        Wire.Writer w = body();
        ChatWire.writeRequest(w, request);
        long pid = supervisor.get().pid();
        return call(
                "prepare",
                w,
                0,
                (r, out) ->
                        new RemotePrepared(
                                r.i64(), r.i32(), pid, request.timeout(), request.stops()));
    }

    /** Prepared in the child, as {@link #prepare}. */
    @Override
    public PreparedRequest prepareRaw(
            int[] promptTokens,
            Sampling sampling,
            int maxOutputTokens,
            Duration timeout,
            String grammar,
            List<String> stops) {
        Objects.requireNonNull(promptTokens, "promptTokens");
        Objects.requireNonNull(sampling, "sampling");
        Objects.requireNonNull(timeout, "timeout");
        List<String> stopList = TextStops.checked(stops); // refused here, as locally
        Wire.Writer w = body();
        ChatWire.writeRawPrompt(
                w,
                new ChatWire.RawPrompt(
                        promptTokens, sampling, maxOutputTokens, timeout, grammar, stopList));
        long pid = supervisor.get().pid();
        return call(
                "prepareRaw",
                w,
                0,
                (r, out) -> new RemotePrepared(r.i64(), r.i32(), pid, timeout, stopList));
    }

    @Override
    public ChatEngine.Completion complete(PreparedRequest prepared, ChatEngine.ReplySink out) {
        Objects.requireNonNull(out, "out");
        if (!(prepared instanceof RemotePrepared remote) || remote.owner() != this) {
            throw new IllegalArgumentException(
                    "a request prepared by another backend: "
                            + (prepared == null ? "null" : prepared.getClass().getName()));
        }
        requireOpen();
        if (!remote.done.compareAndSet(false, true)) {
            throw new IllegalStateException(
                    "this prepared request was already completed or closed");
        }
        if (supervisor.get().pid() != remote.pid) {
            throw new IsolatedException(
                    "the request was prepared in an isolated JVM that has since been restarted;"
                            + " prepare it again");
        }
        Wire.Writer w = body().i64(remote.handle);
        try (Envelope.Outgoing envelope =
                Envelope.Outgoing.wrap(w.toByteArray(), 0, inlineLimit, sharedMemory)) {
            try {
                return complete(envelope, "completePrepared", out);
            } catch (RuntimeException | Error e) {
                envelope.failed();
                throw e;
            }
        }
    }

    /** A request prepared in the child: its handle there, released on close if not completed. */
    private final class RemotePrepared implements PreparedRequest {
        private final long handle;
        private final int promptTokens;
        private final long pid;
        private final Duration timeout;
        private final List<String> stops;
        private final AtomicBoolean done = new AtomicBoolean();

        RemotePrepared(
                long handle, int promptTokens, long pid, Duration timeout, List<String> stops) {
            this.handle = handle;
            this.promptTokens = promptTokens;
            this.pid = pid;
            this.timeout = timeout;
            this.stops = stops;
        }

        IsolatedChatEngine owner() {
            return IsolatedChatEngine.this;
        }

        @Override
        public int promptTokens() {
            return promptTokens;
        }

        @Override
        public Duration timeout() {
            return timeout;
        }

        @Override
        public List<String> stops() {
            return stops;
        }

        @Override
        public void close() {
            if (!done.compareAndSet(false, true) || closed) {
                return;
            }
            try {
                if (supervisor.health().pid() == pid) {
                    call("release", body().i64(handle), 0, (r, out) -> null);
                }
            } catch (RuntimeException e) {
                // the child is gone: so is what it held
            }
        }
    }

    @Override
    public void close() {
        synchronized (this) {
            if (streamer != null) {
                streamer.shutdown();
            }
        }
        super.close();
    }

    /** As {@link ChatEngine#complete(ChatEngine.Request)}. */
    public ChatEngine.Completion complete(ChatEngine.Request request) {
        return complete(request, ChatEngine.ReplySink.NONE);
    }

    /**
     * As {@link ChatEngine#complete(ChatEngine.Request, ChatEngine.ReplySink)}, in the child.
     *
     * @throws com.qxotic.jota.runtime.isolated.IsolatedCrashException the child died during the
     *     call (the next call restarts it)
     * @throws IsolatedException the supervisor gave up, or the child failed in another way; an
     *     {@code IllegalArgumentException}, {@code IllegalStateException} or {@code
     *     UnsupportedOperationException} thrown by the child's engine is rethrown as that type
     */
    @Override
    public ChatEngine.Completion complete(ChatEngine.Request request, ChatEngine.ReplySink out) {
        Objects.requireNonNull(request, "request");
        Objects.requireNonNull(out, "out");
        requireOpen();
        Wire.Writer w = body();
        ChatWire.writeRequest(w, request);
        try (Envelope.Outgoing envelope =
                Envelope.Outgoing.wrap(w.toByteArray(), 0, inlineLimit, sharedMemory)) {
            try {
                return complete(envelope, "complete", out);
            } catch (RuntimeException | Error e) {
                envelope.failed();
                throw e;
            }
        }
    }

    private ChatEngine.Completion complete(
            Envelope.Outgoing envelope, String method, ChatEngine.ReplySink out) {
        IsolatedJvm jvm = supervisor.get();
        BlockingQueue<byte[]> items = new LinkedBlockingQueue<>();
        IsolatedJvm.Call call = jvm.start(LlmService.NAME, method, envelope.bytes(), items::add);
        CompletableFuture<byte[]> result = call.result();
        boolean cancelSent = false;
        RuntimeException sinkFailure = null;
        try {
            while (true) {
                byte[] item = items.poll(POLL_MILLIS, TimeUnit.MILLISECONDS);
                if (item == null && result.isDone()) {
                    // every item arrives before the answer: whatever is left is already queued
                    item = items.poll();
                    if (item == null) {
                        break;
                    }
                }
                if (item != null && sinkFailure == null) {
                    try {
                        ChatWire.deliver(item, out);
                    } catch (RuntimeException e) {
                        // as locally, a throwing sink ends the pass and the caller gets its error
                        sinkFailure = e;
                        cancelSent = jvm.requestCancel(call.id());
                    }
                }
                if (!cancelSent && sinkFailure == null && out.cancelled()) {
                    cancelSent = jvm.requestCancel(call.id());
                }
            }
        } catch (InterruptedException e) {
            result.cancel(false); // gives up on the answer; the child is told to stop
            Thread.currentThread().interrupt();
            throw new IsolatedException("Interrupted while generating", e);
        }
        byte[] reply;
        try {
            reply = result.join();
        } catch (CompletionException e) {
            if (sinkFailure != null) {
                sinkFailure.addSuppressed(e.getCause());
                throw sinkFailure;
            }
            throw translate(e.getCause());
        }
        if (sinkFailure != null) {
            throw sinkFailure;
        }
        return ChatWire.readCompletion(Wire.reader(reply));
    }
}
