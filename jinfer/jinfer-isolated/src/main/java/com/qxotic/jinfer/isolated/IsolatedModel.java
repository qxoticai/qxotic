package com.qxotic.jinfer.isolated;

import com.qxotic.jota.runtime.isolated.IsolatedException;
import com.qxotic.jota.runtime.isolated.IsolatedJvm;
import com.qxotic.jota.runtime.isolated.IsolatedRemoteException;
import com.qxotic.jota.runtime.isolated.IsolatedSupervisor;
import com.qxotic.jota.runtime.isolated.IsolationConfig;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import java.lang.foreign.MemorySegment;
import java.time.Duration;
import java.util.Objects;
import java.util.UUID;
import java.util.function.BiFunction;

/**
 * A model loaded in a supervised child JVM by the {@code llm} service: what {@link
 * IsolatedChatEngine}, {@link IsolatedEmbedder} and {@link IsolatedReranker} share.
 *
 * <p>The model is loaded when this object is built, and again in every child the supervisor starts
 * after a crash (a start hook replays the {@link LoadSpec}). A crash fails the calls in flight with
 * an {@link com.qxotic.jota.runtime.isolated.IsolatedCrashException}; the next call restarts the
 * child, until the supervisor gives up.
 *
 * @param <I> what the child reports about the loaded model
 */
public abstract sealed class IsolatedModel<I> implements AutoCloseable
        permits IsolatedChatEngine, IsolatedEmbedder, IsolatedReranker {

    /** What the child loads; its ordinal travels in {@code llm.load}. */
    enum Kind {
        CHAT,
        EMBEDDER,
        RERANKER
    }

    final IsolatedSupervisor supervisor;
    private final boolean ownsSupervisor;
    private final LoadSpec spec;
    private final Kind kind;
    final String id = UUID.randomUUID().toString();
    final long inlineLimit = Envelope.inlineLimit();
    final Envelope.Pool sharedMemory = new Envelope.Pool();
    private volatile I info;
    volatile boolean closed;

    IsolatedModel(IsolatedSupervisor supervisor, LoadSpec spec, boolean owns, Kind kind) {
        this.supervisor = Objects.requireNonNull(supervisor, "supervisor");
        this.spec = Objects.requireNonNull(spec, "spec");
        this.ownsSupervisor = owns;
        this.kind = kind;
        try {
            // runs now on the live child (starting it), and on every restarted child or spare
            supervisor.onStart(this::load);
            supervisor.get();
        } catch (RuntimeException e) {
            closed = true; // the hook stays registered: it must not load in later children
            sharedMemory.close();
            if (owns) {
                supervisor.close();
            }
            throw e;
        }
    }

    /** A supervisor over {@link #childConfig}{@code (config)}. */
    static IsolatedSupervisor supervisor(IsolationConfig config, int maxRestarts, Duration window) {
        return new IsolatedSupervisor(childConfig(config), maxRestarts, window);
    }

    /**
     * {@code config} with what a jinfer child needs: the Vector API module when this JVM has it,
     * and this JVM's {@code jinfer.*} and {@code jota.*} system properties (threads, kernels,
     * backends), unless {@code config} sets them already.
     */
    public static IsolationConfig childConfig(IsolationConfig config) {
        IsolationConfig.Builder b = config.toBuilder();
        boolean hasVector =
                config.jvmOptions().stream().anyMatch(o -> o.contains("jdk.incubator.vector"));
        if (!hasVector && ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()) {
            b.addJvmOption("--add-modules=jdk.incubator.vector");
        }
        System.getProperties()
                .stringPropertyNames()
                .forEach(
                        key -> {
                            if ((key.startsWith("jinfer.") || key.startsWith("jota."))
                                    && !config.systemProperties().containsKey(key)) {
                                b.systemProperty(key, System.getProperty(key));
                            }
                        });
        return b.build();
    }

    /** Reads the child's answer to {@code load}; must not touch subclass fields. */
    abstract I readInfo(Wire.Reader r);

    private void load(IsolatedJvm jvm) {
        if (closed) {
            return; // a supervisor the caller owns outlives this model
        }
        Wire.Writer w = Wire.writer().string(id).i32(kind.ordinal());
        ChatWire.writeSpec(w, spec);
        byte[] reply = jvm.invoke(LlmService.NAME, "load", w.toByteArray());
        info = readInfo(Wire.reader(reply));
        afterLoad(jvm);
    }

    /**
     * Replays, in a newly loaded child, what was set on the model after it was opened. Runs inside
     * the superclass constructor for the first child: subclass fields are not initialized yet then.
     */
    void afterLoad(IsolatedJvm jvm) {}

    /** What the child reported when it last loaded the model. */
    final I info() {
        return info;
    }

    public final LoadSpec spec() {
        return spec;
    }

    /** The supervisor's state and counters (pid, starts, crashes), for logs and metrics. */
    public final IsolatedSupervisor.Health health() {
        return supervisor.health();
    }

    final void requireOpen() {
        if (closed) {
            throw new IllegalStateException("the isolated model is closed");
        }
    }

    /**
     * A blocking {@code llm} call: {@code body} (after the model id) travels in an {@link
     * Envelope}, with {@code outputBytes} reserved in shared memory when above the inline limit;
     * {@code read} gets the answer and that region (null when inline).
     */
    final <T> T call(
            String method,
            Wire.Writer body,
            long outputBytes,
            BiFunction<Wire.Reader, MemorySegment, T> read) {
        requireOpen();
        try (Envelope.Outgoing out =
                Envelope.Outgoing.wrap(
                        body.toByteArray(), outputBytes, inlineLimit, sharedMemory)) {
            try {
                byte[] reply = supervisor.get().invoke(LlmService.NAME, method, out.bytes());
                return read.apply(Wire.reader(reply), out.output());
            } catch (RuntimeException e) {
                out.failed();
                throw translate(e);
            }
        }
    }

    /** A body for this model: its id first. */
    final Wire.Writer body() {
        return Wire.writer().string(id);
    }

    /** The engine's own argument and state errors keep their type, so callers map them alike. */
    static RuntimeException translate(Throwable failure) {
        if (failure instanceof IsolatedRemoteException remote) {
            String message = remote.remoteMessage();
            RuntimeException local =
                    switch (remote.remoteClass()) {
                        case "java.lang.IllegalArgumentException" ->
                                new IllegalArgumentException(message, remote);
                        case "java.lang.IllegalStateException" ->
                                new IllegalStateException(message, remote);
                        case "java.lang.UnsupportedOperationException" ->
                                new UnsupportedOperationException(message, remote);
                        default -> null;
                    };
            if (local != null) {
                return local;
            }
        }
        if (failure instanceof RuntimeException e) {
            return e;
        }
        return new IsolatedException("The call failed in the isolated JVM", failure);
    }

    /**
     * Unloads the model from the child (if it is alive), then stops the child if this object
     * started it.
     */
    @Override
    public void close() {
        if (closed) {
            return;
        }
        closed = true;
        try {
            if (!ownsSupervisor
                    && supervisor.health().state() == IsolatedSupervisor.State.RUNNING) {
                supervisor.get().invoke(LlmService.NAME, "unload", body().toByteArray());
            }
        } catch (RuntimeException e) {
            // the child is gone or the supervisor gave up: nothing left to unload
        } finally {
            if (ownsSupervisor) {
                supervisor.close();
            }
            sharedMemory.close();
        }
    }
}
