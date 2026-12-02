package com.qxotic.jota.runtime.isolated;

import java.lang.System.Logger.Level;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.Deque;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

/**
 * Keeps one child JVM available: starts it lazily, restarts it after a crash, and gives up (circuit
 * open) after more than {@code maxRestarts} crashes within {@code window}.
 *
 * <p>State that lived in the dead child (a loaded model, registered kernels) is gone; clients
 * register {@link #onStart} hooks that replay it in each new child, before any call reaches it.
 * Calls in flight during a crash still fail: only new calls see the new child.
 *
 * <p>Only a crash ({@link IsolatedCrashException}: the child died, was killed for a timeout or a
 * missed heartbeat, or lost its connection) counts towards the circuit breaker; a child closed on
 * purpose is simply started again. {@link #health()} is a snapshot for logs and metrics; starts,
 * crashes and the decision to give up are also logged through {@link System.Logger} ({@code
 * com.qxotic.jota.runtime.isolated.IsolatedSupervisor}).
 *
 * <p>With {@link #enableWarmSpare()}, a second child is started (and its start hooks run) in the
 * background while the current one works; after a crash the next call takes it at once instead of
 * waiting for a JVM start and the hooks (a model load can take seconds). It costs a second process
 * holding whatever the hooks load (memory, a GPU context). A spare that dies idle counts as a
 * crash; a spare whose start or hooks fail counts as a start failure and is not retried before the
 * current child is replaced.
 *
 * <p>The work directory of the last crashed child (its output files, unless a {@link
 * IsolationConfig#logDirectory() log directory} is set) is kept; older ones are deleted, except
 * those holding a fatal error log.
 */
public final class IsolatedSupervisor implements AutoCloseable {

    private static final System.Logger LOG = System.getLogger(IsolatedSupervisor.class.getName());

    /** Where the supervisor stands. */
    public enum State {
        /** No child yet: the first call starts one. */
        IDLE,
        /** A child is alive. */
        RUNNING,
        /** The child is gone (crashed or closed by someone else): the next call starts one. */
        DOWN,
        /** Too many crashes within the window: every call fails, for good. */
        GAVE_UP,
        /** {@link #close()} was called. */
        CLOSED
    }

    /**
     * A snapshot of the supervisor.
     *
     * @param state where it stands
     * @param pid the pid of the live child, or -1
     * @param sparePid the pid of the warm spare ready to take over, or -1
     * @param startedAt when the live child started, or null
     * @param starts children started so far (successful starts)
     * @param startFailures children that failed to start (no connection, failing start hook)
     * @param crashes children that crashed so far
     * @param recentCrashes crashes within the circuit breaker window
     * @param lastCrash the exception the last crashed child failed its calls with, or null
     * @param lastCrashAt when that crash was seen, or null
     */
    public record Health(
            State state,
            long pid,
            long sparePid,
            Instant startedAt,
            int starts,
            int startFailures,
            int crashes,
            int recentCrashes,
            IsolatedException lastCrash,
            Instant lastCrashAt) {

        /** How long the live child has been running, if any. */
        public Optional<Duration> uptime() {
            return startedAt == null
                    ? Optional.empty()
                    : Optional.of(Duration.between(startedAt, Instant.now()));
        }

        /** One line, for logs. */
        @Override
        public String toString() {
            StringBuilder sb = new StringBuilder("isolated JVM ").append(state);
            if (pid >= 0) {
                sb.append(" pid ").append(pid);
                uptime().ifPresent(u -> sb.append(" up ").append(u.toMillis()).append(" ms"));
            }
            if (sparePid >= 0) {
                sb.append(", spare pid ").append(sparePid);
            }
            sb.append(", starts ").append(starts);
            sb.append(", start failures ").append(startFailures);
            sb.append(", crashes ").append(crashes).append(" (").append(recentCrashes);
            sb.append(" recent)");
            if (lastCrash != null) {
                sb.append(", last crash at ").append(lastCrashAt).append(": ");
                String message = String.valueOf(lastCrash.getMessage());
                int eol = message.indexOf('\n');
                sb.append(eol < 0 ? message : message.substring(0, eol));
            }
            return sb.toString();
        }
    }

    private final IsolationConfig config;
    private final int maxRestarts;
    private final Duration window;
    private final List<Consumer<IsolatedJvm>> startHooks = new CopyOnWriteArrayList<>();
    private final Deque<Long> crashTimes = new ArrayDeque<>();
    private IsolatedJvm current;
    private Instant currentStartedAt;

    /** Whether the death of {@link #current} was already accounted for. */
    private boolean currentAccounted;

    // updated by the spare's starter thread too, without the lock
    private final AtomicInteger starts = new AtomicInteger();
    private final AtomicInteger startFailures = new AtomicInteger();
    private int crashes;

    private boolean warmSpare;

    /** The spare being started or ready, or null; completes exceptionally if it failed. */
    private CompletableFuture<IsolatedJvm> spare;

    private boolean closed;
    private boolean gaveUp;
    private IsolatedException lastCrash;
    private Instant lastCrashAt;

    /** The last crashed child, kept unclosed so its work directory (logs) survives. */
    private IsolatedJvm lastCrashed;

    public IsolatedSupervisor(IsolationConfig config, int maxRestarts, Duration window) {
        this.config = Objects.requireNonNull(config, "config");
        if (maxRestarts < 0) {
            throw new IllegalArgumentException("maxRestarts < 0");
        }
        this.maxRestarts = maxRestarts;
        this.window = Objects.requireNonNull(window, "window");
    }

    /**
     * Keeps a warm spare child ready to replace the current one after a crash (see the class
     * documentation). The spare is started with the next {@link #get()}.
     */
    public synchronized IsolatedSupervisor enableWarmSpare() {
        warmSpare = true;
        return this;
    }

    /** Runs {@code hook} on every child this supervisor starts, including the current one. */
    public synchronized void onStart(Consumer<IsolatedJvm> hook) {
        startHooks.add(Objects.requireNonNull(hook, "hook"));
        if (current != null && current.isAlive()) {
            hook.accept(current);
        }
        // a spare started before this hook lacks its state: start another one
        discardSpare();
        ensureSpare();
    }

    /** The live child, started or restarted if needed. */
    public synchronized IsolatedJvm get() {
        if (closed) {
            throw new IsolatedException(gaveUp ? giveUpMessage() : "Supervisor closed", lastCrash);
        }
        if (current != null && current.isAlive()) {
            ensureSpare();
            return current;
        }
        if (current != null) {
            // isAlive() can turn false before the death is reported: wait for it (short)
            accountDeath(current, current.terminated().join());
            current = null;
            currentStartedAt = null;
            if (gaveUp) {
                throw new IsolatedException(giveUpMessage(), lastCrash);
            }
        }
        IsolatedJvm promoted = takeSpare();
        if (promoted != null) {
            current = promoted;
            currentStartedAt = Instant.now();
            currentAccounted = false;
            LOG.log(Level.DEBUG, () -> "warm spare pid " + promoted.pid() + " took over");
            ensureSpare();
            return promoted;
        }
        IsolatedJvm jvm;
        try {
            jvm = IsolatedJvm.start(config);
        } catch (RuntimeException e) {
            startFailures.incrementAndGet();
            LOG.log(Level.WARNING, "isolated JVM failed to start: " + e.getMessage());
            throw e;
        }
        current = jvm;
        currentStartedAt = Instant.now();
        currentAccounted = false;
        starts.incrementAndGet();
        jvm.terminated().thenAccept(cause -> accountDeath(jvm, cause));
        try {
            for (Consumer<IsolatedJvm> hook : startHooks) {
                hook.accept(jvm);
            }
        } catch (RuntimeException e) {
            startFailures.incrementAndGet();
            // not a crash of the child: do not trip the breaker for it
            currentAccounted = true;
            jvm.close();
            current = null;
            currentStartedAt = null;
            LOG.log(Level.WARNING, "a start hook failed in isolated JVM pid " + jvm.pid(), e);
            throw new IsolatedException("A start hook failed in the new isolated JVM", e);
        }
        LOG.log(
                Level.DEBUG,
                () -> "isolated JVM started, pid " + jvm.pid() + " (start #" + starts + ")");
        ensureSpare();
        return jvm;
    }

    // ------------------------------------------------------------------ warm spare

    /** Starts a spare in the background if enabled and none is starting, ready or failed. */
    private void ensureSpare() {
        if (!warmSpare || closed || spare != null) {
            return;
        }
        CompletableFuture<IsolatedJvm> future = new CompletableFuture<>();
        spare = future;
        Thread.ofPlatform().daemon().name("isolated-spare-starter").start(() -> startSpare(future));
    }

    /** Runs without the lock: a JVM start and the hooks take seconds. */
    private void startSpare(CompletableFuture<IsolatedJvm> future) {
        IsolatedJvm jvm;
        try {
            jvm = IsolatedJvm.start(config);
        } catch (RuntimeException e) {
            startFailures.incrementAndGet();
            LOG.log(Level.WARNING, "warm spare failed to start: " + e.getMessage());
            future.completeExceptionally(e);
            return;
        }
        starts.incrementAndGet();
        // async: if it is already dead, the callback must not run here, where get() may be
        // waiting for this future while holding the lock
        jvm.terminated().thenAcceptAsync(cause -> accountDeath(jvm, cause));
        try {
            for (Consumer<IsolatedJvm> hook : startHooks) {
                hook.accept(jvm);
            }
        } catch (RuntimeException e) {
            startFailures.incrementAndGet();
            jvm.close();
            LOG.log(Level.WARNING, "a start hook failed in warm spare pid " + jvm.pid(), e);
            future.completeExceptionally(e);
            return;
        }
        LOG.log(Level.DEBUG, () -> "warm spare ready, pid " + jvm.pid());
        if (!future.complete(jvm)) {
            jvm.close(); // discarded meanwhile
        }
    }

    /** The spare, waiting for it if still starting; null if none or it failed / died. */
    private IsolatedJvm takeSpare() {
        CompletableFuture<IsolatedJvm> future = spare;
        spare = null;
        if (future == null) {
            return null;
        }
        try {
            IsolatedJvm jvm = future.join();
            if (jvm.isAlive()) {
                return jvm;
            }
        } catch (CompletionException | java.util.concurrent.CancellationException e) {
            // failed: start a fresh child instead
        }
        return null;
    }

    /** Closes the spare (now or once started) and forgets it. */
    private void discardSpare() {
        CompletableFuture<IsolatedJvm> future = spare;
        spare = null;
        if (future != null && !future.cancel(false)) {
            future.thenAccept(IsolatedJvm::close);
        }
    }

    /** The ready spare, or null. */
    private IsolatedJvm readySpare() {
        CompletableFuture<IsolatedJvm> future = spare;
        if (future == null || !future.isDone() || future.isCompletedExceptionally()) {
            return null;
        }
        IsolatedJvm jvm = future.join();
        return jvm.isAlive() ? jvm : null;
    }

    /** Convenience: a blocking call on the live child. */
    public byte[] invoke(String service, String method, byte[] payload) {
        return get().invoke(service, method, payload);
    }

    /** Records the death of {@code jvm} once; only crashes count. */
    private synchronized void accountDeath(IsolatedJvm jvm, IsolatedException cause) {
        if (jvm == current) {
            if (currentAccounted) {
                return;
            }
            currentAccounted = true;
        } else if (spare != null && spare.getNow(null) == jvm) {
            spare = null; // died idle; a new one is started with the next call
        } else {
            return;
        }
        if (!(cause instanceof IsolatedCrashException)) {
            return; // closed on purpose (by close() or by its owner)
        }
        crashes++;
        // keep the logs of the last crash only: a crash loop must not fill the temp directory
        if (lastCrashed != null) {
            lastCrashed.close();
        }
        lastCrashed = jvm;
        lastCrash = cause;
        lastCrashAt = Instant.now();
        long now = System.nanoTime();
        crashTimes.addLast(now);
        pruneCrashTimes(now);
        LOG.log(Level.WARNING, cause.getMessage());
        if (crashTimes.size() > maxRestarts && !closed) {
            gaveUp = true;
            closed = true;
            LOG.log(Level.ERROR, giveUpMessage());
        }
    }

    private void pruneCrashTimes(long now) {
        while (!crashTimes.isEmpty() && now - crashTimes.peekFirst() > window.toNanos()) {
            crashTimes.removeFirst();
        }
    }

    private String giveUpMessage() {
        return "The isolated JVM crashed "
                + crashTimes.size()
                + " times within "
                + window
                + " (at most "
                + maxRestarts
                + " restarts allowed); giving up";
    }

    /** A snapshot of the supervisor's state and counters. */
    public synchronized Health health() {
        if (current != null && !current.isAlive()) {
            // calls fail just before the death is reported: wait for it (short) so a crash a
            // caller has just seen is already counted
            try {
                accountDeath(current, current.terminated().get(5, TimeUnit.SECONDS));
            } catch (TimeoutException | ExecutionException e) {
                // not reported yet: the snapshot says DOWN, the crash is counted later
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        if (!gaveUp) {
            pruneCrashTimes(System.nanoTime());
        }
        boolean alive = current != null && current.isAlive();
        State state =
                gaveUp
                        ? State.GAVE_UP
                        : closed
                                ? State.CLOSED
                                : alive ? State.RUNNING : current != null ? State.DOWN : State.IDLE;
        if (state == State.IDLE && starts.get() > 0) {
            state = State.DOWN;
        }
        IsolatedJvm ready = readySpare();
        return new Health(
                state,
                alive ? current.pid() : -1,
                ready != null ? ready.pid() : -1,
                alive ? currentStartedAt : null,
                starts.get(),
                startFailures.get(),
                crashes,
                crashTimes.size(),
                lastCrash,
                lastCrashAt);
    }

    /** How many children were started so far. */
    public synchronized int starts() {
        return starts.get();
    }

    /** The exception the last crashed child failed its calls with, or null. */
    public synchronized IsolatedException lastCrash() {
        return lastCrash;
    }

    @Override
    public synchronized void close() {
        closed = true;
        discardSpare();
        if (current != null) {
            currentAccounted = true;
            current.close();
            current = null;
            currentStartedAt = null;
        }
    }
}
