package com.qxotic.jinfer.distributed;

import com.qxotic.jota.distributed.plan.DistributedProgram;
import com.qxotic.jota.distributed.plan.PlanReport;
import com.qxotic.jota.distributed.program.BufferSpec;
import com.qxotic.jota.distributed.ring.RingDriver;
import com.qxotic.jota.distributed.session.DistributedSession;
import com.qxotic.jota.distributed.session.RemoteSequence;
import java.util.Objects;
import java.util.function.Supplier;

/**
 * Rank 0's session over TCP, rebuilt after a failure. A watcher notices a failed ring, closes it
 * (freeing the port) and runs rendezvous and planning again with whichever workers listen: workers
 * serve one driver after another, and a replaced pod waits for the next. Until the new ring is up,
 * {@link #open} fails with the old failure.
 *
 * <p>Sequences opened before a failure stay failed: their K/V lived on the old ring. New sequences
 * use the new one. {@link #generation()} counts the rings.
 */
final class RecoveringSession implements DistributedSession {

    private static final System.Logger LOG = System.getLogger(RecoveringSession.class.getName());
    private static final long WATCH_MILLIS = 250;
    private static final long MAX_BACKOFF_MILLIS = 30_000;

    private final Supplier<RingDriver> start;
    private final Thread watcher;
    private volatile RingDriver current;
    private volatile long generation;
    private volatile boolean closed;

    /**
     * @param start starts a driver on a fresh transport and returns once every worker has loaded
     *     its stage; called once here, then after each failure
     */
    RecoveringSession(Supplier<RingDriver> start) {
        this.start = Objects.requireNonNull(start, "start");
        this.current = start.get();
        this.watcher =
                Thread.ofPlatform().daemon().name("jinfer-distributed-recovery").start(this::watch);
    }

    private void watch() {
        long backoff = 1_000;
        while (!closed) {
            try {
                Thread.sleep(WATCH_MILLIS);
            } catch (InterruptedException e) {
                return;
            }
            RingDriver failed = current;
            if (closed || failed.isHealthy()) {
                continue;
            }
            String why =
                    failed.failure().map(RuntimeException::getMessage).orElse("session closed");
            failed.close(); // releases the transport and its port
            LOG.log(
                    System.Logger.Level.WARNING,
                    "pipeline failed (generation {0}): {1}; rebuilding the ring",
                    generation,
                    why);
            try {
                RingDriver next = start.get();
                synchronized (this) {
                    if (closed) {
                        next.close();
                        return;
                    }
                    current = next;
                    generation++;
                }
                backoff = 1_000;
                LOG.log(
                        System.Logger.Level.INFO,
                        "pipeline rebuilt (generation {0}):\n{1}",
                        generation,
                        next.report());
            } catch (RuntimeException e) {
                LOG.log(
                        System.Logger.Level.WARNING,
                        "rebuilding the ring failed, retrying in {0} ms: {1}",
                        backoff,
                        e.getMessage());
                try {
                    Thread.sleep(backoff);
                } catch (InterruptedException interrupted) {
                    return;
                }
                backoff = Math.min(MAX_BACKOFF_MILLIS, backoff * 2);
            }
        }
    }

    /** Rings started so far, minus one: 0 until the first recovery. */
    @Override
    public long generation() {
        return generation;
    }

    @Override
    public DistributedProgram program() {
        return current.program();
    }

    @Override
    public PlanReport report() {
        return current.report();
    }

    @Override
    public BufferSpec inputActivation() {
        return current.inputActivation();
    }

    @Override
    public BufferSpec outputActivation() {
        return current.outputActivation();
    }

    @Override
    public RemoteSequence open() {
        return current.open();
    }

    @Override
    public boolean isHealthy() {
        return !closed && current.isHealthy();
    }

    @Override
    public void close() {
        synchronized (this) {
            if (closed) {
                return;
            }
            closed = true;
        }
        watcher.interrupt();
        current.close();
    }
}
