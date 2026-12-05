package com.qxotic.jota.distributed.inprocess;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.transport.ChannelClosedException;
import com.qxotic.jota.distributed.transport.TransportOptions;
import java.time.Duration;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;

/**
 * Pipes between ranks living in one JVM (tests, or several stages sharing a host). Each pair {@code
 * (from, to)} has one bounded pipe; the sender blocks when it is full.
 */
public final class InProcessNetwork {

    private static final InProcessNetwork SHARED = new InProcessNetwork();

    private final Map<Long, Pipe> pipes = new HashMap<>();

    /** The network used by the {@code inprocess} {@link InProcessTransportProvider}. */
    public static InProcessNetwork shared() {
        return SHARED;
    }

    public InProcessTransport open(LocalIdentity identity, TransportOptions options) {
        return new InProcessTransport(this, identity, options);
    }

    synchronized Pipe pipe(int from, int to, int capacity) {
        return pipes.computeIfAbsent(key(from, to), k -> new Pipe(from, to, capacity));
    }

    /** Waits until the pipe {@code from -> to} exists (the sender connected). */
    Pipe awaitPipe(int from, int to, Duration timeout) {
        long deadline = System.nanoTime() + timeout.toNanos();
        synchronized (this) {
            while (true) {
                Pipe p = pipes.get(key(from, to));
                if (p != null) {
                    return p;
                }
                long left = deadline - System.nanoTime();
                if (left <= 0) {
                    throw new ChannelClosedException(
                            "rank "
                                    + from
                                    + " did not connect to rank "
                                    + to
                                    + " within "
                                    + timeout);
                }
                try {
                    TimeUnit.NANOSECONDS.timedWait(this, left);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    throw new ChannelClosedException("interrupted while waiting for rank " + from);
                }
            }
        }
    }

    synchronized void announce() {
        notifyAll();
    }

    synchronized void remove(Pipe pipe) {
        pipes.remove(key(pipe.from, pipe.to), pipe);
    }

    private static long key(int from, int to) {
        return ((long) from << 32) | (to & 0xffffffffL);
    }

    /** Pipes keyed by network name, for tests that run several rings at once. */
    private static final Map<String, InProcessNetwork> NAMED = new ConcurrentHashMap<>();

    public static InProcessNetwork named(String name) {
        return NAMED.computeIfAbsent(name, n -> new InProcessNetwork());
    }
}
