package com.qxotic.jota.distributed.ring;

import com.qxotic.jota.Layout;
import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.NodeSpec;
import com.qxotic.jota.distributed.codec.ClusterCodec;
import com.qxotic.jota.distributed.plan.DistributedProgram;
import com.qxotic.jota.distributed.plan.DistributedProgramCodec;
import com.qxotic.jota.distributed.plan.StagePlan;
import com.qxotic.jota.distributed.program.BufferSpec;
import com.qxotic.jota.distributed.program.DimBindings;
import com.qxotic.jota.distributed.program.ModelProgram;
import com.qxotic.jota.distributed.program.WeightSource;
import com.qxotic.jota.distributed.session.PlanMismatchException;
import com.qxotic.jota.distributed.session.StageFailedException;
import com.qxotic.jota.distributed.transport.ChannelClosedException;
import com.qxotic.jota.distributed.transport.InboundChannel;
import com.qxotic.jota.distributed.transport.OutboundChannel;
import com.qxotic.jota.distributed.transport.Transport;
import com.qxotic.jota.memory.Memories;
import com.qxotic.jota.memory.Memory;
import com.qxotic.jota.memory.MemoryView;
import java.io.PrintWriter;
import java.io.StringWriter;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;

/**
 * A worker rank (rank ≥ 1): receives from the previous rank, runs its stage, sends to the next
 * rank.
 *
 * <p>Two threads: a receiver that reads messages into a pool of {@code queueDepth + 1} buffers (so
 * the next micro-batch arrives while the current one computes), and the calling thread, which
 * handles messages in arrival order. Control messages travel the ring like data, so an {@code OPEN}
 * always reaches a stage before the data of its sequence.
 *
 * <p>Any failure sends an {@code ABORT} downstream (it reaches the driver, which fails every open
 * sequence), closes the transport and is rethrown from {@link #serve}.
 */
public final class RingWorker {

    /**
     * @param program the model program this rank built from its copy of the model
     * @param weights loads the weights the plan gives this rank
     */
    public record Config(
            Transport transport,
            NodeSpec self,
            ModelProgram program,
            WeightSource weights,
            StepRegistry kernels,
            DistributedProgramCodec codec) {
        public Config {
            Objects.requireNonNull(transport, "transport");
            Objects.requireNonNull(self, "self");
            Objects.requireNonNull(program, "program");
            Objects.requireNonNull(weights, "weights");
            Objects.requireNonNull(kernels, "kernels");
            Objects.requireNonNull(codec, "codec");
            if (self.rank() != transport.identity().rank()) {
                throw new IllegalArgumentException(
                        "node rank "
                                + self.rank()
                                + " != transport rank "
                                + transport.identity().rank());
            }
        }
    }

    private record Message(
            RingHeader header,
            byte[] bytes,
            MemoryView<?> view,
            Memory<MemorySegment> buffer,
            RuntimeException failure) {}

    private static final Duration RECEIVER_STOP_TIMEOUT = Duration.ofSeconds(5);

    private final Config config;
    private final LocalIdentity identity;
    private final BlockingQueue<Message> inbox;
    private volatile BlockingQueue<Memory<MemorySegment>> pool;
    private volatile BufferSpec incoming;
    private volatile long contextCapacity;
    private final Arena arena = Arena.ofShared();
    private StageExecutor executor;

    private RingWorker(Config config) {
        this.config = config;
        this.identity = config.transport().identity();
        this.inbox = new ArrayBlockingQueue<>(64);
    }

    /**
     * Serves until the driver shuts the ring down (returns normally) or a rank fails (throws).
     *
     * @throws StageFailedException when this or another rank failed
     */
    public static void serve(Config config) {
        new RingWorker(config).run();
    }

    private void run() {
        Transport transport = config.transport();
        OutboundChannel out = null;
        Thread receiver = null;
        try {
            if (identity.isDriver()) {
                throw new IllegalArgumentException("rank 0 is the driver, not a worker");
            }
            out = transport.connect(identity.nextRank());
            InboundChannel in = transport.accept(identity.previousRank());
            receiver =
                    Thread.ofVirtual()
                            .name("jota-distributed-recv-" + identity.rank())
                            .start(() -> receive(in));
            loop(out);
        } catch (StageFailedException e) {
            throw e;
        } catch (RuntimeException e) {
            if (out != null) {
                abort(out, e);
            }
            throw new StageFailedException(identity.rank(), e.toString(), e);
        } catch (OutOfMemoryError e) {
            // typically while loading the owned weights: tell the ring why before dying
            if (out != null) {
                abort(out, e);
            }
            throw e;
        } finally {
            if (receiver != null) {
                receiver.interrupt();
            }
            if (executor != null) {
                executor.close();
            }
            transport.close();
            closeArena(receiver);
        }
    }

    /**
     * Closes the pool's arena once the receiver has stopped: a read into a pool buffer holds the
     * arena's scope, and closing under it would throw from the finally block, hiding the real
     * failure and ending the worker process. The closed transport unblocks the read; a receiver
     * that still has not stopped leaves the arena open rather than failing.
     */
    private void closeArena(Thread receiver) {
        if (receiver != null) {
            try {
                if (!receiver.join(RECEIVER_STOP_TIMEOUT)) {
                    return; // leak the pool rather than close it under a live read
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
        }
        try {
            arena.close();
        } catch (IllegalStateException ignored) {
            // still acquired somewhere: the arena is left to the process, not worth a crash
        }
    }

    private void loop(OutboundChannel out) {
        while (true) {
            Message m = take();
            if (m.failure() != null) {
                throw m.failure();
            }
            RingHeader h = m.header();
            switch (h.kind()) {
                case HELLO -> {
                    List<NodeSpec> nodes = new ArrayList<>(ClusterCodec.decodeNodes(m.bytes()));
                    nodes.add(config.self());
                    byte[] payload = ClusterCodec.encodeNodes(nodes);
                    RingHeaderCodec.send(out, RingHeader.control(RingMessage.HELLO, 0), payload);
                }
                case PLAN -> {
                    install(m.bytes());
                    RingHeaderCodec.send(out, h, m.bytes());
                }
                case OPEN -> {
                    executor.open(h.sequenceId());
                    RingHeaderCodec.send(out, h, new byte[0]);
                }
                case CLOSE -> {
                    executor.close(h.sequenceId());
                    RingHeaderCodec.send(out, h, new byte[0]);
                }
                case DATA -> {
                    MemoryView<?> result =
                            executor.isPassThrough()
                                    ? m.view()
                                    : executor.run(
                                            h.sequenceId(), h.bindings(contextCapacity), m.view());
                    RingHeaderCodec.send(out, h, result);
                    pool.add(m.buffer());
                }
                case SHUTDOWN -> {
                    RingHeaderCodec.send(out, h, new byte[0]);
                    return;
                }
                case ABORT -> {
                    RingHeaderCodec.send(out, h, m.bytes()); // pass the report on to the driver
                    ClusterCodec.Failure f = ClusterCodec.decodeFailure(m.bytes());
                    throw new StageFailedException(f.rank(), f.report());
                }
            }
        }
    }

    private void install(byte[] encoded) {
        if (executor != null) {
            throw new IllegalStateException("a plan was already installed");
        }
        DistributedProgramCodec codec = config.codec();
        DistributedProgram program = codec.decode(encoded);
        String hash = codec.hash(program);
        if (!hash.equals(program.hash())) {
            throw new PlanMismatchException(
                    "plan hash " + program.hash() + " does not match its content (" + hash + ")");
        }
        if (!program.model().equals(config.program().model())) {
            throw new PlanMismatchException(
                    "plan is for model "
                            + program.model()
                            + " but rank "
                            + identity.rank()
                            + " loaded "
                            + config.program().model());
        }
        if (program.worldSize() != identity.worldSize()) {
            throw new PlanMismatchException(
                    "plan has " + program.worldSize() + " ranks, ring has " + identity.worldSize());
        }
        StagePlan stage = program.stage(identity.rank());
        var weights = config.weights().load(stage.ownedWeights());
        executor =
                new StageExecutor(
                        config.program(),
                        stage.ranges(),
                        weights,
                        config.kernels(),
                        program.options());
        incoming = program.channels().get(identity.previousRank()).activation();
        contextCapacity = program.options().contextCapacity();
        long bytes = program.channels().get(identity.previousRank()).maxBytes();
        BlockingQueue<Memory<MemorySegment>> buffers =
                new ArrayBlockingQueue<>(program.options().queueDepth() + 1);
        for (int i = 0; i <= program.options().queueDepth(); i++) {
            buffers.add(Memories.of(arena.allocate(Math.max(1, bytes), 64)));
        }
        pool = buffers;
    }

    /** Receiver thread: reads every message, data into pooled buffers, then hands it over. */
    private void receive(InboundChannel in) {
        try {
            while (true) {
                RingHeader h = RingHeaderCodec.next(in);
                Message m;
                if (h.kind() == RingMessage.DATA) {
                    BlockingQueue<Memory<MemorySegment>> buffers = pool;
                    if (buffers == null) {
                        throw new IllegalStateException("data received before the plan");
                    }
                    Memory<MemorySegment> buffer = buffers.take();
                    DimBindings b = h.bindings(contextCapacity);
                    MemoryView<MemorySegment> view =
                            MemoryView.of(
                                    buffer,
                                    0,
                                    incoming.dataType(),
                                    Layout.rowMajor(incoming.shape().resolve(b)));
                    in.readPayload(view);
                    m = new Message(h, null, view, buffer, null);
                } else {
                    m = new Message(h, in.readPayloadBytes(), null, null, null);
                }
                inbox.put(m);
                if (h.kind() == RingMessage.SHUTDOWN || h.kind() == RingMessage.ABORT) {
                    return;
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (ChannelClosedException e) {
            inbox.offer(
                    new Message(
                            null,
                            null,
                            null,
                            null,
                            new ChannelClosedException(
                                    "rank "
                                            + identity.rank()
                                            + " lost its link from rank "
                                            + identity.previousRank(),
                                    e)));
        } catch (RuntimeException e) {
            inbox.offer(new Message(null, null, null, null, e));
        }
    }

    private Message take() {
        try {
            return inbox.take();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("worker interrupted", e);
        }
    }

    private void abort(OutboundChannel out, Throwable e) {
        try {
            byte[] report = ClusterCodec.encodeFailure(identity.rank(), describe(e));
            RingHeaderCodec.send(out, RingHeader.control(RingMessage.ABORT, 0), report);
        } catch (RuntimeException ignored) {
            // the link may be what failed
        }
    }

    static String describe(Throwable e) {
        StringWriter s = new StringWriter();
        e.printStackTrace(new PrintWriter(s));
        String text = s.toString();
        return text.length() > 4000 ? text.substring(0, 4000) + "…" : text;
    }
}
