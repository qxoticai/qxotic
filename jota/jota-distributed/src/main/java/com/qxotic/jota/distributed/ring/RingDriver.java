package com.qxotic.jota.distributed.ring;

import com.qxotic.jota.Shape;
import com.qxotic.jota.distributed.cluster.ClusterSpec;
import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.NodeSpec;
import com.qxotic.jota.distributed.codec.ClusterCodec;
import com.qxotic.jota.distributed.io.Payloads;
import com.qxotic.jota.distributed.plan.DistributedProgram;
import com.qxotic.jota.distributed.plan.DistributedProgramCodec;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.plan.PlanReport;
import com.qxotic.jota.distributed.plan.PlanResult;
import com.qxotic.jota.distributed.plan.Planner;
import com.qxotic.jota.distributed.program.BufferSpec;
import com.qxotic.jota.distributed.program.DimBindings;
import com.qxotic.jota.distributed.program.ModelProgram;
import com.qxotic.jota.distributed.session.DistributedException;
import com.qxotic.jota.distributed.session.DistributedSession;
import com.qxotic.jota.distributed.session.MicroBatch;
import com.qxotic.jota.distributed.session.PlanMismatchException;
import com.qxotic.jota.distributed.session.RemoteSequence;
import com.qxotic.jota.distributed.session.StageFailedException;
import com.qxotic.jota.distributed.transport.ChannelClosedException;
import com.qxotic.jota.distributed.transport.InboundChannel;
import com.qxotic.jota.distributed.transport.OutboundChannel;
import com.qxotic.jota.distributed.transport.Transport;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.time.Duration;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Rank 0 of the ring. {@link #start} runs the start-up protocol — HELLO collects every node's
 * description, the planner cuts the model, PLAN installs the stages — then returns a {@link
 * DistributedSession} that sends micro-batches to rank 1 and receives results from the last rank.
 */
public final class RingDriver implements DistributedSession {

    /**
     * @param shutdownTimeout how long {@link #close()} waits for the ring to confirm shutdown
     */
    public record Config(
            Transport transport,
            NodeSpec self,
            ModelProgram program,
            Planner planner,
            PlanOptions options,
            DistributedProgramCodec codec,
            Duration shutdownTimeout) {
        public Config {
            Objects.requireNonNull(transport, "transport");
            Objects.requireNonNull(self, "self");
            Objects.requireNonNull(program, "program");
            Objects.requireNonNull(planner, "planner");
            Objects.requireNonNull(options, "options");
            Objects.requireNonNull(codec, "codec");
            Objects.requireNonNull(shutdownTimeout, "shutdownTimeout");
            if (!transport.identity().isDriver() || self.rank() != 0) {
                throw new IllegalArgumentException("the driver must be rank 0");
            }
        }
    }

    private record Result(RingHeader header, byte[] payload, RuntimeException failure) {}

    private final Config config;
    private final LocalIdentity identity;
    private final OutboundChannel out;
    private final InboundChannel in;
    private final DistributedProgram program;
    private final PlanReport report;
    private final Semaphore slots;
    private final Map<Long, Sequence> sequences = new ConcurrentHashMap<>();
    private final AtomicLong nextSequence = new AtomicLong(1);
    private final CountDownLatch shutdownConfirmed = new CountDownLatch(1);
    private final Thread receiver;
    private volatile RuntimeException failure;
    private volatile boolean closed;

    private RingDriver(
            Config config,
            OutboundChannel out,
            InboundChannel in,
            DistributedProgram program,
            PlanReport report) {
        this.config = config;
        this.identity = config.transport().identity();
        this.out = out;
        this.in = in;
        this.program = program;
        this.report = report;
        this.slots = new Semaphore(program.options().maxSequences());
        this.receiver =
                Thread.ofVirtual().name("jota-distributed-driver-recv").start(this::receive);
    }

    /**
     * Connects the ring, collects the nodes, plans and installs the program.
     *
     * @throws DistributedException when no plan fits (with the planner's reasons)
     * @throws StageFailedException when a worker fails to install its stage
     */
    public static RingDriver start(Config config) {
        Transport transport = config.transport();
        LocalIdentity identity = transport.identity();
        OutboundChannel out = null;
        try {
            out = transport.connect(identity.nextRank());
            InboundChannel in = transport.accept(identity.previousRank());

            byte[] hello = ClusterCodec.encodeNodes(List.of(config.self()));
            RingHeaderCodec.send(out, RingHeader.control(RingMessage.HELLO, 0), hello);
            byte[] nodesBytes = expect(in, RingMessage.HELLO);
            List<NodeSpec> nodes = ClusterCodec.decodeNodes(nodesBytes);
            if (nodes.size() != identity.worldSize()) {
                throw new PlanMismatchException(
                        nodes.size() + " nodes answered, the ring has " + identity.worldSize());
            }
            ClusterSpec cluster = new ClusterSpec(nodes, List.of());

            PlanResult result = config.planner().plan(config.program(), cluster, config.options());
            if (result instanceof PlanResult.Infeasible infeasible) {
                shutdown(out, in);
                throw new DistributedException("no plan fits the cluster: " + infeasible);
            }
            PlanResult.Feasible feasible = (PlanResult.Feasible) result;
            DistributedProgram program = feasible.program();

            byte[] encoded = config.codec().encode(program);
            RingHeaderCodec.send(out, RingHeader.control(RingMessage.PLAN, 0), encoded);
            byte[] echoed = expect(in, RingMessage.PLAN);
            if (!Arrays.equals(encoded, echoed)) {
                throw new PlanMismatchException("the plan came back changed from the ring");
            }
            return new RingDriver(config, out, in, program, feasible.report());
        } catch (RuntimeException e) {
            transport.close();
            throw e;
        }
    }

    /** Reads the next message, which must be {@code kind} (an ABORT becomes an exception). */
    private static byte[] expect(InboundChannel in, RingMessage kind) {
        RingHeader h;
        try {
            h = RingHeaderCodec.next(in);
        } catch (ChannelClosedException e) {
            throw new StageFailedException(in.fromRank(), "link to the driver closed", e);
        }
        byte[] payload = in.readPayloadBytes();
        if (h.kind() == RingMessage.ABORT) {
            ClusterCodec.Failure f = ClusterCodec.decodeFailure(payload);
            throw new StageFailedException(f.rank(), f.report());
        }
        if (h.kind() != kind) {
            throw new PlanMismatchException("expected " + kind + " from the ring, got " + h.kind());
        }
        return payload;
    }

    private static void shutdown(OutboundChannel out, InboundChannel in) {
        try {
            RingHeaderCodec.send(out, RingHeader.control(RingMessage.SHUTDOWN, 0), new byte[0]);
            expect(in, RingMessage.SHUTDOWN);
        } catch (RuntimeException ignored) {
            // closing anyway
        }
    }

    @Override
    public DistributedProgram program() {
        return program;
    }

    @Override
    public PlanReport report() {
        return report;
    }

    @Override
    public BufferSpec inputActivation() {
        return config.program().ringInput();
    }

    @Override
    public BufferSpec outputActivation() {
        return config.program().ringOutput();
    }

    @Override
    public boolean isHealthy() {
        return failure == null && !closed;
    }

    /** Why the ring failed (the first failure seen), or empty while it is healthy. */
    public Optional<RuntimeException> failure() {
        return Optional.ofNullable(failure);
    }

    @Override
    public RemoteSequence open() {
        checkHealthy();
        if (!slots.tryAcquire()) {
            throw new DistributedException(
                    "all "
                            + program.options().maxSequences()
                            + " sequence slots are in use (PlanOptions.maxSequences)");
        }
        long id = nextSequence.getAndIncrement();
        Sequence s = new Sequence(id);
        sequences.put(id, s);
        try {
            RingHeaderCodec.send(out, RingHeader.control(RingMessage.OPEN, id), new byte[0]);
        } catch (RuntimeException e) {
            sequences.remove(id);
            slots.release();
            throw fail(new StageFailedException(1, "cannot reach rank 1", e));
        }
        return s;
    }

    private void checkHealthy() {
        RuntimeException f = failure;
        if (f != null) {
            throw f;
        }
        if (closed) {
            throw new DistributedException("session is closed");
        }
    }

    private RuntimeException fail(RuntimeException f) {
        if (failure == null) {
            failure = f;
            for (Sequence s : sequences.values()) {
                s.results.offer(new Result(null, null, f));
            }
        }
        return failure;
    }

    /** Receiver thread: results go to their sequence, in ring order. */
    private void receive() {
        try {
            while (true) {
                RingHeader h = RingHeaderCodec.next(in);
                switch (h.kind()) {
                    case DATA -> {
                        byte[] payload = in.readPayloadBytes();
                        Sequence s = sequences.get(h.sequenceId());
                        if (s != null) {
                            s.results.put(new Result(h, payload, null));
                        }
                    }
                    case OPEN, CLOSE -> in.skipPayload();
                    case SHUTDOWN -> {
                        in.skipPayload();
                        shutdownConfirmed.countDown();
                        return;
                    }
                    case ABORT -> {
                        ClusterCodec.Failure f = ClusterCodec.decodeFailure(in.readPayloadBytes());
                        fail(new StageFailedException(f.rank(), f.report()));
                        return;
                    }
                    case HELLO, PLAN -> {
                        in.skipPayload();
                        fail(
                                new PlanMismatchException(
                                        "unexpected " + h.kind() + " while serving"));
                        return;
                    }
                }
            }
        } catch (ChannelClosedException e) {
            if (!closed) {
                fail(
                        new StageFailedException(
                                identity.previousRank(), "link to the driver closed", e));
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (RuntimeException e) {
            fail(new DistributedException("driver receiver failed", e));
        } finally {
            shutdownConfirmed.countDown();
        }
    }

    @Override
    public void close() {
        if (closed) {
            return;
        }
        if (failure == null) {
            try {
                RingHeaderCodec.send(out, RingHeader.control(RingMessage.SHUTDOWN, 0), new byte[0]);
                shutdownConfirmed.await(config.shutdownTimeout().toMillis(), TimeUnit.MILLISECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (RuntimeException ignored) {
                // the ring is gone already
            }
        }
        closed = true;
        config.transport().close();
        receiver.interrupt();
        for (Sequence s : sequences.values()) {
            s.results.offer(new Result(null, null, new DistributedException("session is closed")));
        }
    }

    private final class Sequence implements RemoteSequence {
        private final long id;
        private final BlockingQueue<Result> results = new LinkedBlockingQueue<>();
        private final AtomicInteger inFlight = new AtomicInteger();
        private long submitted;
        private long received;
        private volatile boolean sequenceClosed;

        Sequence(long id) {
            this.id = id;
        }

        @Override
        public long id() {
            return id;
        }

        @Override
        public int contextCapacity() {
            return program.options().contextCapacity();
        }

        @Override
        public synchronized void submit(MemoryView<?> input, MicroBatch batch) {
            checkOpen();
            if (batch.startPos() + batch.tokens() > contextCapacity()) {
                throw new IllegalArgumentException(
                        "micro-batch ends at "
                                + (batch.startPos() + batch.tokens())
                                + ", beyond contextCapacity "
                                + contextCapacity());
            }
            if (batch.tokens() > program.options().maxTokens()) {
                throw new IllegalArgumentException(
                        "micro-batch of "
                                + batch.tokens()
                                + " rows exceeds maxTokens "
                                + program.options().maxTokens());
            }
            requireShape(input, inputActivation(), batch, "input");
            RingHeader h =
                    new RingHeader(
                            RingMessage.DATA,
                            id,
                            submitted,
                            batch.startPos(),
                            batch.tokens(),
                            batch.outputs());
            try {
                RingHeaderCodec.send(out, h, input);
            } catch (ChannelClosedException e) {
                throw fail(new StageFailedException(1, "cannot reach rank 1", e));
            }
            submitted++;
            inFlight.incrementAndGet();
        }

        @Override
        public MicroBatch receive(MemoryView<?> output) {
            checkOpen();
            Result r;
            try {
                r = results.take();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new DistributedException("interrupted while waiting for a result", e);
            }
            if (r.failure() != null) {
                throw r.failure();
            }
            RingHeader h = r.header();
            if (h.microBatch() != received) {
                throw new IllegalStateException(
                        "sequence "
                                + id
                                + ": got micro-batch "
                                + h.microBatch()
                                + ", expected "
                                + received);
            }
            received++;
            inFlight.decrementAndGet();
            MicroBatch batch = new MicroBatch(h.startPos(), h.tokens(), h.outputs());
            requireShape(output, outputActivation(), batch, "output");
            Payloads.copyInto(MemorySegment.ofArray(r.payload()), output);
            return batch;
        }

        @Override
        public int inFlight() {
            return inFlight.get();
        }

        private void checkOpen() {
            if (sequenceClosed) {
                throw new IllegalStateException("sequence " + id + " is closed");
            }
            checkHealthy();
        }

        private void requireShape(
                MemoryView<?> view, BufferSpec spec, MicroBatch batch, String what) {
            DimBindings b =
                    new DimBindings(
                            batch.tokens(), batch.outputs(), batch.startPos(), contextCapacity());
            Shape expected = spec.shape().resolve(b);
            if (!view.dataType().equals(spec.dataType())
                    || view.shape().size() != expected.size()) {
                throw new IllegalArgumentException(
                        what
                                + " must be "
                                + spec.dataType()
                                + expected
                                + ", got "
                                + view.dataType()
                                + view.shape());
            }
        }

        @Override
        public void close() {
            if (sequenceClosed) {
                return;
            }
            sequenceClosed = true;
            sequences.remove(id);
            try {
                if (isHealthy()) {
                    RingHeaderCodec.send(
                            out, RingHeader.control(RingMessage.CLOSE, id), new byte[0]);
                }
            } catch (RuntimeException ignored) {
                // the ring is failing; the state is gone with it
            } finally {
                slots.release();
            }
        }
    }
}
