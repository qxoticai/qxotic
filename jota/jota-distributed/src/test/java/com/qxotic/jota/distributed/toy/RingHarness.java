package com.qxotic.jota.distributed.toy;

import com.qxotic.jota.distributed.cluster.DeviceSpec;
import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.NodeSpec;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import com.qxotic.jota.distributed.codec.BinaryProgramCodec;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.planner.LinearPartitionPlanner;
import com.qxotic.jota.distributed.program.ModelProgram;
import com.qxotic.jota.distributed.program.WeightSource;
import com.qxotic.jota.distributed.ring.RingDriver;
import com.qxotic.jota.distributed.ring.RingWorker;
import com.qxotic.jota.distributed.ring.StepRegistry;
import com.qxotic.jota.distributed.transport.Transport;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.function.BiFunction;
import java.util.function.IntFunction;

/** Runs a driver and its workers as threads of the test JVM. */
public final class RingHarness implements AutoCloseable {

    public static final long GIB = 1L << 30;

    /** Per-worker overrides. */
    public record WorkerSetup(ModelProgram program, WeightSource weights, StepRegistry kernels) {}

    private final List<CompletableFuture<Void>> workers = new ArrayList<>();
    private RingDriver driver;

    /**
     * @param memories usable memory of rank 0..N (driver first)
     * @param transports transport for an identity
     */
    public static RingHarness start(
            ToyModel model,
            long[] memories,
            PlanOptions options,
            BiFunction<LocalIdentity, Integer, Transport> transports,
            List<PeerAddress> peers,
            IntFunction<WorkerSetup> setups) {
        RingHarness h = new RingHarness();
        int world = memories.length;
        for (int rank = 1; rank < world; rank++) {
            LocalIdentity id = new LocalIdentity(rank, peers);
            Transport t = transports.apply(id, rank);
            WorkerSetup s = setups.apply(rank);
            NodeSpec node = node(rank, peers.get(rank), memories[rank]);
            h.workers.add(
                    CompletableFuture.runAsync(
                            () ->
                                    RingWorker.serve(
                                            new RingWorker.Config(
                                                    t,
                                                    node,
                                                    s.program(),
                                                    s.weights(),
                                                    s.kernels(),
                                                    new BinaryProgramCodec())),
                            r -> Thread.ofVirtual().start(r)));
        }
        LocalIdentity id = new LocalIdentity(0, peers);
        h.driver =
                RingDriver.start(
                        new RingDriver.Config(
                                transports.apply(id, 0),
                                node(0, peers.getFirst(), memories[0]),
                                model.program(),
                                new LinearPartitionPlanner(),
                                options,
                                new BinaryProgramCodec(),
                                Duration.ofSeconds(10)));
        return h;
    }

    public static IntFunction<WorkerSetup> sameModel(ToyModel model) {
        return rank -> new WorkerSetup(model.program(), model.weights(), model.kernels());
    }

    public static NodeSpec node(int rank, PeerAddress address, long memory) {
        return new NodeSpec(
                rank,
                address,
                List.of(new DeviceSpec("panama:0", memory, 0, 0, 0)),
                Map.of("test", "true"));
    }

    public static List<PeerAddress> logicalPeers(int world) {
        List<PeerAddress> peers = new ArrayList<>();
        for (int i = 0; i < world; i++) {
            peers.add(new PeerAddress(i, "local", 0));
        }
        return peers;
    }

    public RingDriver driver() {
        return driver;
    }

    public List<CompletableFuture<Void>> workers() {
        return workers;
    }

    /** Waits for every worker to stop; returns the first worker failure, or null. */
    public Throwable awaitWorkers() {
        Throwable first = null;
        for (CompletableFuture<Void> w : workers) {
            try {
                w.get(20, TimeUnit.SECONDS);
            } catch (Exception e) {
                if (first == null) {
                    first = e.getCause() != null ? e.getCause() : e;
                }
            }
        }
        return first;
    }

    @Override
    public void close() {
        if (driver != null) {
            driver.close();
        }
    }
}
