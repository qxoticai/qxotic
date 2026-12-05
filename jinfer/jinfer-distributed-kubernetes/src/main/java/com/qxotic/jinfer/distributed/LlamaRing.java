package com.qxotic.jinfer.distributed;

import com.qxotic.jinfer.kernels.RoPE;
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
import com.qxotic.jota.distributed.tcp.TcpTransport;
import com.qxotic.jota.distributed.topology.NodeResources;
import com.qxotic.jota.distributed.transport.Transport;
import java.time.Duration;
import java.util.List;
import java.util.Map;

/** Starts the two sides of a Llama ring: the driver (rank 0) and a worker stage. */
public final class LlamaRing {

    private LlamaRing() {}

    /** JVM memory outside the heap and outside our arenas: GC structures, code, classes, stacks. */
    static final long JVM_OVERHEAD = 256L << 20;

    /** What this rank tells the planner about itself. */
    public static NodeSpec node(LocalIdentity identity, DistributedSettings settings) {
        PeerAddress self = identity.self();
        long memory = nodeMemory(settings, NodeResources.memoryLimitBytes(), identity.worldSize());
        return new NodeSpec(
                self.rank(),
                self,
                List.of(
                        new DeviceSpec(
                                "panama:0",
                                memory,
                                reservedBytes(
                                        settings, Runtime.getRuntime().maxMemory(), self.rank()),
                                0,
                                0)),
                Map.of("runtime", "jinfer"));
    }

    /**
     * Memory this rank reports as its own: an explicit {@code nodeMemory} as stated, otherwise the
     * detected memory. In {@code inproc} mode all ranks share one host, so each reports an equal
     * share of it instead of all of it (the plan would otherwise count the host once per rank).
     */
    static long nodeMemory(DistributedSettings settings, long detected, int worldSize) {
        if (settings.nodeMemory() > 0) {
            return settings.nodeMemory();
        }
        return settings.mode().equals("inproc") ? detected / worldSize : detected;
    }

    /**
     * Memory this rank keeps out of the plan: the configured reserve, but at least the JVM's own
     * share (its maximum heap plus {@link #JVM_OVERHEAD}). The heap is not weights or caches, yet a
     * worker fills it: without {@code -Xmx} on a 125 GB host a Llama 1B worker committed 3 GB of
     * heap for a 0.9 GB plan. In a container the default maximum heap is a quarter of the limit. An
     * explicit {@code nodeMemory} is planned as stated, with the configured reserve only. In {@code
     * inproc} mode every rank is a thread of one JVM: rank 0 reserves its heap, the workers the
     * configured reserve only.
     */
    static long reservedBytes(DistributedSettings settings, long maxHeap, int rank) {
        if (settings.nodeMemory() > 0) {
            return settings.reservedBytes(); // an explicit budget: planned as stated
        }
        boolean sharedJvm = settings.mode().equals("inproc") && rank != 0;
        long jvm = maxHeap == Long.MAX_VALUE || sharedJvm ? 0 : maxHeap + JVM_OVERHEAD;
        return Math.max(settings.reservedBytes(), jvm);
    }

    /** A TCP transport for this rank. */
    public static Transport tcp(LocalIdentity identity, DistributedSettings settings) {
        return new TcpTransport(identity, settings.transportOptions());
    }

    /**
     * Rank 0: collects the nodes, plans {@code program} and installs it on every worker (each loads
     * its layers before this returns).
     */
    public static RingDriver startDriver(
            Transport transport,
            ModelProgram program,
            PlanOptions options,
            DistributedSettings settings) {
        return RingDriver.start(
                new RingDriver.Config(
                        transport,
                        node(transport.identity(), settings),
                        program,
                        new LinearPartitionPlanner(),
                        options,
                        new BinaryProgramCodec(),
                        Duration.ofSeconds(30)));
    }

    /**
     * A worker rank: serves the ring until the driver shuts it down (returns) or a rank fails
     * (throws {@code StageFailedException}). Weights come from {@code weights}; the kernels are
     * fresh for each call.
     */
    public static void serveWorker(
            Transport transport,
            LlamaCheckpoint checkpoint,
            GgufWeights weights,
            DistributedSettings settings) {
        serveWorker(transport, checkpoint, checkpoint.rope(weights), weights, settings);
    }

    /**
     * As above with the RoPE schedule computed once and any weight source (a worker keeps both
     * across drivers, see {@link RetainedWeights}).
     */
    public static void serveWorker(
            Transport transport,
            LlamaCheckpoint checkpoint,
            RoPE.Schedule rope,
            WeightSource weights,
            DistributedSettings settings) {
        try (LlamaStageKernels kernels =
                new LlamaStageKernels(
                        checkpoint.configuration(), rope, checkpoint.tensors().keySet())) {
            serveWorker(transport, checkpoint.program(), weights, kernels.registry(), settings);
        }
    }

    /** As above with any weight source and kernels (tests use weights held in memory). */
    public static void serveWorker(
            Transport transport,
            ModelProgram program,
            WeightSource weights,
            StepRegistry kernels,
            DistributedSettings settings) {
        RingWorker.serve(
                new RingWorker.Config(
                        transport,
                        node(transport.identity(), settings),
                        program,
                        weights,
                        kernels,
                        new BinaryProgramCodec()));
    }
}
