package com.qxotic.jota.distributed.planner;

import com.qxotic.jota.distributed.cluster.ClusterSpec;
import com.qxotic.jota.distributed.cluster.DeviceSpec;
import com.qxotic.jota.distributed.cluster.LinkSpec;
import com.qxotic.jota.distributed.cluster.NodeSpec;
import com.qxotic.jota.distributed.codec.BinaryProgramCodec;
import com.qxotic.jota.distributed.plan.ChannelKind;
import com.qxotic.jota.distributed.plan.ChannelPlan;
import com.qxotic.jota.distributed.plan.DistributedProgram;
import com.qxotic.jota.distributed.plan.Objective;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.plan.PlanReport;
import com.qxotic.jota.distributed.plan.PlanResult;
import com.qxotic.jota.distributed.plan.Planner;
import com.qxotic.jota.distributed.plan.SegmentRange;
import com.qxotic.jota.distributed.plan.StagePlan;
import com.qxotic.jota.distributed.program.BufferSpec;
import com.qxotic.jota.distributed.program.DimBindings;
import com.qxotic.jota.distributed.program.ModelProgram;
import com.qxotic.jota.distributed.program.SegmentResources;
import com.qxotic.jota.distributed.program.SegmentSpec;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Contiguous partition of the layer segments over the worker ranks of a ring, in rank order.
 *
 * <p>Rank 0 (driver) holds the input and output segments. Each worker gets one contiguous range of
 * layers, possibly empty (it then forwards activations). A range fits on a worker when its {@link
 * MemoryModel memory} is within the worker's usable memory minus the safety margin. Among the plans
 * that fit, {@link Objective#MIN_BOTTLENECK} minimizes the slowest stage (dynamic programming,
 * O(workers · layers²)), {@link Objective#MIN_STAGES} minimizes the number of non-empty workers
 * then the bottleneck, and {@link Objective#FIT_ONLY} fills workers greedily in rank order.
 *
 * <p>Deterministic: ties keep the earliest cut, nothing iterates a hash map.
 */
public final class LinearPartitionPlanner implements Planner {

    private static final double INFEASIBLE = Double.POSITIVE_INFINITY;

    private final BinaryProgramCodec codec = new BinaryProgramCodec();

    @Override
    public PlanResult plan(ModelProgram program, ClusterSpec cluster, PlanOptions options) {
        MemoryModel memory = new MemoryModel(program, options);
        int workers = cluster.workerCount();
        int first = program.firstLayer();
        int end = program.endLayer();
        int layers = end - first;
        List<String> reasons = new ArrayList<>();

        long driverBytes = memory.driverBytes();
        long driverCapacity = capacity(cluster.nodes().getFirst(), options);
        if (driverBytes > driverCapacity) {
            reasons.add(
                    "driver (rank 0) needs "
                            + mib(driverBytes)
                            + " for input/output segments but has "
                            + mib(driverCapacity));
        }
        if (workers < 1) {
            reasons.add("no worker rank: the ring needs at least one worker");
            return new PlanResult.Infeasible(reasons, 0, 1);
        }

        long maxCapacity = 0;
        long totalCapacity = 0;
        for (int w = 1; w <= workers; w++) {
            long c = capacity(cluster.nodes().get(w), options);
            maxCapacity = Math.max(maxCapacity, c);
            totalCapacity += c;
        }
        long totalLayerBytes = 0;
        for (int i = first; i < end; i++) {
            long single = memory.workerBytes(i, i + 1);
            totalLayerBytes += single - memory.workerBufferBytes(i, i + 1);
            if (single > maxCapacity) {
                reasons.add(
                        "segment "
                                + program.segments().get(i).name()
                                + " alone needs "
                                + mib(single)
                                + ", more than the largest worker ("
                                + mib(maxCapacity)
                                + ")");
            }
        }

        Assignment best = reasons.isEmpty() ? partition(program, cluster, options, memory) : null;
        if (best == null) {
            if (totalLayerBytes > totalCapacity) {
                reasons.add(
                        "layers need "
                                + mib(totalLayerBytes)
                                + " in total, workers offer "
                                + mib(totalCapacity));
            } else if (reasons.isEmpty()) {
                reasons.add(
                        "no contiguous split of "
                                + layers
                                + " layers fits the "
                                + workers
                                + " workers in rank order");
            }
            reasons.add(
                    "try: more workers, a smaller contextCapacity ("
                            + options.contextCapacity()
                            + "), fewer maxSequences ("
                            + options.maxSequences()
                            + ") or a smaller maxTokens ("
                            + options.maxTokens()
                            + ")");
            long missing = Math.max(0, totalLayerBytes - totalCapacity);
            int minimumWorkers =
                    maxCapacity == 0
                            ? Integer.MAX_VALUE
                            : (int)
                                    Math.min(
                                            Integer.MAX_VALUE,
                                            ceilDiv(totalLayerBytes, maxCapacity));
            return new PlanResult.Infeasible(reasons, missing, Math.max(minimumWorkers, 1));
        }
        return build(program, cluster, options, memory, best);
    }

    // ---- partition ----

    /** Layer range per worker (index 0 = rank 1). */
    private record Assignment(int[] cuts) {
        SegmentRange range(int worker, int firstLayer) {
            return new SegmentRange(firstLayer + cuts[worker], firstLayer + cuts[worker + 1]);
        }
    }

    private Assignment partition(
            ModelProgram program, ClusterSpec cluster, PlanOptions options, MemoryModel memory) {
        return switch (options.objective()) {
            case FIT_ONLY -> greedy(program, cluster, options, memory);
            case MIN_BOTTLENECK -> dynamic(program, cluster, options, memory, false);
            case MIN_STAGES -> dynamic(program, cluster, options, memory, true);
        };
    }

    private Assignment greedy(
            ModelProgram program, ClusterSpec cluster, PlanOptions options, MemoryModel memory) {
        int workers = cluster.workerCount();
        int first = program.firstLayer();
        int layers = program.endLayer() - first;
        int[] cuts = new int[workers + 1];
        int next = 0;
        for (int w = 0; w < workers; w++) {
            long cap = capacity(cluster.nodes().get(w + 1), options);
            int to = next;
            while (to < layers && memory.workerBytes(first + next, first + to + 1) <= cap) {
                to++;
            }
            if (memory.workerBytes(first + next, first + to) > cap) {
                return null; // even its buffers do not fit
            }
            cuts[w + 1] = to;
            next = to;
        }
        return next == layers ? new Assignment(cuts) : null;
    }

    /**
     * best[k][i]: best value covering layers [0, i) with workers 1..k. Value = bottleneck, or
     * (stages used, bottleneck) for MIN_STAGES encoded as stages · BIG + normalized bottleneck.
     */
    private Assignment dynamic(
            ModelProgram program,
            ClusterSpec cluster,
            PlanOptions options,
            MemoryModel memory,
            boolean minimizeStages) {
        int workers = cluster.workerCount();
        int first = program.firstLayer();
        int layers = program.endLayer() - first;
        double[][] bottleneck = new double[workers + 1][layers + 1];
        int[][] stages = new int[workers + 1][layers + 1];
        int[][] choice = new int[workers + 1][layers + 1];
        for (double[] row : bottleneck) {
            java.util.Arrays.fill(row, INFEASIBLE);
        }
        bottleneck[0][0] = 0;
        for (int k = 1; k <= workers; k++) {
            NodeSpec node = cluster.nodes().get(k);
            long cap = capacity(node, options);
            for (int i = 0; i <= layers; i++) {
                for (int j = 0; j <= i; j++) {
                    if (bottleneck[k - 1][j] == INFEASIBLE) {
                        continue;
                    }
                    if (memory.workerBytes(first + j, first + i) > cap) {
                        continue;
                    }
                    double t =
                            Math.max(
                                    bottleneck[k - 1][j],
                                    memory.secondsPerToken(
                                            first + j, first + i, node.stageDevice()));
                    int s = stages[k - 1][j] + (i > j ? 1 : 0);
                    if (better(t, s, bottleneck[k][i], stages[k][i], minimizeStages)) {
                        bottleneck[k][i] = t;
                        stages[k][i] = s;
                        choice[k][i] = j;
                    }
                }
            }
        }
        if (bottleneck[workers][layers] == INFEASIBLE) {
            return null;
        }
        int[] cuts = new int[workers + 1];
        int i = layers;
        for (int k = workers; k >= 1; k--) {
            cuts[k] = i;
            i = choice[k][i];
        }
        cuts[0] = 0;
        return new Assignment(cuts);
    }

    private static boolean better(
            double t, int s, double bestT, int bestS, boolean minimizeStages) {
        if (bestT == INFEASIBLE) {
            return true;
        }
        if (minimizeStages && s != bestS) {
            return s < bestS;
        }
        return t < bestT; // strict: ties keep the earliest cut
    }

    // ---- program ----

    private PlanResult build(
            ModelProgram program,
            ClusterSpec cluster,
            PlanOptions options,
            MemoryModel memory,
            Assignment assignment) {
        int workers = cluster.workerCount();
        int first = program.firstLayer();
        int end = program.endLayer();
        List<StagePlan> stages = new ArrayList<>();
        List<String> lines = new ArrayList<>();
        List<String> warnings = new ArrayList<>();

        NodeSpec driver = cluster.nodes().getFirst();
        List<SegmentRange> driverRanges =
                List.of(
                        new SegmentRange(0, first),
                        new SegmentRange(end, program.segments().size()));
        stages.add(
                new StagePlan(
                        0,
                        driver.stageDevice().device(),
                        driverRanges,
                        weights(program, driverRanges),
                        memory.driverBytes(),
                        0));
        lines.add(
                String.format(
                        Locale.ROOT,
                        "rank 0 %-12s driver segments %s + %s  %s",
                        driver.stageDevice().device(),
                        driverRanges.get(0),
                        driverRanges.get(1),
                        mib(memory.driverBytes())));

        double bottleneck = 0;
        for (int w = 0; w < workers; w++) {
            NodeSpec node = cluster.nodes().get(w + 1);
            SegmentRange range = assignment.range(w, first);
            long bytes = memory.workerBytes(range.from(), range.to());
            double seconds = memory.secondsPerToken(range.from(), range.to(), node.stageDevice());
            bottleneck = Math.max(bottleneck, seconds);
            stages.add(
                    new StagePlan(
                            w + 1,
                            node.stageDevice().device(),
                            List.of(range),
                            weights(program, List.of(range)),
                            bytes,
                            seconds));
            long cap = capacity(node, options);
            lines.add(
                    String.format(
                            Locale.ROOT,
                            "rank %d %-12s layers %-10s %s of %s (%.0f%%)%s",
                            w + 1,
                            node.stageDevice().device(),
                            describe(program, range),
                            mib(bytes),
                            mib(cap),
                            cap == 0 ? 0.0 : 100.0 * bytes / cap,
                            range.isEmpty() ? "  pass-through" : ""));
            if (range.isEmpty()) {
                warnings.add("rank " + (w + 1) + " holds no layer and only forwards activations");
            }
        }

        List<ChannelPlan> channels = new ArrayList<>();
        DimBindings max = DimBindings.capacity(options.maxTokens(), options.contextCapacity());
        for (int r = 0; r <= workers; r++) {
            int to = (r + 1) % (workers + 1);
            BufferSpec activation = activationLeaving(program, stages, r);
            long bytes = activation.byteSize(max);
            NodeSpec from = cluster.nodes().get(r);
            NodeSpec dst = cluster.nodes().get(to);
            ChannelKind kind =
                    from.address().host().equals(dst.address().host())
                            ? ChannelKind.LOCAL
                            : ChannelKind.NETWORK;
            channels.add(new ChannelPlan(r, to, activation, bytes, kind));
            double link = linkSeconds(cluster, r, activation, options);
            bottleneck = Math.max(bottleneck, link);
            lines.add(
                    String.format(
                            Locale.ROOT,
                            "link %d -> %d  %s %s  ≤ %s per micro-batch (%s)",
                            r,
                            to,
                            activation.name(),
                            activation.shape(),
                            mib(bytes),
                            kind));
        }
        DistributedProgram unsealed =
                new DistributedProgram(program.model(), options, stages, channels, "");
        DistributedProgram sealed = codec.sealed(unsealed);
        lines.add("program hash " + sealed.hash());
        return new PlanResult.Feasible(sealed, new PlanReport(lines, warnings, bottleneck));
    }

    /** The activation a rank sends: what its last segment writes, or what it received. */
    private static BufferSpec activationLeaving(
            ModelProgram program, List<StagePlan> stages, int rank) {
        if (rank == 0) {
            return program.ringInput();
        }
        for (int r = rank; r >= 1; r--) {
            SegmentRange range = stages.get(r).layers();
            if (!range.isEmpty()) {
                SegmentSpec last = program.segments().get(range.to() - 1);
                return last.buffer(last.output()).orElseThrow();
            }
        }
        return program.ringInput();
    }

    private static double linkSeconds(
            ClusterSpec cluster, int fromRank, BufferSpec activation, PlanOptions options) {
        LinkSpec link = cluster.linkFrom(fromRank).orElse(null);
        if (link == null) {
            return 0;
        }
        long perRow = activation.byteSize(new DimBindings(1, 1, 0, options.contextCapacity()));
        double transfer = link.bytesPerSecond() > 0 ? perRow / link.bytesPerSecond() : 0;
        return link.latencySeconds() + transfer;
    }

    private static List<String> weights(ModelProgram program, List<SegmentRange> ranges) {
        Set<String> names = new LinkedHashSet<>();
        for (SegmentRange r : ranges) {
            for (int i = r.from(); i < r.to(); i++) {
                names.addAll(program.segments().get(i).weightNames());
            }
        }
        return List.copyOf(names);
    }

    private static String describe(ModelProgram program, SegmentRange range) {
        if (range.isEmpty()) {
            return "-";
        }
        String a = program.segments().get(range.from()).name();
        String b = program.segments().get(range.to() - 1).name();
        return range.size() == 1 ? a : a + ".." + b;
    }

    static long capacity(NodeSpec node, PlanOptions options) {
        DeviceSpec d = node.stageDevice();
        return (long) Math.floor(d.usableBytes() * (1.0 - options.safetyMargin()));
    }

    private static long ceilDiv(long a, long b) {
        return (a + b - 1) / b;
    }

    static String mib(long bytes) {
        return String.format(Locale.ROOT, "%.1f MiB", bytes / (1024.0 * 1024.0));
    }

    /** Memory and time of a segment range; prefix sums keep each query O(1) except workspace. */
    static final class MemoryModel {
        private final ModelProgram program;
        private final PlanOptions options;
        private final long[] weightPrefix;
        private final long[] statePrefix;
        private final double[] flopsPrefix;

        MemoryModel(ModelProgram program, PlanOptions options) {
            this.program = program;
            this.options = options;
            int n = program.segments().size();
            weightPrefix = new long[n + 1];
            statePrefix = new long[n + 1];
            flopsPrefix = new double[n + 1];
            for (int i = 0; i < n; i++) {
                SegmentResources r = program.resources().get(i);
                weightPrefix[i + 1] = weightPrefix[i] + r.weightBytes();
                statePrefix[i + 1] = statePrefix[i] + r.stateBytesPerToken();
                flopsPrefix[i + 1] = flopsPrefix[i] + r.flopsPerToken();
            }
        }

        /** Weights + state + workspace of layers [from, to) + receive/send buffers. */
        long workerBytes(int from, int to) {
            long weights = weightPrefix[to] - weightPrefix[from];
            long state =
                    Math.multiplyExact(
                            statePrefix[to] - statePrefix[from],
                            (long) options.contextCapacity() * options.maxSequences());
            long workspace = 0;
            for (int i = from; i < to; i++) {
                workspace =
                        Math.max(
                                workspace,
                                program.resources().get(i).workspaceBytes(options.maxTokens()));
            }
            return weights + state + workspace + workerBufferBytes(from, to);
        }

        /** Receive buffers (queueDepth) for the incoming activation, plus the outgoing one. */
        long workerBufferBytes(int from, int to) {
            DimBindings max = DimBindings.capacity(options.maxTokens(), options.contextCapacity());
            long in = incoming(from).byteSize(max);
            long out = to > from ? outgoing(to - 1).byteSize(max) : 0;
            return Math.multiplyExact(in, options.queueDepth() + 1L) + out;
        }

        long driverBytes() {
            int first = program.firstLayer();
            int end = program.endLayer();
            int n = program.segments().size();
            long weights =
                    (weightPrefix[first] - weightPrefix[0]) + (weightPrefix[n] - weightPrefix[end]);
            long state =
                    (statePrefix[first] + statePrefix[n] - statePrefix[end])
                            * (long) options.contextCapacity()
                            * options.maxSequences();
            DimBindings max = DimBindings.capacity(options.maxTokens(), options.contextCapacity());
            long buffers =
                    program.ringInput().byteSize(max)
                            + program.ringOutput().byteSize(max) * (options.queueDepth() + 1L);
            return weights + state + buffers;
        }

        /** Per-row time on {@code device}: flops if known, else weight bytes over bandwidth. */
        double secondsPerToken(int from, int to, DeviceSpec device) {
            if (from == to) {
                return 0;
            }
            double flops = flopsPrefix[to] - flopsPrefix[from];
            long bytes = weightPrefix[to] - weightPrefix[from];
            if (device.flopsPerSecond() > 0 && flops > 0) {
                return flops / device.flopsPerSecond();
            }
            if (device.memoryBandwidth() > 0) {
                return bytes / device.memoryBandwidth();
            }
            // nothing measured: weight bytes as a unit-less proxy (1 GB/s)
            return bytes / 1e9;
        }

        /** The activation crossing the cut before segment {@code index}. */
        private BufferSpec incoming(int index) {
            if (index <= program.firstLayer()) {
                return program.ringInput();
            }
            return outgoing(index - 1);
        }

        private BufferSpec outgoing(int segment) {
            SegmentSpec s = program.segments().get(segment);
            return s.buffer(s.output()).orElseThrow();
        }
    }
}
