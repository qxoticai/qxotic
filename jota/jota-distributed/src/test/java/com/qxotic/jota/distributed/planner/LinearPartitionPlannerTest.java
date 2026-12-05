package com.qxotic.jota.distributed.planner;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.distributed.cluster.ClusterSpec;
import com.qxotic.jota.distributed.cluster.NodeSpec;
import com.qxotic.jota.distributed.plan.DistributedProgram;
import com.qxotic.jota.distributed.plan.Objective;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.plan.PlanResult;
import com.qxotic.jota.distributed.plan.SegmentRange;
import com.qxotic.jota.distributed.program.ModelProgram;
import com.qxotic.jota.distributed.toy.RingHarness;
import com.qxotic.jota.distributed.toy.ToyModel;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class LinearPartitionPlannerTest {

    private static final long MIB = 1L << 20;

    // ToyModel(layers, 1024): weights 4 KiB per layer, state 4 KiB per context row per layer.
    private final ToyModel model = new ToyModel(8, 1024);
    private final ModelProgram program = model.program();
    private final PlanOptions options =
            new PlanOptions(256, 1, 16, Objective.MIN_BOTTLENECK, 0.0, 2);

    private static ClusterSpec cluster(long... memories) {
        List<NodeSpec> nodes = new ArrayList<>();
        var peers = RingHarness.logicalPeers(memories.length);
        for (int i = 0; i < memories.length; i++) {
            nodes.add(RingHarness.node(i, peers.get(i), memories[i]));
        }
        return new ClusterSpec(nodes, List.of());
    }

    private static List<Integer> layerCounts(DistributedProgram p) {
        List<Integer> counts = new ArrayList<>();
        for (int r = 1; r < p.worldSize(); r++) {
            counts.add(p.stage(r).layers().size());
        }
        return counts;
    }

    private DistributedProgram plan(ClusterSpec cluster, PlanOptions o) {
        PlanResult r = new LinearPartitionPlanner().plan(program, cluster, o);
        return assertInstanceOf(PlanResult.Feasible.class, r, r.toString()).program();
    }

    @Test
    void equalWorkersGetEqualShares() {
        // 8 weighted layers + a weightless tail over 3 workers: at most 3 weighted layers each
        DistributedProgram p = plan(cluster(64 * MIB, 64 * MIB, 64 * MIB, 64 * MIB), options);
        assertEquals(9, layerCounts(p).stream().mapToInt(Integer::intValue).sum());
        for (int r = 1; r <= 3; r++) {
            assertTrue(p.stage(r).ownedWeights().size() <= 3, "rank " + r + ": " + layerCounts(p));
        }
        assertEquals(new SegmentRange(0, 1), p.stage(0).ranges().get(0));
        assertEquals(new SegmentRange(10, 11), p.stage(0).ranges().get(1));
        assertEquals("w.0", p.stage(1).ownedWeights().getFirst());
    }

    @Test
    void smallMemoryTakesFewerLayers() {
        // one layer ≈ 4 KiB weights + 1 MiB KV (256 rows · 1024 · 4 B) + buffers
        DistributedProgram p = plan(cluster(64 * MIB, (long) (2.6 * MIB), 64 * MIB), options);
        List<Integer> counts = layerCounts(p);
        assertEquals(9, counts.get(0) + counts.get(1));
        assertTrue(counts.get(0) <= 2, "small worker got " + counts);
    }

    @Test
    void infeasibleReportsWhyAndHowManyWorkers() {
        PlanResult r =
                new LinearPartitionPlanner()
                        .plan(program, cluster(64 * MIB, 3 * MIB, 3 * MIB), options);
        PlanResult.Infeasible i = assertInstanceOf(PlanResult.Infeasible.class, r);
        assertTrue(i.missingBytes() > 0);
        assertTrue(i.minimumWorkers() >= 3, "minimumWorkers=" + i.minimumWorkers());
        assertTrue(String.join(" ", i.reasons()).contains("in total"), i.reasons().toString());
    }

    @Test
    void aSegmentLargerThanAnyWorkerIsNamed() {
        PlanResult r =
                new LinearPartitionPlanner()
                        .plan(program, cluster(64 * MIB, 512 * 1024, 512 * 1024), options);
        PlanResult.Infeasible i = assertInstanceOf(PlanResult.Infeasible.class, r);
        assertTrue(i.reasons().getFirst().contains("layer.0 alone needs"), i.reasons().toString());
    }

    @Test
    void minStagesUsesTheFewestWorkers() {
        DistributedProgram p =
                plan(
                        cluster(64 * MIB, 64 * MIB, 64 * MIB, 64 * MIB),
                        options.withObjective(Objective.MIN_STAGES));
        List<Integer> counts = layerCounts(p);
        assertEquals(1, counts.stream().filter(c -> c > 0).count(), counts.toString());
        assertTrue(counts.contains(9), counts.toString());
    }

    @Test
    void fitOnlyFillsInRankOrder() {
        DistributedProgram p =
                plan(
                        cluster(64 * MIB, (long) (4.5 * MIB), 64 * MIB),
                        options.withObjective(Objective.FIT_ONLY));
        List<Integer> counts = layerCounts(p);
        assertTrue(counts.get(0) >= 3, counts.toString());
        assertEquals(9, counts.get(0) + counts.get(1));
    }

    @Test
    void longerContextNeedsMoreMemoryPerLayer() {
        ClusterSpec c = cluster(64 * MIB, 6 * MIB, 6 * MIB, 6 * MIB);
        assertInstanceOf(
                PlanResult.Feasible.class, new LinearPartitionPlanner().plan(program, c, options));
        PlanOptions longContext = new PlanOptions(1024, 1, 16, Objective.MIN_BOTTLENECK, 0.0, 2);
        assertInstanceOf(
                PlanResult.Infeasible.class,
                new LinearPartitionPlanner().plan(program, c, longContext));
    }

    @Test
    void sameInputsSameHash() {
        ClusterSpec c = cluster(64 * MIB, 64 * MIB, 64 * MIB);
        String a = plan(c, options).hash();
        String b = plan(c, options).hash();
        assertEquals(a, b);
        assertEquals(64, a.length());
        String other = plan(cluster(64 * MIB, 64 * MIB, (long) (2.6 * MIB)), options).hash();
        assertTrue(!a.equals(other));
    }

    @Test
    void channelsCarryTheBoundaryActivations() {
        DistributedProgram p = plan(cluster(64 * MIB, 64 * MIB, 64 * MIB), options);
        assertEquals("h", p.channels().get(0).activation().name());
        assertEquals("h", p.channels().get(1).activation().name());
        assertEquals("y", p.channels().get(2).activation().name());
        assertEquals(16L * 1024 * 4, p.channels().get(0).maxBytes());
    }
}
