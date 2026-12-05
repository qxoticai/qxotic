package com.qxotic.jota.distributed.inprocess;

import static com.qxotic.jota.distributed.toy.RingHarness.GIB;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.distributed.plan.Objective;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.plan.StagePlan;
import com.qxotic.jota.distributed.program.StepContext;
import com.qxotic.jota.distributed.program.StepKernel;
import com.qxotic.jota.distributed.session.DistributedException;
import com.qxotic.jota.distributed.session.MicroBatch;
import com.qxotic.jota.distributed.session.RemoteSequence;
import com.qxotic.jota.distributed.session.StageFailedException;
import com.qxotic.jota.distributed.toy.RingHarness;
import com.qxotic.jota.distributed.toy.ToyModel;
import com.qxotic.jota.distributed.transport.TransportOptions;
import com.qxotic.jota.memory.MemoryView;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.UUID;
import java.util.function.IntFunction;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class RingInProcessTest {

    private static final int CONTEXT = 32;
    private static final int DIM = 8;

    /**
     * Prompt of 10 tokens in chunks 4 + 4 + 2 (only the last returns a row), then 3 decode steps.
     */
    private static final List<MicroBatch> SCRIPT =
            List.of(
                    new MicroBatch(0, 4, 0),
                    new MicroBatch(4, 4, 0),
                    new MicroBatch(8, 2, 1),
                    new MicroBatch(10, 1, 1),
                    new MicroBatch(11, 1, 1),
                    new MicroBatch(12, 1, 1));

    private static RingHarness ring(ToyModel model, long[] memories, PlanOptions options) {
        return ring(model, memories, options, RingHarness.sameModel(model));
    }

    private static RingHarness ring(
            ToyModel model,
            long[] memories,
            PlanOptions options,
            IntFunction<RingHarness.WorkerSetup> setups) {
        InProcessNetwork network = InProcessNetwork.named(UUID.randomUUID().toString());
        TransportOptions t = TransportOptions.defaults().withConnectTimeout(Duration.ofSeconds(10));
        return RingHarness.start(
                model,
                memories,
                options,
                (id, rank) -> network.open(id, t),
                RingHarness.logicalPeers(memories.length),
                setups);
    }

    private static long[] uniform(int workers) {
        long[] m = new long[workers + 1];
        Arrays.fill(m, GIB);
        return m;
    }

    private static List<float[]> runScript(RemoteSequence s, long seed, int dim) {
        List<float[]> outputs = new ArrayList<>();
        for (MicroBatch b : SCRIPT) {
            MemoryView<?> out = ToyModel.rows(b.outputs(), dim);
            s.forward(ToyModel.inputRows(seed, b.startPos(), b.tokens(), dim), b, out);
            outputs.add(ToyModel.floats(out));
        }
        return outputs;
    }

    private static List<float[]> reference(ToyModel model, long seed) {
        ToyModel.Reference ref = model.new Reference(CONTEXT);
        List<float[]> outputs = new ArrayList<>();
        for (MicroBatch b : SCRIPT) {
            outputs.add(ref.forward(seed, b.startPos(), b.tokens(), b.outputs()));
        }
        return outputs;
    }

    private static void assertSame(List<float[]> expected, List<float[]> actual) {
        assertEquals(expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++) {
            assertArrayEquals(expected.get(i), actual.get(i), 0f, "micro-batch " + i);
        }
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void anySplitGivesTheReferenceBitForBit(int workers) {
        ToyModel model = new ToyModel(6, DIM);
        try (RingHarness ring = ring(model, uniform(workers), PlanOptions.defaults(CONTEXT, 4))) {
            assertEquals(workers + 1, ring.driver().program().worldSize());
            try (RemoteSequence s = ring.driver().open()) {
                assertSame(reference(model, 7), runScript(s, 7, DIM));
            }
        }
    }

    @Test
    void layersAreSpreadOverWorkers() {
        ToyModel model = new ToyModel(6, DIM);
        try (RingHarness ring = ring(model, uniform(3), PlanOptions.defaults(CONTEXT, 4))) {
            List<StagePlan> stages = ring.driver().program().stages();
            for (int r = 1; r <= 3; r++) {
                assertFalse(stages.get(r).isPassThrough(), "rank " + r + " should hold layers");
            }
            assertTrue(ring.driver().report().toString().contains("program hash"));
        }
        // workers stop cleanly after the driver's shutdown
    }

    @Test
    void chunksSubmittedAheadArePipelined() {
        ToyModel model = new ToyModel(6, DIM);
        try (RingHarness ring = ring(model, uniform(3), PlanOptions.defaults(CONTEXT, 4))) {
            try (RemoteSequence s = ring.driver().open()) {
                for (MicroBatch b : SCRIPT.subList(0, 3)) {
                    s.submit(ToyModel.inputRows(3, b.startPos(), b.tokens(), DIM), b);
                }
                assertEquals(3, s.inFlight());
                List<float[]> outputs = new ArrayList<>();
                for (MicroBatch b : SCRIPT.subList(0, 3)) {
                    MemoryView<?> out = ToyModel.rows(b.outputs(), DIM);
                    assertEquals(b, s.receive(out));
                    outputs.add(ToyModel.floats(out));
                }
                assertSame(reference(model, 3).subList(0, 3), outputs);
            }
        }
    }

    @Test
    void sequencesKeepTheirOwnState() {
        ToyModel model = new ToyModel(4, DIM);
        PlanOptions options = PlanOptions.defaults(CONTEXT, 4).withMaxSequences(2);
        try (RingHarness ring = ring(model, uniform(2), options)) {
            try (RemoteSequence a = ring.driver().open();
                    RemoteSequence b = ring.driver().open()) {
                List<float[]> outA = new ArrayList<>();
                List<float[]> outB = new ArrayList<>();
                for (MicroBatch mb : SCRIPT) {
                    a.submit(ToyModel.inputRows(1, mb.startPos(), mb.tokens(), DIM), mb);
                    b.submit(ToyModel.inputRows(2, mb.startPos(), mb.tokens(), DIM), mb);
                    MemoryView<?> ya = ToyModel.rows(mb.outputs(), DIM);
                    MemoryView<?> yb = ToyModel.rows(mb.outputs(), DIM);
                    b.receive(yb);
                    a.receive(ya);
                    outA.add(ToyModel.floats(ya));
                    outB.add(ToyModel.floats(yb));
                }
                assertSame(reference(model, 1), outA);
                assertSame(reference(model, 2), outB);
            }
        }
    }

    @Test
    void sequenceSlotsAreLimited() {
        ToyModel model = new ToyModel(2, DIM);
        try (RingHarness ring = ring(model, uniform(1), PlanOptions.defaults(CONTEXT, 4))) {
            RemoteSequence first = ring.driver().open();
            assertThrows(DistributedException.class, () -> ring.driver().open());
            first.close();
            try (RemoteSequence again = ring.driver().open()) {
                assertSame(reference(model, 5), runScript(again, 5, DIM));
            }
        }
    }

    @Test
    void passThroughWorkersForwardActivations() {
        ToyModel model = new ToyModel(4, DIM);
        PlanOptions options = PlanOptions.defaults(CONTEXT, 4).withObjective(Objective.MIN_STAGES);
        try (RingHarness ring = ring(model, uniform(3), options)) {
            long used =
                    ring.driver().program().stages().stream()
                            .skip(1)
                            .filter(s -> !s.isPassThrough())
                            .count();
            assertEquals(1, used);
            try (RemoteSequence s = ring.driver().open()) {
                assertSame(reference(model, 9), runScript(s, 9, DIM));
            }
        }
    }

    @Test
    void aFailingStageFailsTheSessionWithItsRank() {
        ToyModel model = new ToyModel(4, DIM);
        StepKernel boom =
                new StepKernel() {
                    @Override
                    public String name() {
                        return ToyModel.LAYER_KERNEL;
                    }

                    @Override
                    public void run(StepContext c) {
                        if (c.bindings().startPos() >= 8) {
                            throw new IllegalStateException("kernel exploded");
                        }
                    }
                };
        IntFunction<RingHarness.WorkerSetup> setups =
                rank ->
                        new RingHarness.WorkerSetup(
                                model.program(),
                                model.weights(),
                                rank == 2 ? model.kernels().register(boom) : model.kernels());
        RingHarness ring = ring(model, uniform(2), PlanOptions.defaults(CONTEXT, 4), setups);
        try (ring) {
            RemoteSequence s = ring.driver().open();
            s.forward(
                    ToyModel.inputRows(1, 0, 4, DIM),
                    new MicroBatch(0, 4, 0),
                    ToyModel.rows(0, DIM));
            StageFailedException e =
                    assertThrows(
                            StageFailedException.class,
                            () ->
                                    s.forward(
                                            ToyModel.inputRows(1, 8, 2, DIM),
                                            new MicroBatch(8, 2, 1),
                                            ToyModel.rows(1, DIM)));
            assertEquals(2, e.rank());
            assertTrue(e.getMessage().contains("kernel exploded"), e.getMessage());
            assertFalse(ring.driver().isHealthy());
            assertThrows(StageFailedException.class, () -> ring.driver().open());
        }
        Throwable worker = ring.awaitWorkers();
        assertInstanceOf(StageFailedException.class, worker);
    }

    @Test
    void anInfeasiblePlanStopsTheWorkersCleanly() {
        ToyModel model = new ToyModel(4, DIM);
        long[] memories = {GIB, 1024, 1024};
        InProcessNetwork network = InProcessNetwork.named(UUID.randomUUID().toString());
        TransportOptions t = TransportOptions.defaults().withConnectTimeout(Duration.ofSeconds(10));
        RingHarness[] holder = new RingHarness[1];
        DistributedException e =
                assertThrows(
                        DistributedException.class,
                        () ->
                                holder[0] =
                                        RingHarness.start(
                                                model,
                                                memories,
                                                PlanOptions.defaults(CONTEXT, 4),
                                                (id, rank) -> network.open(id, t),
                                                RingHarness.logicalPeers(3),
                                                RingHarness.sameModel(model)));
        assertTrue(e.getMessage().contains("no plan fits"), e.getMessage());
        assertNull(holder[0]);
    }

    @Test
    void aWorkerWithAnotherModelIsRejected() {
        ToyModel model = new ToyModel(4, DIM);
        ToyModel other = new ToyModel(4, DIM, "toy-v2");
        IntFunction<RingHarness.WorkerSetup> setups =
                rank ->
                        rank == 1
                                ? new RingHarness.WorkerSetup(
                                        other.program(), other.weights(), other.kernels())
                                : RingHarness.sameModel(model).apply(rank);
        StageFailedException e =
                assertThrows(
                        StageFailedException.class,
                        () -> ring(model, uniform(2), PlanOptions.defaults(CONTEXT, 4), setups));
        assertEquals(1, e.rank());
        assertTrue(e.getMessage().contains("plan is for model"), e.getMessage());
    }

    @Test
    void submitChecksShapesAndCapacity() {
        ToyModel model = new ToyModel(2, DIM);
        try (RingHarness ring = ring(model, uniform(1), PlanOptions.defaults(CONTEXT, 4))) {
            try (RemoteSequence s = ring.driver().open()) {
                assertThrows(
                        IllegalArgumentException.class,
                        () -> s.submit(ToyModel.inputRows(1, 0, 3, DIM), new MicroBatch(0, 2, 0)));
                assertThrows(
                        IllegalArgumentException.class,
                        () -> s.submit(ToyModel.inputRows(1, 0, 8, DIM), new MicroBatch(0, 8, 1)));
                assertThrows(
                        IllegalArgumentException.class,
                        () ->
                                s.submit(
                                        ToyModel.inputRows(1, 30, 4, DIM),
                                        new MicroBatch(30, 4, 1)));
                assertEquals(0, s.inFlight());
            }
        }
    }
}
