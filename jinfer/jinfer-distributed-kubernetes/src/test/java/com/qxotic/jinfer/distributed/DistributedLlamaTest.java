package com.qxotic.jinfer.distributed;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jota.distributed.plan.DistributedProgram;
import com.qxotic.jota.distributed.plan.Objective;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.plan.PlanReport;
import com.qxotic.jota.distributed.plan.StagePlan;
import com.qxotic.jota.distributed.program.BufferSpec;
import com.qxotic.jota.distributed.session.DistributedException;
import com.qxotic.jota.distributed.session.DistributedSession;
import com.qxotic.jota.distributed.session.MicroBatch;
import com.qxotic.jota.distributed.session.RemoteSequence;
import com.qxotic.jota.distributed.session.StageFailedException;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * The distributed model against jinfer's {@code Llama} on the same weights, for any number of
 * workers: same kernels, same batches, so the logits agree to float rounding.
 *
 * <p>Not bit for bit: jinfer's kernels are not reproducible from one call to the next in a JVM
 * ({@code Llama} against itself differs in the last bits while the JIT compiles the Vector API
 * code, and with the buffers' addresses), so no reference computed at another moment can match
 * exactly. The tolerance is far below what a wrong layer, cache row, position or chunk produces.
 */
class DistributedLlamaTest {

    private static final int[] PROMPT = {3, 17, 42, 8, 8, 59, 1, 30, 12, 44, 5};

    private static PlanOptions options(int maxTokens) {
        return new PlanOptions(128, 2, maxTokens, Objective.MIN_BOTTLENECK, 0.1, 2);
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void prefillAndDecodeMatchLlama(int workers) {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(5), false, false, 1);
                InProcessRing ring = new InProcessRing(synthetic, workers, options(16))) {
            assertEquals(workers + 1, ring.driver.program().worldSize());
            compareGeneration(synthetic.reference(), ring.model, PROMPT, 6, PROMPT.length);
        }
    }

    @Test
    void variantsBiasesAndTiedEmbeddingsMatch() {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.variantConfig(4), true, true, 7);
                InProcessRing ring = new InProcessRing(synthetic, 2, options(16))) {
            compareGeneration(synthetic.reference(), ring.model, PROMPT, 6, PROMPT.length);
        }
    }

    @Test
    void chunkedPrefillMatchesLlamaFedTheSameChunks() {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(4), true, false, 3);
                InProcessRing ring = new InProcessRing(synthetic, 2, options(4))) {
            // the ring cuts 11 tokens into 4 + 4 + 3; Llama gets the same chunks
            compareGeneration(synthetic.reference(), ring.model, PROMPT, 4, 4);
        }
    }

    @Test
    void everyOutputOfAScoredBatchMatches() {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(3), false, false, 5);
                InProcessRing ring = new InProcessRing(synthetic, 2, options(16))) {
            Llama reference = synthetic.reference();
            try (Llama.State expected = reference.newState(128, 16);
                    DistributedLlama.State actual = ring.model.newState(128, 16)) {
                int[] tokens = Arrays.copyOf(PROMPT, 9);
                reference.ingest(expected, Batch.score(tokens));
                ring.model.ingest(actual, Batch.score(tokens));
                assertEquals(9, actual.outputCount());
                // any order, repeatedly
                for (int o : new int[] {8, 0, 4, 4, 1}) {
                    assertClose(
                            logits(reference, expected, o), logits(ring.model, actual, o), "" + o);
                }
            }
        }
    }

    @Test
    void rewindAndInterleavedSequencesMatch() {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(4), false, false, 11);
                InProcessRing ring = new InProcessRing(synthetic, 3, options(8))) {
            Llama reference = synthetic.reference();
            try (Llama.State e1 = reference.newState(128, 8);
                    Llama.State e2 = reference.newState(128, 8);
                    DistributedLlama.State a1 = ring.model.newState(128, 8);
                    DistributedLlama.State a2 = ring.model.newState(128, 8)) {
                int[] p1 = Arrays.copyOf(PROMPT, 7);
                int[] p2 = {9, 9, 1, 2};
                reference.ingest(e1, Batch.prefill(p1));
                ring.model.ingest(a1, Batch.prefill(p1));
                reference.ingest(e2, Batch.prefill(p2));
                ring.model.ingest(a2, Batch.prefill(p2));
                assertClose(logits(reference, e1, 0), logits(ring.model, a1, 0), "e1");
                assertClose(logits(reference, e2, 0), logits(ring.model, a2, 0), "e2");

                // prompt-cache style rewind: keep 3 tokens, continue differently
                e1.resumeAt(3);
                a1.resumeAt(3);
                int[] next = {50, 2, 2};
                reference.ingest(e1, Batch.prefill(next));
                ring.model.ingest(a1, Batch.prefill(next));
                assertClose(logits(reference, e1, 0), logits(ring.model, a1, 0), "e1");
                // the other sequence's cache was untouched
                reference.ingest(e2, Batch.step(7));
                ring.model.ingest(a2, Batch.step(7));
                assertClose(logits(reference, e2, 0), logits(ring.model, a2, 0), "e2");
            }
        }
    }

    @Test
    void closingAStateFreesItsRemoteSequence() {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(2), false, false, 2);
                InProcessRing ring = new InProcessRing(synthetic, 1, options(8))) {
            DistributedLlama.State a = ring.model.newState(64, 8);
            DistributedLlama.State b = ring.model.newState(64, 8);
            assertThrows(DistributedException.class, () -> ring.model.newState(64, 8)); // 2 slots
            a.close();
            try (DistributedLlama.State c = ring.model.newState(64, 8)) {
                ring.model.ingest(c, Batch.prefill(new int[] {1, 2, 3}));
                assertEquals(3, c.position());
            }
            b.close();
        }
    }

    @Test
    void closingAStateOnACallersArenaFreesItsRemoteSequence() {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(2), false, false, 2);
                InProcessRing ring = new InProcessRing(synthetic, 1, options(8));
                MemoryArena<MemorySegment> arena = Arenas.newCrossThreadMemoryArena()) {
            for (int i = 0; i < 4; i++) { // 2 slots: a leak fails by the third
                try (DistributedLlama.State s = ring.model.newState(64, 8, arena)) {
                    ring.model.ingest(s, Batch.prefill(new int[] {1, 2, 3}));
                }
            }
            // the caller's arena outlives the states
            assertTrue(arena.isAlive());
        }
    }

    @Test
    void aStateTheConstructorRejectsLeavesNoRemoteSequence() {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(2), false, false, 2);
                InProcessRing ring = new InProcessRing(synthetic, 1, options(8));
                Arena confined = Arena.ofConfined()) {
            MemoryArena<MemorySegment> local = MemoryAllocators.ofArena(confined);
            for (int i = 0; i < 4; i++) { // 2 slots: a leak fails by the third
                assertThrows(
                        IllegalArgumentException.class, () -> ring.model.newState(64, 8, local));
                assertThrows(IllegalArgumentException.class, () -> ring.model.newState(64, 0));
            }
            try (DistributedLlama.State s = ring.model.newState(64, 8)) {
                ring.model.ingest(s, Batch.prefill(new int[] {1, 2, 3}));
            }
        }
    }

    @Test
    void anIngestFailingInFlightBreaksItsStateAndFreesItsSequence() {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(2), false, false, 2);
                InProcessRing ring = new InProcessRing(synthetic, 1, options(8))) {
            // the first receive fails as an interrupted wait does, its result still on the way
            DistributedLlama model =
                    new DistributedLlama(
                            synthetic.config,
                            null,
                            synthetic.driverWeights(),
                            new FirstReceiveFails(ring.driver));
            DistributedLlama.State s = model.newState(64, 8);
            assertThrows(
                    DistributedException.class,
                    () -> model.ingest(s, Batch.prefill(new int[] {1, 2, 3})));
            // the late result must not be read as the next batch's
            IllegalStateException lost =
                    assertThrows(
                            IllegalStateException.class,
                            () -> model.ingest(s, Batch.prefill(new int[] {4, 5})));
            assertTrue(lost.getMessage().contains("context is lost"), lost.getMessage());
            // its slot is free again (2 slots)
            try (DistributedLlama.State a = model.newState(64, 8);
                    DistributedLlama.State b = model.newState(64, 8)) {
                model.ingest(a, Batch.prefill(new int[] {1, 2, 3}));
                assertEquals(3, a.position());
            }
            s.close();
        }
    }

    /** A session whose sequences fail their first receive, leaving the result in flight. */
    private record FirstReceiveFails(DistributedSession session, AtomicBoolean failed)
            implements DistributedSession {
        FirstReceiveFails(DistributedSession session) {
            this(session, new AtomicBoolean());
        }

        @Override
        public DistributedProgram program() {
            return session.program();
        }

        @Override
        public PlanReport report() {
            return session.report();
        }

        @Override
        public BufferSpec inputActivation() {
            return session.inputActivation();
        }

        @Override
        public BufferSpec outputActivation() {
            return session.outputActivation();
        }

        @Override
        public boolean isHealthy() {
            return session.isHealthy();
        }

        @Override
        public void close() {}

        @Override
        public RemoteSequence open() {
            RemoteSequence s = session.open();
            return new RemoteSequence() {
                @Override
                public long id() {
                    return s.id();
                }

                @Override
                public int contextCapacity() {
                    return s.contextCapacity();
                }

                @Override
                public void submit(MemoryView<?> input, MicroBatch batch) {
                    s.submit(input, batch);
                }

                @Override
                public MicroBatch receive(MemoryView<?> output) {
                    if (failed.compareAndSet(false, true)) {
                        throw new DistributedException("interrupted while waiting for a result");
                    }
                    return s.receive(output);
                }

                @Override
                public int inFlight() {
                    return s.inFlight();
                }

                @Override
                public void close() {
                    s.close();
                }
            };
        }
    }

    @Test
    void rejectsWhatLlamaRejectsAndContextBeyondThePlan() {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(2), false, false, 2);
                InProcessRing ring = new InProcessRing(synthetic, 1, options(8))) {
            // the checkpoint allows 256, the workers hold 128: jinfer sizes states from this
            assertEquals(256, synthetic.config.maxContextLength());
            assertEquals(128, ring.model.configuration().maxContextLength());
            IllegalArgumentException beyond =
                    assertThrows(IllegalArgumentException.class, () -> ring.model.newState(129, 8));
            assertTrue(beyond.getMessage().contains("planned for"), beyond.getMessage());
            try (DistributedLlama.State s = ring.model.newState(16, 4)) {
                assertThrows(
                        IllegalArgumentException.class,
                        () -> ring.model.ingest(s, Batch.prefill(new int[] {1, 2, 3, 4, 5})));
                assertThrows(
                        IllegalArgumentException.class, () -> ring.model.ingest(s, Batch.step(61)));
                assertThrows(IllegalArgumentException.class, () -> ring.model.logits(s, 0));
                assertEquals(0, s.position());
            }
        }
    }

    /**
     * Failure semantics: the call that meets a lost stage fails with a {@link StageFailedException}
     * naming a rank; every later call fails fast with the same cause; no new state opens; closing a
     * state stays safe.
     */
    @Test
    void aLostWorkerFailsTheModelFastAndForGood() {
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(4), false, false, 4);
                InProcessRing ring = new InProcessRing(synthetic, 2, options(8))) {
            DistributedLlama.State s = ring.model.newState(64, 16);
            ring.model.ingest(s, Batch.prefill(PROMPT));
            ring.killWorker(2);
            StageFailedException first =
                    assertThrows(
                            StageFailedException.class,
                            () -> ring.model.ingest(s, Batch.step(PROMPT[0])));
            assertTrue(first.rank() >= 1, "rank " + first.rank());
            long t0 = System.nanoTime();
            StageFailedException again =
                    assertThrows(
                            StageFailedException.class,
                            () -> ring.model.ingest(s, Batch.step(PROMPT[1])));
            assertTrue((System.nanoTime() - t0) < 1_000_000_000L, "must fail fast");
            assertEquals(first.getMessage(), again.getMessage());
            assertThrows(StageFailedException.class, () -> ring.model.newState(64, 8));
            assertFalse(ring.model.session().isHealthy());
            s.close(); // safe on a failed ring
        }
    }

    @Test
    void workersOwnOnlyTheirLayersAndStopOnShutdown() {
        try (SyntheticLlama synthetic =
                new SyntheticLlama(SyntheticLlama.config(6), false, false, 4)) {
            InProcessRing ring = new InProcessRing(synthetic, 3, options(8));
            List<StagePlan> stages = ring.driver.program().stages();
            int layers = 0;
            for (StagePlan stage : stages.subList(1, stages.size())) {
                for (String w : stage.ownedWeights()) {
                    assertTrue(w.startsWith("blk."), w);
                }
                layers += stage.layers().to() - stage.layers().from();
            }
            assertEquals(6, layers);
            ring.close();
            assertNull(ring.awaitWorkers());
        }
    }

    /**
     * Prefill {@code prompt} (fed to Llama in chunks of {@code chunk}), then {@code steps} greedy
     * decode steps; every logits vector must be identical.
     */
    private static void compareGeneration(
            Llama reference, DistributedLlama model, int[] prompt, int steps, int chunk) {
        try (Llama.State expected = reference.newState(128, 16);
                DistributedLlama.State actual = model.newState(128, 16)) {
            for (int off = 0; off < prompt.length; off += chunk) {
                reference.ingest(
                        expected,
                        Batch.prefill(
                                Arrays.copyOfRange(
                                        prompt, off, Math.min(prompt.length, off + chunk))));
            }
            model.ingest(actual, Batch.prefill(prompt));
            assertEquals(expected.position(), actual.position());
            for (int step = 0; step <= steps; step++) {
                float[] e = logits(reference, expected, 0);
                float[] a = logits(model, actual, 0);
                assertClose(e, a, "step " + step);
                int next = argmax(e);
                reference.ingest(expected, Batch.step(next));
                model.ingest(actual, Batch.step(next));
            }
        }
    }

    private static <S extends ContextState> float[] logits(
            LanguageModel<?, ?, S> model, S state, int output) {
        return Views.toFloatArray(
                Views.castToSegmentBacked(model.logits(state, output), "logits"), "logits");
    }

    /** Agreement to float rounding: 1e-4 of the logits' range (wrong math is off by far more). */
    static void assertClose(float[] expected, float[] actual, String what) {
        assertEquals(expected.length, actual.length, what);
        float scale = 1f;
        for (float v : expected) {
            scale = Math.max(scale, Math.abs(v));
        }
        float worst = 0;
        for (int i = 0; i < expected.length; i++) {
            worst = Math.max(worst, Math.abs(expected[i] - actual[i]));
        }
        assertTrue(worst <= 1e-4f * scale, what + ": logits differ by " + worst);
    }

    private static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }
}
