package com.qxotic.jinfer.llm;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.llm.Generator.FinishReason;
import com.qxotic.jinfer.llm.Generator.GenerationListener;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationAudit;
import com.qxotic.jinfer.llm.SpeculativeDecoding.SpeculationResult;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;
import java.util.OptionalInt;
import java.util.Set;
import org.junit.jupiter.api.Test;

final class SpeculativeLoopTest {
    private static final int VOCAB = 16;

    private static final class MockDriver implements SpeculativeLoop.Driver {
        final MemoryView<MemorySegment> initial;
        final MemoryView<MemorySegment> vlogits;
        final int contextCapacity;
        final int[] targetSequence; // target[pos] is the argmax produced when verifying at pos
        final int[] draftTable; // draftTable[prevToken] -> drafted token
        final int rollbackCost; // 1 for recurrent re-ingest, 0 for in-place KV rollback
        int position;
        int prepareCalls;
        int commitCalls;
        int lastCommittedKeep;

        MockDriver(
                MemoryArena<MemorySegment> arena,
                int depth,
                int initialPosition,
                int contextCapacity,
                int initialTarget,
                int[] targetSequence,
                int[] draftTable,
                int rollbackCost) {
            this.initial = Views.allocateF32(arena, VOCAB);
            this.vlogits = Views.allocateF32(arena, (long) depth + 1, VOCAB);
            this.position = initialPosition;
            this.contextCapacity = contextCapacity;
            this.targetSequence = targetSequence;
            this.draftTable = draftTable;
            this.rollbackCost = rollbackCost;
            writeOneHot(initial, 0, initialTarget);
        }

        private static void writeOneHot(MemoryView<MemorySegment> view, int row, int winner) {
            float[] values = new float[VOCAB];
            values[winner] = 10f;
            Views.copyFromArray(view, (long) row * VOCAB, values, 0, VOCAB, "logits");
        }

        @Override
        public int vocabSize() {
            return VOCAB;
        }

        @Override
        public int position() {
            return position;
        }

        @Override
        public int contextCapacity() {
            return contextCapacity;
        }

        @Override
        public MemoryView<MemorySegment> vlogits() {
            return vlogits;
        }

        @Override
        public MemoryView<?> initialLogits() {
            return initial;
        }

        @Override
        public void prepareStep(int basePos, int drafts) {
            prepareCalls++;
        }

        @Override
        public void draft(int[] candidates, int drafts) {
            for (int i = 1; i <= drafts; i++) {
                candidates[i] = draftTable[candidates[i - 1]];
            }
        }

        @Override
        public void verify(int[] candidates, MemoryView<MemorySegment> out) {
            for (int i = 0; i < candidates.length; i++) {
                int step = position + i;
                int nextTok = step < targetSequence.length ? targetSequence[step] : 1;
                writeOneHot(out, i, nextTok);
            }
            position += candidates.length;
        }

        @Override
        public int commit(
                int basePos, int[] candidates, int[] prefix, int accepted, int keep, int drafts) {
            commitCalls++;
            lastCommittedKeep = keep;
            position = basePos + keep;
            if (keep < drafts + 1) {
                assertEquals(keep, prefix.length, "pre-allocated rollback prefix must match keep");
                return rollbackCost;
            }
            return 0;
        }
    }

    @Test
    void acceptRejectAndRollbackExtraForwardsWithExactAudit() {
        MemoryArena<MemorySegment> arena = Arenas.newCrossThreadMemoryArena();
        try {
            // Target emits: initial=2, then pos 0->3, pos 1->4, pos 2->9, pos 3->5
            // Draft predicts: 2->3 (match), 3->7 (mismatch vs 4!), 4->9 (match), 9->5 (match)
            int[] target = {3, 4, 9, 5, 6};
            int[] draft = new int[VOCAB];
            draft[2] = 3;
            draft[3] = 7; // rejected!
            draft[4] = 9;
            draft[9] = 5;
            MockDriver driver = new MockDriver(arena, 2, 0, 16, 2, target, draft, 1);

            List<Integer> auditedEmitted = new ArrayList<>();
            List<Integer> auditedArgmax = new ArrayList<>();
            SpeculationAudit audit =
                    (emitted, argmax) -> {
                        auditedEmitted.add(emitted);
                        auditedArgmax.add(argmax);
                    };

            SpeculationResult res =
                    SpeculativeLoop.run(driver, 4, 0L, Set.of(), 2, Sampler.ARGMAX, null, audit);
            assertEquals(FinishReason.LENGTH, res.finishReason());
            assertArrayEquals(new int[] {2, 3, 4, 9}, res.emitted().toArray());
            assertArrayEquals(new int[] {2, 3, 4, 9}, res.committed().toArray());
            assertEquals(OptionalInt.empty(), res.stopToken());
            // Step 1: drafts=2 ([2,3,7]), accepts 1 (3), rejects 7 -> keep=2, rollback costs +1
            // Step 2: drafts=1 ([4,9]), accepts 1 (9) -> keep=2, no rollback (0 extra)
            assertEquals(3, res.drafted());
            assertEquals(2, res.accepted());
            assertEquals(3, res.forwards()); // 1 verify + 1 rollback + 1 verify
            assertEquals(List.of(2, 3, 4, 9), auditedEmitted);
            assertEquals(List.of(2, 3, 4, 9), auditedArgmax);
            assertEquals(4, driver.position);
        } finally {
            Arenas.close(arena);
        }
    }

    @Test
    void stopTokenTruncatesKeepAndAbortRespectsGeneratorLaw() {
        MemoryArena<MemorySegment> arena = Arenas.newCrossThreadMemoryArena();
        try {
            // Stop token (7) appears as accepted draft[1]; draft[2] (8) must NOT be committed.
            int[] target = {7, 8, 9};
            int[] draft = new int[VOCAB];
            draft[2] = 7;
            draft[7] = 8;
            MockDriver stopDriver = new MockDriver(arena, 2, 0, 16, 2, target, draft, 0);
            List<Integer> ingested = new ArrayList<>();
            List<Integer> seenTokens = new ArrayList<>();
            GenerationListener listener =
                    new GenerationListener() {
                        @Override
                        public void onIngested(int tokenId) {
                            ingested.add(tokenId);
                        }

                        @Override
                        public boolean onToken(int tokenId) {
                            seenTokens.add(tokenId);
                            return true;
                        }
                    };
            SpeculationResult stopped =
                    SpeculativeLoop.run(
                            stopDriver, 5, 0L, Set.of(7), 2, Sampler.ARGMAX, listener, null);
            assertEquals(FinishReason.STOP, stopped.finishReason());
            assertEquals(OptionalInt.of(7), stopped.stopToken());
            assertArrayEquals(new int[] {2}, stopped.emitted().toArray());
            assertArrayEquals(new int[] {2, 7}, stopped.committed().toArray());
            assertEquals(List.of(2, 7), ingested);
            assertEquals(List.of(2, 7), seenTokens);
            assertEquals(2, stopDriver.position);

            // Listener abort on first token returns ABORT and keeps the aborting token as emitted.
            MockDriver abortDriver = new MockDriver(arena, 2, 0, 16, 2, target, draft, 0);
            SpeculationResult aborted =
                    SpeculativeLoop.run(
                            abortDriver,
                            5,
                            0L,
                            Set.of(),
                            2,
                            Sampler.ARGMAX,
                            tokenId -> false,
                            null);
            assertEquals(FinishReason.ABORT, aborted.finishReason());
            assertArrayEquals(new int[] {2}, aborted.emitted().toArray());
            assertTrue(aborted.committed().length() >= 1);
        } finally {
            Arenas.close(arena);
        }
    }

    @Test
    void zeroBudgetExitsImmediatelyAndOutOfRangeSamplerIsRejected() {
        MemoryArena<MemorySegment> arena = Arenas.newCrossThreadMemoryArena();
        try {
            int[] target = {1, 2};
            int[] draft = new int[VOCAB];
            MockDriver driver = new MockDriver(arena, 2, 0, 16, 1, target, draft, 0);
            SpeculationResult zero =
                    SpeculativeLoop.run(driver, 0, 0L, Set.of(), 2, Sampler.ARGMAX, null, null);
            assertEquals(FinishReason.LENGTH, zero.finishReason());
            assertEquals(0, zero.emitted().length());
            assertEquals(0, zero.forwards());
            assertEquals(0, driver.prepareCalls);

            assertThrows(IllegalArgumentException.class, () -> SpeculativeLoop.clampDepth(0, 8));
            assertThrows(IllegalArgumentException.class, () -> SpeculativeLoop.clampDepth(9, 8));
            assertEquals(3, SpeculativeLoop.clampDepth(4, 4));

            Sampler badSampler = logits -> VOCAB; // out of range [0, VOCAB)
            assertThrows(
                    IllegalArgumentException.class,
                    () -> SpeculativeLoop.run(driver, 2, 0L, Set.of(), 2, badSampler, null, null));
        } finally {
            Arenas.close(arena);
        }
    }
}
