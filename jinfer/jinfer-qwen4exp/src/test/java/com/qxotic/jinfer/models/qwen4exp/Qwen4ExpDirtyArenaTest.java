package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.testkit.TestModels;
import com.qxotic.jota.Device;
import com.qxotic.jota.memory.Memory;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryArena;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * A state reads nothing it has not written: {@code newState(ctx, batch, arena)} does not promise
 * zero-filled memory, so on an arena that hands out NaNs every logit must still be a number, over a
 * prefill, single-token steps across a pool boundary, and a second batch.
 */
@Tag("integration")
final class Qwen4ExpDirtyArenaTest {

    /** Hands out memory pre-filled with 0xFF (NaN as floats), like a recycled malloc arena. */
    private record DirtyArena(MemoryArena<MemorySegment> inner)
            implements MemoryArena<MemorySegment> {
        @Override
        public Memory<MemorySegment> allocateMemory(long byteSize, long byteAlignment) {
            Memory<MemorySegment> memory = inner.allocateMemory(byteSize, byteAlignment);
            memory.base().fill((byte) 0xFF);
            return memory;
        }

        @Override
        public Device device() {
            return inner.device();
        }

        @Override
        public long memoryGranularity() {
            return inner.memoryGranularity();
        }

        @Override
        public boolean isAlive() {
            return inner.isAlive();
        }

        @Override
        public void close() {
            inner.close();
        }
    }

    @Test
    void noLogitDependsOnWhatTheArenaHandedOut() throws Exception {
        int[] tokens = Oracle.ints(Oracle.dir("Q8_0/short").resolve("tokens.i32"));
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model =
                    Qwen4Exp.loadModel(
                            TestModels.require(Qwen4ExpTextParityTest.model("Q8_0")), arena);
            int vocab = model.configuration().vocabularySize();
            Qwen4Exp.State state =
                    model.newState(64, 32, new DirtyArena(MemoryAllocators.ofArena(arena)));
            int at = 0;
            for (int rows : new int[] {18, 1, 1, 1, 1, 1, 15}) {
                model.ingest(state, Batch.score(Arrays.copyOfRange(tokens, at, at + rows)));
                at += rows;
                for (int row = 0; row < rows; row++) {
                    float[] logits = new float[vocab];
                    Views.copyToArray(
                            Views.castToSegmentBacked(model.logits(state, row), "logits"),
                            0,
                            logits,
                            0,
                            vocab,
                            "logits");
                    for (float logit : logits)
                        assertTrue(
                                Float.isFinite(logit), "a logit at position " + (at - rows + row));
                }
            }
        }
    }
}
