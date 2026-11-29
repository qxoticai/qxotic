package com.qxotic.jinfer.models.gemma4;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.jinfer.Views;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import org.junit.jupiter.api.Test;

final class Gemma4CheckpointCodecTest {

    @Test
    void restoresAMixedRingAndDenseChainByteExactly() {
        Gemma4.Configuration config = config();
        Gemma4CheckpointCodec codec = new Gemma4CheckpointCodec(config);
        assertEquals(0, codec.byteSize(0), "rows alone resume, no residue");
        assertEquals(48, codec.byteSize(2));
        assertEquals(96, codec.byteSize(4));

        try (Arena arena = Arena.ofShared()) {
            MemorySegment first = patterned(arena, codec.byteSize(2), 11);
            MemorySegment second = patterned(arena, codec.byteSize(2), 71);
            MemorySegment actual = arena.allocate(codec.byteSize(4), 64);
            MemorySegment expected = arena.allocate(codec.byteSize(4), 64);
            Gemma4.State state =
                    new Gemma4.State(config, 8, 4, MemoryAllocators.ofArena(arena), false);

            // spans stay within W=4, so no ring slot aliases: every row lands on its own slot
            codec.restore(state, 0, 2, first);
            codec.restore(state, 2, 4, second);
            state.resumeAt(4);
            codec.capture(state, 0, 4, actual);

            // layer 0 is SWA (ring, kvDim 2 -> 4B rows), layer 1 full (kvDim 4 -> 8B rows);
            // each chunk is L0 K,V then L1 K,V; the shared tail layer owns no KV
            MemorySegment.copy(first, 0, expected, 0, 8); // L0 K[0,2)
            MemorySegment.copy(second, 0, expected, 8, 8); // L0 K[2,4)
            MemorySegment.copy(first, 8, expected, 16, 8); // L0 V[0,2)
            MemorySegment.copy(second, 8, expected, 24, 8); // L0 V[2,4)
            MemorySegment.copy(first, 16, expected, 32, 16); // L1 K[0,2)
            MemorySegment.copy(second, 16, expected, 48, 16); // L1 K[2,4)
            MemorySegment.copy(first, 32, expected, 64, 16); // L1 V[0,2)
            MemorySegment.copy(second, 32, expected, 80, 16); // L1 V[2,4)
            assertEquals(-1, expected.mismatch(actual));
        }
    }

    @Test
    void rejectsInvalidSpansSizesAndSaveEndpoints() {
        Gemma4CheckpointCodec codec = new Gemma4CheckpointCodec(config());
        try (Arena arena = Arena.ofShared()) {
            Gemma4.State state =
                    new Gemma4.State(config(), 8, 4, MemoryAllocators.ofArena(arena), false);
            MemorySegment block = arena.allocate(codec.byteSize(2), 64);
            assertThrows(IllegalArgumentException.class, () -> codec.restore(state, -1, 1, block));
            assertThrows(IllegalArgumentException.class, () -> codec.restore(state, 0, 9, block));
            assertThrows(
                    IllegalArgumentException.class,
                    () -> codec.restore(state, 0, 2, block.asSlice(1)));
            assertThrows(IllegalStateException.class, () -> codec.capture(state, 0, 2, block));
        }
    }

    @Test
    @SuppressWarnings("unchecked")
    void speculativeRollbackRestoresOverwrittenSwaRingSlotsPastWindow() {
        Gemma4.Configuration config = config(); // layer 0 is SWA with slidingWindow=4, kvDim=2
        try (Arena arena = Arena.ofShared()) {
            var alloc = MemoryAllocators.ofArena(arena);
            Gemma4.State state = new Gemma4.State(config, 16, 4, alloc, false);
            long rowBytes = (long) config.kvDim(0) * Short.BYTES;
            // Seed live past SWA ring slots 0..3 (representing positions 0..3)
            MemorySegment origK = patterned(arena, 4 * rowBytes, 13);
            MemorySegment origV = patterned(arena, 4 * rowBytes, 97);
            MemorySegment.copy(
                    origK,
                    0,
                    state.keyCache[0].memory().base(),
                    state.keyCache[0].byteOffset(),
                    4 * rowBytes);
            MemorySegment.copy(
                    origV,
                    0,
                    state.valueCache[0].memory().base(),
                    state.valueCache[0].byteOffset(),
                    4 * rowBytes);

            // Simulate verify at basePos=4 with drafts=2 (count=3 -> overwrites ring slots 0, 1, 2)
            MemoryView<MemorySegment>[] saveK = new MemoryView[config.ownKvLayers()];
            MemoryView<MemorySegment>[] saveV = new MemoryView[config.ownKvLayers()];
            saveK[0] = Views.allocateF16(alloc, 3, config.kvDim(0));
            saveV[0] = Views.allocateF16(alloc, 3, config.kvDim(0));
            Gemma4Speculative.saveSwaSlots(config, state, saveK, saveV, 4, 3);

            // Clobber slots 0, 1, 2 as verify ingest would
            MemorySegment dirty = arena.allocate(3 * rowBytes, 64);
            dirty.fill((byte) 0x5A);
            MemorySegment.copy(
                    dirty,
                    0,
                    state.keyCache[0].memory().base(),
                    state.keyCache[0].byteOffset(),
                    3 * rowBytes);
            MemorySegment.copy(
                    dirty,
                    0,
                    state.valueCache[0].memory().base(),
                    state.valueCache[0].byteOffset(),
                    3 * rowBytes);

            // Keep only cand[0] (keep=1); slots 1 and 2 must be restored, slot 0 stays accepted
            Gemma4Speculative.restoreSwaSlots(config, state, saveK, saveV, 4, 1, 3);

            MemorySegment kBase = state.keyCache[0].memory().base();
            MemorySegment vBase = state.valueCache[0].memory().base();
            long kOff = state.keyCache[0].byteOffset(), vOff = state.valueCache[0].byteOffset();
            assertEquals(-1, dirty.asSlice(0, rowBytes).mismatch(kBase.asSlice(kOff, rowBytes)));
            assertEquals(
                    -1,
                    origK.asSlice(rowBytes, 3 * rowBytes)
                            .mismatch(kBase.asSlice(kOff + rowBytes, 3 * rowBytes)));
            assertEquals(
                    -1,
                    origV.asSlice(rowBytes, 3 * rowBytes)
                            .mismatch(vBase.asSlice(vOff + rowBytes, 3 * rowBytes)));
        }
    }

    private static MemorySegment patterned(Arena arena, long bytes, int seed) {
        MemorySegment blob = arena.allocate(bytes, 64);
        for (long i = 0; i < bytes; i++) blob.set(ValueLayout.JAVA_BYTE, i, (byte) (seed + i));
        return blob;
    }

    private static Gemma4.Configuration config() {
        return new Gemma4.Configuration(
                4, // embeddingLength
                new int[] {8, 8, 8}, // feedForwardLength
                3, // numberOfLayers (2 own-KV + 1 shared tail)
                2, // numberOfHeads
                new int[] {1, 2, 2}, // numberOfKeyValueHeadsPerLayer
                8, // vocabularySize
                16, // maxContextLength
                1e-5f, // rmsNormEps
                10_000f, // ropeThetaFull
                10_000f, // ropeThetaSwa
                2, // headSizeFull
                2, // headSizeSwa
                4, // slidingWindow (power of 2)
                0f, // logitSoftcapping
                new boolean[] {true, false, true}, // isSwa
                2, // ownKvLayers
                0, // embeddingLengthPerLayer
                0, // expertCount (dense)
                0, // expertUsedCount
                0); // expertFeedForwardLength
    }
}
