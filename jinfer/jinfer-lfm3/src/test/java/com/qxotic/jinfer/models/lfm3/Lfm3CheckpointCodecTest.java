package com.qxotic.jinfer.models.lfm3;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.jota.memory.MemoryAllocators;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import org.junit.jupiter.api.Test;

final class Lfm3CheckpointCodecTest {

    // Layer layout for config():
    //   layer 0: short-conv (kvHeads=0, lCache=3, dim=4 -> 8 floats = 32 B)
    //   layer 1: SWA attention (kvHeads=1, headSize=2 -> kvDim=2 -> 4 B/row per K/V, W=4)
    //   layer 2: full attention (kvHeads=2, headSize=2 -> kvDim=4 -> 8 B/row per K/V)
    //   layer 3: short-conv (kvHeads=0 -> 32 B)
    // Total: bytesPerPosition = 8 + 16 = 24 B, convBytes = 64 B.

    @Test
    void restoresHybridSwaFullAndShortConvChainByteExactly() {
        Lfm3.Configuration config = config();
        Lfm3CheckpointCodec codec = new Lfm3CheckpointCodec(config);
        assertEquals(64, codec.byteSize(0));
        assertEquals(112, codec.byteSize(2));
        assertEquals(160, codec.byteSize(4));

        try (Arena arena = Arena.ofShared()) {
            MemorySegment first = patterned(arena, codec.byteSize(2), 11);
            MemorySegment second = patterned(arena, codec.byteSize(2), 71);
            MemorySegment actual = arena.allocate(codec.byteSize(4), 64);
            MemorySegment expected = arena.allocate(codec.byteSize(4), 64);
            Lfm3.State state =
                    new Lfm3.State(config, 12, 4, MemoryAllocators.ofArena(arena), false);

            // Spans stay within W=4 so no SWA ring slot aliases; both conv layers take the
            // endpoint residue from the last restored block.
            codec.restore(state, 0, 2, first);
            codec.restore(state, 2, 4, second);
            state.resumeAt(4);
            codec.capture(state, 0, 4, actual);

            // Chunk of n=2 has offsets: L1 K [0,8), L1 V [8,16), L2 K [16,32), L2 V [32,48),
            // L0 conv [48,80), L3 conv [80,112).
            // Combined n=4 has offsets: L1 K [0,16), L1 V [16,32), L2 K [32,64), L2 V [64,96),
            // L0 conv [96,128), L3 conv [128,160).
            MemorySegment.copy(first, 0, expected, 0, 8); // L1 SWA K[0,2)
            MemorySegment.copy(second, 0, expected, 8, 8); // L1 SWA K[2,4)
            MemorySegment.copy(first, 8, expected, 16, 8); // L1 SWA V[0,2)
            MemorySegment.copy(second, 8, expected, 24, 8); // L1 SWA V[2,4)
            MemorySegment.copy(first, 16, expected, 32, 16); // L2 full K[0,2)
            MemorySegment.copy(second, 16, expected, 48, 16); // L2 full K[2,4)
            MemorySegment.copy(first, 32, expected, 64, 16); // L2 full V[0,2)
            MemorySegment.copy(second, 32, expected, 80, 16); // L2 full V[2,4)
            MemorySegment.copy(second, 48, expected, 96, 64); // L0 + L3 short-conv from second
            assertEquals(-1, expected.mismatch(actual));

            state.reset();
            MemorySegment reset = arena.allocate(codec.byteSize(0), 64);
            codec.capture(state, 0, 0, reset);
            assertEquals(-1, MemorySegment.ofArray(new byte[64]).mismatch(reset));
        }
    }

    @Test
    void wrapsSlidingWindowRingAcrossBoundaryWithoutAliasingFullAttention() {
        Lfm3.Configuration config = config();
        Lfm3CheckpointCodec codec = new Lfm3CheckpointCodec(config);

        try (Arena arena = Arena.ofShared()) {
            // b0 covers [0,3) -> ring slots 0,1,2
            // b1 covers [3,5) -> straddles ring wrap: slot 3 then slot 0
            // b2 covers [5,7) -> ring slots 1,2
            MemorySegment b0 = patterned(arena, codec.byteSize(3), 7);
            MemorySegment b1 = patterned(arena, codec.byteSize(2), 53);
            MemorySegment b2 = patterned(arena, codec.byteSize(2), 113);
            Lfm3.State state =
                    new Lfm3.State(config, 12, 4, MemoryAllocators.ofArena(arena), false);

            codec.restore(state, 0, 3, b0);
            codec.restore(state, 3, 5, b1);
            codec.restore(state, 5, 7, b2);
            state.resumeAt(7);

            // Live sliding window [3,7) must match b1 + b2 byte-exactly across SWA, full, and conv.
            MemorySegment actualTail = arena.allocate(codec.byteSize(4), 64);
            MemorySegment expectedTail = arena.allocate(codec.byteSize(4), 64);
            codec.capture(state, 3, 7, actualTail);

            MemorySegment.copy(b1, 0, expectedTail, 0, 8); // L1 SWA K[3,5)
            MemorySegment.copy(b2, 0, expectedTail, 8, 8); // L1 SWA K[5,7)
            MemorySegment.copy(b1, 8, expectedTail, 16, 8); // L1 SWA V[3,5)
            MemorySegment.copy(b2, 8, expectedTail, 24, 8); // L1 SWA V[5,7)
            MemorySegment.copy(b1, 16, expectedTail, 32, 16); // L2 full K[3,5)
            MemorySegment.copy(b2, 16, expectedTail, 48, 16); // L2 full K[5,7)
            MemorySegment.copy(b1, 32, expectedTail, 64, 16); // L2 full V[3,5)
            MemorySegment.copy(b2, 32, expectedTail, 80, 16); // L2 full V[5,7)
            MemorySegment.copy(b2, 48, expectedTail, 96, 64); // L0 + L3 short-conv from b2
            assertEquals(-1, expectedTail.mismatch(actualTail));

            // Capturing [0,7) verifies full-attention preserved all 7 positions [0,7) intact,
            // while SWA positions [0,3) read the newer aliased ring slots (pos 4, 5, 6).
            MemorySegment actualAll = arena.allocate(codec.byteSize(7), 64);
            MemorySegment expectedAll = arena.allocate(codec.byteSize(7), 64);
            codec.capture(state, 0, 7, actualAll);

            // L1 SWA K [0,28): pos 0->slot0 (b1 row 1), pos 1..2->slot1..2 (b2 rows 0..1),
            // pos 3..4 (b1 rows 0..1), pos 5..6 (b2 rows 0..1).
            MemorySegment.copy(b1, 4, expectedAll, 0, 4);
            MemorySegment.copy(b2, 0, expectedAll, 4, 8);
            MemorySegment.copy(b1, 0, expectedAll, 12, 8);
            MemorySegment.copy(b2, 0, expectedAll, 20, 8);
            // L1 SWA V [28,56): same ring-slot mapping.
            MemorySegment.copy(b1, 12, expectedAll, 28, 4);
            MemorySegment.copy(b2, 8, expectedAll, 32, 8);
            MemorySegment.copy(b1, 8, expectedAll, 40, 8);
            MemorySegment.copy(b2, 8, expectedAll, 48, 8);
            // L2 full K [56,112): b0 (24 B) + b1 (16 B) + b2 (16 B).
            // b0 (n=3) offsets: L1 K [0,12), L1 V [12,24), L2 K [24,48), L2 V [48,72).
            MemorySegment.copy(b0, 24, expectedAll, 56, 24);
            MemorySegment.copy(b1, 16, expectedAll, 80, 16);
            MemorySegment.copy(b2, 16, expectedAll, 96, 16);
            // L2 full V [112,168): b0 (24 B) + b1 (16 B) + b2 (16 B).
            MemorySegment.copy(b0, 48, expectedAll, 112, 24);
            MemorySegment.copy(b1, 32, expectedAll, 136, 16);
            MemorySegment.copy(b2, 32, expectedAll, 152, 16);
            // L0 + L3 short-conv [168,232): from b2.
            MemorySegment.copy(b2, 48, expectedAll, 168, 64);
            assertEquals(-1, expectedAll.mismatch(actualAll));
        }
    }

    @Test
    void roundTripsZeroSpanResidueAndContextSmallerThanSlidingWindow() {
        Lfm3.Configuration config = config(); // slidingWindow = 4
        Lfm3CheckpointCodec codec = new Lfm3CheckpointCodec(config);

        try (Arena arena = Arena.ofShared()) {
            // contextCapacity (2) < slidingWindow (4): SWA cache allocates only 2 rows.
            Lfm3.State state = new Lfm3.State(config, 2, 2, MemoryAllocators.ofArena(arena), false);

            MemorySegment residue = patterned(arena, codec.byteSize(0), 29);
            MemorySegment capturedResidue = arena.allocate(codec.byteSize(0), 64);
            codec.restore(state, 0, 0, residue);
            codec.capture(state, 0, 0, capturedResidue);
            assertEquals(-1, residue.mismatch(capturedResidue));

            MemorySegment full = patterned(arena, codec.byteSize(2), 91);
            MemorySegment actual = arena.allocate(codec.byteSize(2), 64);
            codec.restore(state, 0, 2, full);
            state.resumeAt(2);
            codec.capture(state, 0, 2, actual);
            assertEquals(-1, full.mismatch(actual));
        }
    }

    @Test
    void rejectsInvalidSpansSizesEndpointsAndClosedState() {
        Lfm3.Configuration config = config();
        Lfm3CheckpointCodec codec = new Lfm3CheckpointCodec(config);
        assertThrows(IllegalArgumentException.class, () -> codec.byteSize(-1));

        try (Arena arena = Arena.ofShared()) {
            Lfm3.State state = new Lfm3.State(config, 8, 4, MemoryAllocators.ofArena(arena), false);
            MemorySegment block = arena.allocate(codec.byteSize(2), 64);

            assertThrows(NullPointerException.class, () -> codec.restore(null, 0, 2, block));
            assertThrows(NullPointerException.class, () -> codec.restore(state, 0, 2, null));
            assertThrows(IllegalArgumentException.class, () -> codec.restore(state, -1, 1, block));
            assertThrows(IllegalArgumentException.class, () -> codec.restore(state, 2, 1, block));
            assertThrows(IllegalArgumentException.class, () -> codec.restore(state, 0, 9, block));
            assertThrows(
                    IllegalArgumentException.class,
                    () -> codec.restore(state, 0, 2, block.asSlice(1)));
            assertThrows(IllegalStateException.class, () -> codec.capture(state, 0, 2, block));

            state.close();
            assertThrows(IllegalStateException.class, () -> codec.restore(state, 0, 2, block));
            assertThrows(IllegalStateException.class, () -> codec.capture(state, 0, 0, block));
        }
    }

    private static MemorySegment patterned(Arena arena, long bytes, int seed) {
        MemorySegment blob = arena.allocate(bytes, 64);
        for (long i = 0; i < bytes; i++) {
            blob.set(ValueLayout.JAVA_BYTE, i, (byte) (seed + i * 17));
        }
        return blob;
    }

    private static Lfm3.Configuration config() {
        return new Lfm3.Configuration(
                4, // embeddingLength
                8, // feedForwardLength
                4, // numberOfLayers
                2, // numberOfHeads
                new int[] {0, 1, 2, 0}, // kvHeads: conv, SWA, full, conv
                new boolean[] {false, true, false, false}, // isSwa
                2, // headSize
                8, // vocabularySize
                16, // maxContextLength
                1e-5f, // rmsNormEps
                10_000f, // ropeTheta
                10_000f, // ropeThetaSwa
                4, // slidingWindow (power of 2)
                3, // shortConvLCache
                true); // causalAttention
    }
}
