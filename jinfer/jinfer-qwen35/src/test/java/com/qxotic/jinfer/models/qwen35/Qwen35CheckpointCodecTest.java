package com.qxotic.jinfer.models.qwen35;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Map;
import org.junit.jupiter.api.Test;

final class Qwen35CheckpointCodecTest {

    @Test
    void restoresAChainWithTheLastBlocksRecurrentEndpoint() {
        Qwen35.Configuration config = config();
        Qwen35CheckpointCodec codec = new Qwen35CheckpointCodec(config);
        assertTrue(codec.byteSize(0) > 0, "recurrent state is fixed checkpoint overhead");
        assertEquals(100, codec.byteSize(0), "linear state plus the multimodal RoPE offset");
        assertEquals(116, codec.byteSize(2));
        assertEquals(140, codec.byteSize(5));

        try (Arena arena = Arena.ofShared()) {
            MemorySegment first = patterned(arena, codec.byteSize(2), 11);
            MemorySegment second = patterned(arena, codec.byteSize(3), 71);
            MemorySegment actual = arena.allocate(codec.byteSize(5), 64);
            MemorySegment expected = arena.allocate(codec.byteSize(5), 64);
            Qwen35.State state =
                    new Qwen35.State(config, 8, 4, MemoryAllocators.ofArena(arena), false, false);

            codec.restore(state, 0, 2, first);
            codec.restore(state, 2, 5, second);
            state.resumeAt(5);
            codec.capture(state, 0, 5, actual);

            // One full-attention layer: K rows, then V rows; then the linear layer's endpoint
            // residue (S matrix, conv history) - restored from the LAST chunk, like the rows.
            MemorySegment.copy(first, 0, expected, 0, 8); // K[0,2)
            MemorySegment.copy(second, 0, expected, 8, 12); // K[2,5)
            MemorySegment.copy(first, 8, expected, 20, 8); // V[0,2)
            MemorySegment.copy(second, 12, expected, 28, 12); // V[2,5)
            MemorySegment.copy(second, 24, expected, 40, 32); // S at the endpoint
            MemorySegment.copy(second, 56, expected, 72, 64); // conv at the endpoint
            MemorySegment.copy(second, 120, expected, 136, 4); // RoPE offset at the endpoint
            assertEquals(-1, expected.mismatch(actual));

            state.reset();
            MemorySegment reset = arena.allocate(codec.byteSize(0), 64);
            codec.capture(state, 0, 0, reset);
            assertEquals(
                    -1,
                    MemorySegment.ofArray(new byte[100]).mismatch(reset),
                    "reset zeroes exactly the recurrent residue");
        }
    }

    @Test
    void rejectsInvalidSpansSizesAndSaveEndpoints() {
        Qwen35CheckpointCodec codec = new Qwen35CheckpointCodec(config());
        try (Arena arena = Arena.ofShared()) {
            Qwen35.State state =
                    new Qwen35.State(config(), 8, 4, MemoryAllocators.ofArena(arena), false, false);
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
    void includesTheMtpKvRowsAndPendingHidden() {
        Qwen35.Configuration config = config(true);
        Qwen35CheckpointCodec codec = new Qwen35CheckpointCodec(config);
        assertEquals(116, codec.byteSize(0), "recurrent residue, pending hidden and RoPE offset");
        assertEquals(148, codec.byteSize(2), "two full-attention layers");

        try (Arena arena = Arena.ofShared()) {
            Qwen35.State state =
                    new Qwen35.State(config, 8, 4, MemoryAllocators.ofArena(arena), false, false);
            MemorySegment expected = patterned(arena, codec.byteSize(2), 37);
            codec.restore(state, 0, 2, expected);
            state.resumeAt(2);
            MemorySegment actual = arena.allocate(codec.byteSize(2), 64);
            codec.capture(state, 0, 2, actual);
            assertEquals(
                    -1,
                    expected.mismatch(actual),
                    "target KV, MTP KV, recurrent state and MTP carry round-trip together");

            state.reset();
            MemorySegment reset = arena.allocate(codec.byteSize(0), 64);
            codec.capture(state, 0, 0, reset);
            assertEquals(
                    -1,
                    MemorySegment.ofArray(new byte[116]).mismatch(reset),
                    "reset clears recurrent state and the MTP carry");
        }
    }

    @Test
    void moeTargetedLogitsTerminatesAndMatchesDotProduct() {
        Qwen35.Configuration moe =
                new Qwen35.Configuration(
                        4,
                        1,
                        0,
                        2,
                        1,
                        2,
                        8,
                        16,
                        1e-5f,
                        10_000f,
                        2,
                        new int[] {1, 0, 0},
                        0,
                        new boolean[] {true},
                        4,
                        1,
                        2,
                        2,
                        3,
                        4,
                        2,
                        4,
                        4,
                        true);
        try (Arena arena = Arena.ofShared()) {
            var alloc = MemoryAllocators.ofArena(arena);
            MemoryView<MemorySegment> outNorm = Views.allocateF32(alloc, 4);
            MemoryView<MemorySegment> outWeight = Views.allocateF32(alloc, 8, 4);
            Views.copyFromArray(outNorm, 0, new float[] {1f, 1f, 1f, 1f}, 0, 4, "norm");
            float[] w = new float[32];
            for (int i = 0; i < w.length; i++) w[i] = (i + 1) * 0.25f;
            Views.copyFromArray(outWeight, 0, w, 0, w.length, "outWeight");
            Qwen35.Weights weights =
                    new Qwen35.Weights(
                            null, outNorm, outWeight, null, null, null, null, null, null, null,
                            null, null, null, null, null, null, null, null, null, null, null, null,
                            null, null, null, null, null, null, null, null, null, null, 0, null);
            Qwen35 model = new Qwen35(moe, null, weights);
            // batchCapacity=1 < embeddingLength=4 used to divide state.hidden (size 1) / 4 == 0
            Qwen35.State state = new Qwen35.State(moe, 8, 1, alloc, false, false);
            Views.copyFromArray(state.residual, 0, new float[] {1f, 2f, 3f, 4f}, 0, 4, "residual");
            float[] out = new float[2];
            model.logits(state, 0, new int[] {0, 3}, out);
            assertTrue(Float.isFinite(out[0]) && Float.isFinite(out[1]) && out[1] > out[0]);
        }
    }

    @Test
    void sharedExpertInputGatePreservesQuantizedPhysicalBytes() {
        try (Arena arena = Arena.ofShared()) {
            var alloc = MemoryAllocators.ofArena(arena);
            // 64 logical elements -> 2 Q8_0 blocks (68 bytes)
            Shape physical = DataType.Q8_0.physicalShape(Shape.flat(64));
            MemoryView<MemorySegment> raw1d =
                    Views.wrap(
                            arena.allocate(DataType.Q8_0.byteSizeFor(physical), 64),
                            DataType.Q8_0,
                            physical);
            MemoryView<MemorySegment> view2d =
                    Qwen35.sharedExpertInputGate(
                            Map.of("blk.0.ffn_gate_inp_shexp.weight", raw1d), true, "blk.0.");
            assertEquals(2, view2d.shape().flatRank());
            assertEquals(1, view2d.shape().flatAt(0));
            assertEquals(2, view2d.shape().flatAt(1));
            assertEquals(DataType.Q8_0.byteSizeFor(physical), view2d.memory().base().byteSize());
        }
    }

    private static MemorySegment patterned(Arena arena, long bytes, int seed) {
        MemorySegment blob = arena.allocate(bytes, 64);
        for (long i = 0; i < bytes; i++) blob.set(ValueLayout.JAVA_BYTE, i, (byte) (seed + i));
        return blob;
    }

    private static Qwen35.Configuration config() {
        return config(false);
    }

    private static Qwen35.Configuration config(boolean mtp) {
        return new Qwen35.Configuration(
                4, // embeddingLength
                2, // numberOfLayers
                mtp ? 1 : 0, // nextnPredictLayers
                2, // numberOfHeads
                1, // numberOfKeyValueHeads
                2, // headSize
                8, // vocabularySize
                16, // maxContextLength
                1e-5f, // rmsNormEps
                10_000f, // ropeTheta
                2, // ropeDimensionCount
                new int[] {1, 0, 0}, // ropeDimensionSections
                8, // hiddenDim
                mtp
                        ? new boolean[] {true, false, true}
                        : new boolean[] {true, false}, // appended MTP is full attention
                4, // ssmInnerSize
                1, // ssmGroupCount
                2, // ssmTimeStepRank (heads)
                2, // ssmStateSize
                3, // ssmConvKernel
                0, // expertCount (dense)
                0, // expertUsedCount
                0, // expertFeedForwardLength
                0, // expertSharedFeedForwardLength
                true); // causalAttention
    }
}
