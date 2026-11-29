package com.qxotic.jinfer.models.qwen35;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.jinfer.Views;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;
import org.junit.jupiter.api.Test;

final class HadamardTest {

    // block 4 over width 8; ssm_out geometry: head 2, 2 key heads, 2 repeats
    private final Hadamard hadamard =
            new Hadamard(
                    4, Map.of(8, new int[] {1, -1, 1, 1, -1, 1, -1, -1}), new int[] {8}, 2, 2, 2);

    @Test
    void inverseUndoesForward() {
        float[] x = {0.5f, -1, 2, 3, -4, 0.25f, 7, -2};
        try (Arena arena = Arena.ofConfined()) {
            MemoryView<MemorySegment> v = row(arena, x), rotated = row(arena, new float[8]);
            hadamard.forward(v, rotated, 1, 8);
            hadamard.inverse(rotated, 1, 8);
            assertArrayEquals(x, read(rotated), 1e-6f);
        }
    }

    @Test
    void forwardIsTheNormalizedSylvesterTransformOfTheSignedInput() {
        float[] x = {1, 2, 3, 4, 5, 6, 7, 8};
        try (Arena arena = Arena.ofConfined()) {
            MemoryView<MemorySegment> out = row(arena, new float[8]);
            hadamard.forward(row(arena, x), out, 1, 8);
            // D·x = {1,-2,3,4 | -5,6,-7,-8}; H4 rows ++++, +-+-, ++--, +--+, halved
            assertArrayEquals(new float[] {3, 1, -4, 2, -7, -5, 8, -6}, read(out), 1e-6f);
        }
    }

    @Test
    void deltaOutRegroupsTiledHeadsBeforeTheTransform() {
        float[] tiled = {
            1, 2, 3, 4, 5, 6, 7, 8
        }; // [hd, nk, rep]: heads (k0,r0) (k1,r0) (k0,r1) (k1,r1)
        float[] grouped = {
            1, 2, 5, 6, 3, 4, 7, 8
        }; // [hd, rep, nk]: (k0,r0) (k0,r1) (k1,r0) (k1,r1)
        try (Arena arena = Arena.ofConfined()) {
            MemoryView<MemorySegment> a = row(arena, new float[8]), b = row(arena, new float[8]);
            hadamard.forwardDeltaOut(row(arena, tiled), a, 1, 8);
            hadamard.forward(row(arena, grouped), b, 1, 8);
            assertArrayEquals(read(b), read(a), 0f);
        }
    }

    @Test
    void fullBlocksMatchTheDefinition() { // the vector path, at Bonsai 2's and 2.5's geometry
        matchesTheDefinition(512, 1024, 3);
        matchesTheDefinition(1024, 5120, 3);
    }

    private static void matchesTheDefinition(int block, int width, int rows) {
        Random rng = new Random(7);
        int[] sign = new int[width];
        for (int i = 0; i < width; i++) sign[i] = rng.nextBoolean() ? 1 : -1;
        Hadamard h = new Hadamard(block, Map.of(width, sign), new int[] {width}, 2, 2, 1);
        float[] x = new float[rows * width];
        for (int i = 0; i < x.length; i++) x[i] = (float) rng.nextGaussian();
        try (Arena arena = Arena.ofConfined()) {
            MemoryView<MemorySegment> in =
                    Views.allocateF32(MemoryAllocators.ofArena(arena), rows, width);
            MemoryView<MemorySegment> out =
                    Views.allocateF32(MemoryAllocators.ofArena(arena), rows, width);
            MemorySegment.copy(
                    x, 0, in.memory().base(), ValueLayout.JAVA_FLOAT, in.byteOffset(), x.length);
            h.forward(in, out, rows, width);
            float[] y = new float[rows * width];
            MemorySegment.copy(
                    out.memory().base(), ValueLayout.JAVA_FLOAT, out.byteOffset(), y, 0, y.length);
            for (int r = 0; r < rows; r++)
                for (int b = 0; b < width; b += block)
                    for (int i = 0; i < block; i++) {
                        double expected = 0;
                        for (int j = 0; j < block; j++) {
                            int e = r * width + b + j;
                            expected +=
                                    (Integer.bitCount(i & j) % 2 == 0 ? 1 : -1)
                                            * sign[b + j]
                                            * x[e];
                        }
                        expected /= Math.sqrt(block);
                        assertEquals(
                                expected,
                                y[r * width + b + i],
                                1e-4,
                                "row " + r + " at " + (b + i));
                    }
        }
    }

    @Test
    void readsVersion1WithAnUntiedFoldedHead() { // Ternary Bonsai 2 9B/27B and 2.5 27B
        assertNotNull(read(folding(1, false, true), true));
    }

    @Test
    void readsVersion2WithTheEmbeddingAsTheHead() { // Ternary Bonsai 2 2B/4B
        assertNotNull(read(folding(2, true, false), false));
    }

    @Test
    void refusesAHeadThatDisagreesWithTheVersion() {
        assertRefused(folding(1, false, true), false, "version 1 with tied_output=false and no");
        assertRefused(folding(1, true, true), true, "version 1 with tied_output=true and an");
        assertRefused(folding(2, true, false), true, "version 2 with tied_output=true and an");
        assertRefused(folding(2, false, false), false, "version 2 with tied_output=false and no");
        assertRefused(folding(3, false, true), true, "version 3");
    }

    @Test
    void refusesAFoldedSetThatLeavesOutTheHeadOrFoldsTheMtpBlock() {
        assertRefused(folding(1, false, false), true, "folded weight set");
        Builder mtp = folding(1, false, true);
        List<String> names = new ArrayList<>(weightNames(true));
        names.add("blk.4.attn_q.weight");
        mtp.putArrayOfString("prism.hadamard.weight_names", names.toArray(String[]::new));
        assertRefused(mtp, true, "folded weight set");
    }

    /** Qwen35ConfigurationTest's model: 4 decoder layers (0 and 2 delta nets) + an MTP block. */
    private static Builder folding(int version, boolean tied, boolean foldsHead) {
        return Qwen35ConfigurationTest.metadata()
                .putInteger("prism.hadamard.version", version)
                .putBoolean("prism.hadamard.tied_output", tied)
                .putInteger("prism.hadamard.block_size", 8)
                .putString("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
                .putString("prism.hadamard.axis", "input-last-dimension")
                .putString("prism.hadamard.sign_mode", "identity")
                .putArrayOfString(
                        "prism.hadamard.weight_names",
                        weightNames(foldsHead).toArray(String[]::new))
                .putArrayOfString(
                        "prism.hadamard.inverse_weight_names", new String[] {"token_embd.weight"});
    }

    private static List<String> weightNames(boolean head) {
        List<String> names = new ArrayList<>();
        if (head) names.add("output.weight");
        for (int i = 0; i < 4; i++) {
            String[] kinds =
                    i % 2 == 1
                            ? new String[] {"attn_q", "attn_k", "attn_v", "attn_output"}
                            : new String[] {"attn_qkv", "attn_gate", "ssm_out"};
            for (String kind : kinds) names.add("blk." + i + "." + kind + ".weight");
            for (String kind : new String[] {"ffn_gate", "ffn_up", "ffn_down"})
                names.add("blk." + i + "." + kind + ".weight");
        }
        return names;
    }

    private static Hadamard read(Builder metadata, boolean outputTensor) {
        var gguf = metadata.build();
        Set<String> tensors = new HashSet<>(weightNames(false));
        tensors.add("token_embd.weight");
        if (outputTensor) tensors.add("output.weight");
        return Hadamard.read(gguf, Qwen35.readConfiguration(gguf, 64), tensors);
    }

    private static void assertRefused(Builder metadata, boolean outputTensor, String message) {
        IllegalArgumentException failure =
                assertThrows(IllegalArgumentException.class, () -> read(metadata, outputTensor));
        assertTrue(failure.getMessage().contains(message), failure::getMessage);
    }

    private static MemoryView<MemorySegment> row(Arena arena, float[] values) {
        MemoryView<MemorySegment> v =
                Views.allocateF32(MemoryAllocators.ofArena(arena), 1, values.length);
        MemorySegment.copy(
                values,
                0,
                v.memory().base(),
                ValueLayout.JAVA_FLOAT,
                v.byteOffset(),
                values.length);
        return v;
    }

    private static float[] read(MemoryView<MemorySegment> v) {
        float[] out = new float[Math.toIntExact(v.shape().flatAt(1))];
        MemorySegment.copy(
                v.memory().base(), ValueLayout.JAVA_FLOAT, v.byteOffset(), out, 0, out.length);
        return out;
    }
}
