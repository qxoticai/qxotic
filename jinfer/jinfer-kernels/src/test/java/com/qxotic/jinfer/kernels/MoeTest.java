package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jota.memory.MemoryAllocators;
import java.lang.foreign.Arena;
import java.lang.foreign.ValueLayout;
import org.junit.jupiter.api.Test;

class MoeTest {

    @Test
    void groupedRoutingUsesBiasedScoresButUnbiasedWeights() {
        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            var selection =
                    Views.fromFloatArray(
                            memory, new float[] {.9f, .8f, .7f, .6f, .5f, .4f, .99f, .01f});
            var weights =
                    Views.fromFloatArray(
                            memory, new float[] {.1f, .2f, .3f, .4f, .5f, .6f, .7f, .8f});
            int[] experts = new int[3], counts = new int[8];
            float[] probabilities = new float[3];

            Moe.selectTopKGrouped(
                    selection,
                    weights,
                    1,
                    8,
                    3,
                    4,
                    2,
                    experts,
                    probabilities,
                    counts,
                    new float[4],
                    new boolean[4]);

            assertArrayEquals(new int[] {0, 1, 2}, experts);
            assertArrayEquals(new float[] {.1f, .2f, .3f}, probabilities);
            assertArrayEquals(new int[] {1, 1, 1, 0, 0, 0, 0, 0}, counts);
        }
    }

    @Test
    void groupedRoutingKeepsBadRowsDistinctInsteadOfCrashing() {
        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            var values =
                    Views.fromFloatArray(
                            memory,
                            new float[] {
                                Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN,
                                Float.NaN, Float.NaN
                            });
            int[] experts = new int[3], counts = new int[8];
            float[] probabilities = new float[3];

            Moe.selectTopKGrouped(
                    values,
                    values,
                    1,
                    8,
                    3,
                    4,
                    2,
                    experts,
                    probabilities,
                    counts,
                    new float[4],
                    new boolean[4]);

            assertArrayEquals(new int[] {0, 1, 2}, experts);
            assertArrayEquals(new int[] {1, 1, 1, 0, 0, 0, 0, 0}, counts);
            for (float p : probabilities) assertTrue(Float.isNaN(p), "NaN weight is preserved");
        }
    }

    @Test
    void aNaNRouterRowStillRoutesToDistinctExperts() {
        // row 0 is healthy, row 1 is all NaN: the NaN must travel in the combine weight, not
        // collapse the row onto expert 0 topK times (which overflows the per-expert gather and
        // scatters the same output row from two tasks)
        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            float nan = Float.NaN;
            var logits =
                    Views.fromFloatArray(
                            memory, new float[] {0.1f, 0.7f, 0.2f, 0.4f, nan, nan, nan, nan});
            int[] rowTopE = new int[4];
            float[] rowTopP = new float[4];
            int[] counts = new int[4];

            Moe.selectTopK(logits, 2, 4, 2, rowTopE, rowTopP, counts);

            assertArrayEquals(new int[] {1, 3, 0, 1}, rowTopE, "distinct experts per row");
            assertArrayEquals(new int[] {1, 2, 0, 1}, counts, "no expert counted twice for a row");
            assertTrue(Float.isNaN(rowTopP[2]) && Float.isNaN(rowTopP[3]), "the NaN is kept");
        }
    }

    @Test
    void groupedRoutingPreservesWeightsWhenSelectionAliasesWeightsAndPerGroupIsOne() {
        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            var scores = Views.fromFloatArray(memory, new float[] {0.2f, 0.9f, 0.4f, 0.7f});
            int[] experts = new int[2], counts = new int[4];
            float[] probabilities = new float[2];

            // perGroup == 1 (4 groups of 1 expert) and selection == weights
            Moe.selectTopKGrouped(
                    scores,
                    scores,
                    1,
                    4,
                    2,
                    4,
                    2,
                    experts,
                    probabilities,
                    counts,
                    new float[4],
                    new boolean[4]);

            assertArrayEquals(new int[] {1, 3}, experts);
            assertArrayEquals(new float[] {0.9f, 0.7f}, probabilities, 1e-6f);
            assertArrayEquals(new int[] {0, 1, 0, 1}, counts);
        }
    }

    @Test
    void softmaxSelectTopKAndDispatchApplyNormalizedWeightsAndExpertScale() {
        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            int rows = 2, experts = 4, topK = 2, dim = 3;
            float[] rawLogits = {0.1f, 2.0f, 1.0f, -1.0f, 3.0f, 0.5f, 1.5f, 2.5f};
            var logits = Views.fromFloatArray(memory, rawLogits);
            int[] rowTopE = new int[rows * topK];
            float[] rowTopP = new float[rows * topK];
            int[] counts = new int[experts];

            Moe.softmaxSelectTopK(logits, rows, experts, topK, rowTopE, rowTopP, counts);
            assertArrayEquals(new int[] {1, 2, 0, 3}, rowTopE);
            assertArrayEquals(new int[] {1, 1, 1, 1}, counts);
            for (int r = 0; r < rows; r++) {
                assertEquals(1.0f, rowTopP[r * topK] + rowTopP[r * topK + 1], 1e-6f);
            }

            float[] inVals = {1f, 2f, 3f, -1f, 0.5f, 4f};
            float[] scaleVals = {0.5f, 1.5f, 2.0f, 0.25f};
            var input = Views.fromFloatArray(memory, inVals);
            var gather = Views.allocateF32(memory, rows * dim);
            var expertOut = Views.allocateF32(memory, rows * dim);
            var out = Views.allocateF32(memory, rows * dim);
            var expertScale = Views.fromFloatArray(memory, scaleVals);
            var routing = new Moe.Routing(rowTopE, rowTopP, counts, topK);

            Moe.dispatch(
                    routing,
                    rows,
                    dim,
                    input,
                    gather,
                    expertOut,
                    out,
                    expertScale,
                    (e, n, g, eo) -> {
                        for (int j = 0; j < n; j++) {
                            for (int d = 0; d < dim; d++) {
                                float v = Views.getFloat(g, (long) j * dim + d, "g");
                                eo.memory()
                                        .base()
                                        .setAtIndex(
                                                ValueLayout.JAVA_FLOAT_UNALIGNED,
                                                (eo.byteOffset() / Float.BYTES)
                                                        + (long) j * dim
                                                        + d,
                                                v * (e + 1));
                            }
                        }
                    });

            for (int r = 0; r < rows; r++) {
                float factor = 0f;
                for (int k = 0; k < topK; k++) {
                    int e = rowTopE[r * topK + k];
                    factor += rowTopP[r * topK + k] * scaleVals[e] * (e + 1);
                }
                for (int d = 0; d < dim; d++) {
                    assertEquals(
                            inVals[r * dim + d] * factor,
                            Views.getFloat(out, (long) r * dim + d, "out"),
                            1e-5f,
                            "row " + r + " dim " + d);
                }
            }
        }
    }
}
