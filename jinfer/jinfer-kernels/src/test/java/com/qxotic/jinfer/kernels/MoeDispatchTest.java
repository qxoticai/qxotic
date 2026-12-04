package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

import com.qxotic.jinfer.Views;
import com.qxotic.jota.memory.MemoryAllocators;
import java.lang.foreign.Arena;
import org.junit.jupiter.api.Test;

class MoeDispatchTest {

    /**
     * Three rows, two experts, one route each, on a kernel that doubles its input: every row lands
     * on the expert its routing names, scaled by its combine weight, and the scratch sized for more
     * rows than this call uses stays inert.
     */
    @Test
    void rowsReachTheirExpertsAndComeBackWeighted() {
        int rows = 3, dim = 2, topK = 1, capacity = 4;
        int[] rowTopE = {1, 0, 1, 99}; // row 3 is beyond this call: garbage there is ignored
        float[] rowTopP = {0.5f, 1f, 2f, 99f};
        int[] counts = {1, 2};
        Moe.Routing routing = new Moe.Routing(rowTopE, rowTopP, counts, topK);
        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            var input = Views.fromFloatArray(memory, new float[] {1, 2, 3, 4, 5, 6, 7, 8});
            var gather = Views.allocateF32(memory, (long) capacity * dim);
            var expertOut = Views.allocateF32(memory, (long) capacity * dim);
            var out = Views.allocateF32(memory, (long) capacity * dim);
            Moe.dispatch(
                    routing,
                    rows,
                    dim,
                    input,
                    gather,
                    expertOut,
                    out,
                    null,
                    (e, n, in, o) -> {
                        Ops.fillInPlace(o, 0, n * dim, 0f);
                        Ops.saxpyInPlace(o, 0, in, 0, n * dim, 2f); // o = 2 * in
                    });
            // row 0: expert 1, weight 0.5 -> (1,2)*2*0.5; row 1: 1.0 -> (3,4)*2; row 2: 2.0
            assertArrayEquals(
                    new float[] {1, 2, 6, 8, 20, 24, 0, 0}, Views.toFloatArray(out, "out"), 0f);
        }
    }

    /**
     * Single-row decode fast path bypasses gather completely (verified by passing {@code null}
     * gather), dispatches experts in ascending index order, and honors optional {@code
     * expertScale}.
     */
    @Test
    void singleRowDispatchesZeroCopyInExpertOrderWithOptionalScale() {
        int dim = 2, topK = 3;
        int[] rowTopE = {3, 1, 2};
        float[] rowTopP = {0.25f, 0.5f, 1.5f};
        int[] counts = new int[4];
        Moe.Routing routing = new Moe.Routing(rowTopE, rowTopP, counts, topK);
        int[] seenOrder = new int[topK];
        int[] seenAt = {0};
        try (Arena arena = Arena.ofConfined()) {
            var memory = MemoryAllocators.ofArena(arena);
            var input = Views.fromFloatArray(memory, new float[] {2, 4});
            var expertOut = Views.allocateF32(memory, dim);
            var out = Views.allocateF32(memory, dim);
            Moe.ExpertKernel scaleByExpertId =
                    (e, n, in, o) -> {
                        assertArrayEquals(new float[] {2, 4}, Views.toFloatArray(in, "in"), 0f);
                        seenOrder[seenAt[0]++] = e;
                        Ops.fillInPlace(o, 0, dim, 0f);
                        Ops.saxpyInPlace(o, 0, in, 0, dim, e + 1f);
                    };

            Moe.dispatch(routing, 1, dim, input, null, expertOut, out, null, scaleByExpertId);
            assertArrayEquals(new int[] {1, 2, 3}, seenOrder);
            // (1+1)*0.5 + (2+1)*1.5 + (3+1)*0.25 = 1 + 4.5 + 1 = 6.5 -> input*(6.5) = (13, 26)
            assertArrayEquals(new float[] {13f, 26f}, Views.toFloatArray(out, "out"), 1e-6f);

            seenAt[0] = 0;
            var expertScale = Views.fromFloatArray(memory, new float[] {10f, 2f, 4f, 0.5f});
            Moe.dispatch(
                    routing, 1, dim, input, null, expertOut, out, expertScale, scaleByExpertId);
            assertArrayEquals(new int[] {1, 2, 3}, seenOrder);
            // e=1: 2*0.5*2 = 2; e=2: 3*1.5*4 = 18; e=3: 4*0.25*0.5 = 0.5 -> sum=20.5 -> (41, 82)
            assertArrayEquals(new float[] {41f, 82f}, Views.toFloatArray(out, "out"), 1e-6f);
        }
    }
}
