package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Parallel;
import com.qxotic.jinfer.Views;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryAllocators;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import org.junit.jupiter.api.Test;

class MatMulTest {

    @Test
    void rejectsNonFp32Activations() {
        try (Arena arena = Arena.ofConfined()) {
            var weights = Oracles.q8(arena, 4, 64, 7);
            var input = Oracles.f32(arena, 64, 8);
            var output = Oracles.f32(arena, 4, 9);
            var f16 = Views.wrap(input, DataType.FP16, Shape.flat(32));

            assertThrows(
                    IllegalArgumentException.class,
                    () ->
                            MatMul.mm(
                                    Oracles.q8View(weights, 4L * 64),
                                    0,
                                    64,
                                    f16,
                                    0,
                                    64,
                                    Oracles.f32View(output, 4),
                                    0,
                                    4,
                                    4,
                                    1,
                                    64));
        }
    }

    @Test
    void f16WeightsKeepTheirSubnormals() {
        // a half below 2^-14 is subnormal: the vector body, the scalar tail and the scalar path
        // must all see its value, not zero
        int k = 67; // vector body plus a scalar tail
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment w = arena.allocate(k * 2L);
            float expected = 0f;
            for (int i = 0; i < k; i++) {
                float value = i % 3 == 0 ? 3e-5f : 0.25f;
                short bits = Float.floatToFloat16(value);
                w.set(ValueLayout.JAVA_SHORT, i * 2L, bits);
                expected += Float.float16ToFloat(bits);
            }
            float[] ones = new float[k];
            Arrays.fill(ones, 1f);
            var memory = MemoryAllocators.ofArena(arena);
            var x = Views.fromFloatArray(memory, ones);
            var out = Views.allocateF32(memory, 1);

            MatMul.gemv(Views.wrap(w, DataType.FP16, Shape.flat(k)), x, out, 1, k);

            assertEquals(
                    expected,
                    Views.getFloat(out, 0, "out"),
                    1e-5f); // lane order, not a flush (7e-4)
        }
    }

    @Test
    void aliasingIsJudgedByAddressNotByViewIdentity() {
        // two Memory objects over one segment: the shaped contract must still refuse in-place
        int m = 4, k = 8, n = 2;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment shared = arena.allocate(n * k * 4L);
            var a = Views.wrap(shared, DataType.FP32, Shape.flat(n, k));
            var c = Views.wrap(shared, DataType.FP32, Shape.flat(n, k));
            var w = Views.wrap(arena.allocate(m * k * 4L), DataType.FP32, Shape.flat(m, k));
            IllegalArgumentException e =
                    assertThrows(IllegalArgumentException.class, () -> MatMul.gemm(w, a, c, n));
            assertTrue(e.getMessage().contains("alias"), e.getMessage());
        }
    }

    @Test
    void rejectsPartialOverlapAndUnalignedQuantOffsets() {
        try (Arena arena = Arena.ofConfined()) {
            // Partial overlap in gemm: c starts 4 floats into a's [2, 8] region
            MemorySegment buf = arena.allocate(32 * 4L);
            var a = Views.wrap(buf.asSlice(0, 16 * 4L), DataType.FP32, Shape.flat(2, 8));
            var c = Views.wrap(buf.asSlice(4 * 4L, 8 * 4L), DataType.FP32, Shape.flat(2, 4));
            var w = Views.wrap(arena.allocate(4 * 8 * 4L), DataType.FP32, Shape.flat(4, 8));
            assertThrows(IllegalArgumentException.class, () -> MatMul.gemm(w, a, c, 2));

            // Unaligned wOff on Q8_0 (epb=32) must throw instead of silently truncating
            var qw = Oracles.q8(arena, 4, 64, 1);
            var x = Oracles.f32(arena, 64, 2);
            var out = Oracles.f32(arena, 4, 3);
            assertThrows(
                    IllegalArgumentException.class,
                    () ->
                            MatMul.mmFloor(
                                    Oracles.q8View(qw, 4L * 64),
                                    1,
                                    64,
                                    Raw.f32(Oracles.f32View(x, 64), "a"),
                                    0,
                                    64,
                                    Raw.f32(Oracles.f32View(out, 4), "c"),
                                    0,
                                    4,
                                    1,
                                    1,
                                    64,
                                    DataType.Q8_0,
                                    false));
        }
    }

    @Test
    void ptq1_0DotHandlesNonMultipleOf128TailWithoutOob() {
        // 1 full block (128 elems) + 2 tail elems from a second block (total 2 blocks = 56 bytes)
        int k = 130;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment wSeg = arena.allocate(2L * 28, 64); // zeroed blocks -> scale d = 0
            MemorySegment xSeg = arena.allocate((long) k * 4L, 64);
            MemorySegment cSeg = arena.allocate(4L, 64);
            var wView = Views.wrap(wSeg, DataType.PTQ1_0, Shape.flat(2));
            var xView = Views.wrap(xSeg, DataType.FP32, Shape.flat(k));
            var cView = Views.wrap(cSeg, DataType.FP32, Shape.flat(1));
            MatMul.mmFloor(
                    wView,
                    0,
                    256,
                    Raw.f32(xView, "a"),
                    0,
                    k,
                    Raw.f32(cView, "c"),
                    0,
                    1,
                    1,
                    1,
                    k,
                    DataType.PTQ1_0,
                    false);
            assertEquals(0f, Views.getFloat(cView, 0, "c"), 0f);
        }
    }

    /** A matmul from inside a region would order the backend lock after the pool's: refused. */
    @Test
    void refusesACallFromInsideARegion() {
        try (Arena arena = Arena.ofShared()) {
            var weights = Oracles.q8(arena, 4, 64, 7);
            var input = Oracles.f32(arena, 64, 8);
            var output = Oracles.f32(arena, 4, 9);
            Parallel.forLoop(
                    8,
                    i ->
                            assertThrows(
                                    IllegalStateException.class,
                                    () ->
                                            MatMul.mm(
                                                    Oracles.q8View(weights, 4L * 64),
                                                    0,
                                                    64,
                                                    Oracles.f32View(input, 64),
                                                    0,
                                                    64,
                                                    Oracles.f32View(output, 4),
                                                    0,
                                                    4,
                                                    4,
                                                    1,
                                                    64)));
        }
    }

    /**
     * The one-region floor: in place (the result aliases the activation) equals out of place, on
     * both the inline tiny path and the parallel path, for a matvec and a gemm.
     */
    @Test
    void inPlaceMatchesOutOfPlaceOnBothPaths() {
        try (Arena arena = Arena.ofShared()) {
            int[][] shapes = {
                {64, 64, 1}, {608, 608, 1}, {64, 64, 3}, {608, 608, 3}
            }; // m=k: aliasable, multiple of Q8_0 block size 32
            for (int[] shape : shapes) {
                int m = shape[0], k = shape[1], n = shape[2];
                var weights = Oracles.q8(arena, m, k, 11);
                var input = Oracles.f32(arena, n * k, 12);
                // Bit-equality holds only when both calls run the same compiled code, and while
                // the JIT is still tiering the Vector API's reduceLanes order may differ between
                // the calls (fallback vs intrinsic - ulps apart, legally). Retry until the pair
                // agrees: settled tiers agree exactly, a real aliasing bug disagrees every time.
                // 50, not 5: on a loaded machine (seen with Spotlight indexing on a Mac) tiering
                // outlasted 5 attempts on a fresh build.
                MemorySegment out = null, alias = null;
                for (int attempt = 0; attempt < 50; attempt++) {
                    out = Oracles.f32(arena, n * m, 13);
                    MatMul.mm(
                            Oracles.q8View(weights, (long) m * k),
                            0,
                            k,
                            Oracles.f32View(input, n * k),
                            0,
                            k,
                            Oracles.f32View(out, n * m),
                            0,
                            m,
                            m,
                            n,
                            k);
                    alias = Oracles.f32(arena, n * k, 12); // same values, result written over them
                    MatMul.mm(
                            Oracles.q8View(weights, (long) m * k),
                            0,
                            k,
                            Oracles.f32View(alias, n * k),
                            0,
                            k,
                            Oracles.f32View(alias, n * k),
                            0,
                            m,
                            m,
                            n,
                            k);
                    boolean agree = true;
                    for (int i = 0; agree && i < n * m; i++)
                        agree =
                                out.getAtIndex(ValueLayout.JAVA_INT, i)
                                        == alias.getAtIndex(ValueLayout.JAVA_INT, i);
                    if (agree) break;
                }
                for (int i = 0; i < n * m; i++)
                    assertEquals(
                            out.getAtIndex(ValueLayout.JAVA_FLOAT, i),
                            alias.getAtIndex(ValueLayout.JAVA_FLOAT, i),
                            0f,
                            "m=" + m + " n=" + n + " i=" + i);
            }
        }
    }
}
