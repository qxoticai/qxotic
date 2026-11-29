package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertEquals;

import com.qxotic.format.gguf.GGMLType;
import com.qxotic.jinfer.Segments;
import com.qxotic.jota.DataType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import org.junit.jupiter.api.Test;

/**
 * The Java floor's byte-unpacking decode dots (n == 1) - the k-quants and the low-bit codes formats
 * - against the per-element decoders, summed in double. Runs at whatever Vector API width this JVM
 * has; the pom's vector-128, vector-256 and scalar executions cover the other lane counts, so every
 * slice/part mapping of the dots is exercised.
 */
class QuantFloorDotTest {

    @Test
    void q4k() {
        check(GGMLType.Q4_K);
    }

    @Test
    void q5k() {
        check(GGMLType.Q5_K);
    }

    @Test
    void q6k() {
        check(GGMLType.Q6_K);
    }

    @Test
    void q2_0() {
        check(GGMLType.Q2_0);
    }

    @Test
    void pq2_0() {
        check(GGMLType.PQ2_0);
    }

    @Test
    void ptq1_0() {
        check(GGMLType.PTQ1_0);
    }

    @Test
    void q4_0() {
        check(GGMLType.Q4_0);
    }

    @Test
    void q4_1() {
        check(GGMLType.Q4_1);
    }

    @Test
    void q5_0() {
        check(GGMLType.Q5_0);
    }

    @Test
    void q5_1() {
        check(GGMLType.Q5_1);
    }

    @Test
    void nvfp4() {
        check(GGMLType.NVFP4);
    }

    @Test
    void q1_0() {
        check(GGMLType.Q1_0);
    }

    @Test
    void q8_0() {
        check(GGMLType.Q8_0);
    }

    @Test
    void mxfp4() {
        check(GGMLType.MXFP4);
    }

    private static final float[] E2M1 = {
        0f, 0.5f, 1f, 1.5f, 2f, 3f, 4f, 6f, -0f, -0.5f, -1f, -1.5f, -2f, -3f, -4f, -6f
    };

    private static float decodeElement(MemorySegment w, long rowBase, int i, DataType dt) {
        if (dt == DataType.Q8_0) {
            long bo = rowBase + (long) (i / 32) * 34;
            float scale = Float.float16ToFloat(w.get(ValueLayout.JAVA_SHORT_UNALIGNED, bo));
            return scale * w.get(ValueLayout.JAVA_BYTE, bo + 2 + (i & 31));
        }
        if (dt == DataType.MXFP4) {
            long bo = rowBase + (long) (i / 32) * 17;
            int e = Byte.toUnsignedInt(w.get(ValueLayout.JAVA_BYTE, bo));
            float scale = (float) Math.scalb(1.0, e - 127);
            int lane = i & 31;
            int packed = Byte.toUnsignedInt(w.get(ValueLayout.JAVA_BYTE, bo + 1 + (lane & 15)));
            int nibble = lane < 16 ? (packed & 0xF) : (packed >>> 4);
            return scale * E2M1[nibble];
        }
        return MatMul.getLegacy(w, rowBase, i, dt);
    }

    private static void check(GGMLType type) {
        DataType dt = GGMLDataTypes.toDataType(type);
        String width =
                Segments.F_SPECIES == null ? "scalar" : Segments.F_SPECIES.vectorBitSize() + "-bit";
        try (Arena arena = Arena.ofConfined()) {
            for (int k : new int[] {256, 768}) {
                int m = 16;
                long elems = (long) m * k;
                MemorySegment w = Oracles.blockQuant(arena, type, elems, type.ordinal() + 11L);
                MemorySegment x = Oracles.f32(arena, k, 5);
                MemorySegment out = arena.allocate(4L * m, 64);
                MatMul.mmFloor(
                        Oracles.blockQuantView(w, type, elems),
                        0,
                        k,
                        Raw.f32(Oracles.f32View(x, k), "a"),
                        0,
                        k,
                        Raw.f32(Oracles.f32View(out, m), "c"),
                        0,
                        m,
                        m,
                        1,
                        k,
                        dt,
                        false);
                long rowBytes = type.byteSizeFor(k);
                for (int r = 0; r < m; r++) {
                    double expected = 0;
                    for (int i = 0; i < k; i++) {
                        expected +=
                                (double) decodeElement(w, r * rowBytes, i, dt)
                                        * x.getAtIndex(ValueLayout.JAVA_FLOAT, i);
                    }
                    float actual = out.getAtIndex(ValueLayout.JAVA_FLOAT, r);
                    assertEquals(
                            expected,
                            actual,
                            1e-4 * (1 + Math.abs(expected)),
                            type + " row " + r + " k=" + k + " at " + width);
                }
            }
        }
    }
}
