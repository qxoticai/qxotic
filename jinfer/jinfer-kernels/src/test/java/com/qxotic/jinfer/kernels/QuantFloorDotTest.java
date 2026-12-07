package com.qxotic.jinfer.kernels;

import static org.junit.jupiter.api.Assertions.assertEquals;

import com.qxotic.format.gguf.GGMLType;
import com.qxotic.jinfer.Segments;
import com.qxotic.jinfer.Views;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Random;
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

    /**
     * PTQ1_0 against blocks packed by a port of the fork's {@code quantize_row_ptq1_0_ref}, so the
     * element and digit order are checked without MatMul's own per-element decoder: the dot must
     * equal sum(trit * d * x) for the trits that went in. Rows 0 and 1 are all +1 and all -1 (the
     * extreme bytes 255 and 0).
     */
    @Test
    void ptq1_0MatchesTheForksEncoder() {
        String width =
                Segments.F_SPECIES == null ? "scalar" : Segments.F_SPECIES.vectorBitSize() + "-bit";
        Random rng = new Random(29);
        try (Arena arena = Arena.ofConfined()) {
            for (int k : new int[] {128, 768}) {
                int m = 8, blocks = k / 128;
                int[][] trits = new int[m][k];
                float[][] scales = new float[m][blocks];
                MemorySegment w = arena.allocate((long) m * blocks * 28, 64);
                for (int r = 0; r < m; r++) {
                    for (int i = 0; i < k; i++)
                        trits[r][i] = r == 0 ? 1 : r == 1 ? -1 : rng.nextInt(3) - 1;
                    for (int b = 0; b < blocks; b++) {
                        scales[r][b] = (float) Math.scalb(1.0, -rng.nextInt(7)); // exact in f16
                        encodePtq1_0(trits[r], b * 128, scales[r][b], w, (r * blocks + b) * 28L);
                    }
                }
                MemorySegment x = Oracles.f32(arena, k, 31);
                MemorySegment out = arena.allocate(4L * m, 64);
                MatMul.mmFloor(
                        Oracles.blockQuantView(w, GGMLType.PTQ1_0, (long) m * k),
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
                        DataType.PTQ1_0,
                        false);
                for (int r = 0; r < m; r++) {
                    double expected = 0;
                    for (int i = 0; i < k; i++)
                        expected +=
                                (double) trits[r][i]
                                        * scales[r][i / 128]
                                        * x.getAtIndex(ValueLayout.JAVA_FLOAT, i);
                    assertEquals(
                            expected,
                            out.getAtIndex(ValueLayout.JAVA_FLOAT, r),
                            1e-4 * (1 + Math.abs(expected)),
                            "PTQ1_0 row " + r + " k=" + k + " at " + width);
                }
            }
        }
    }

    /**
     * One block, as the fork's quantize_row_ptq1_0_ref packs it: stages of 16 and 8 qs bytes hold
     * elements m + n * c (5 trits, the first most significant), then 2 qh bytes hold elements 120 +
     * h + 2n (4 trits, shifted up one digit); each byte is ceil(q * 256 / 243). The f16 scale is
     * last.
     */
    private static void encodePtq1_0(int[] trits, int at, float d, MemorySegment w, long bo) {
        int j = 0, e = at;
        for (int c : new int[] {16, 8}) {
            for (int m = 0; m < c; m++) {
                int q = 0;
                for (int n = 0; n < 5; n++) q = q * 3 + trits[e + m + n * c] + 1;
                w.set(ValueLayout.JAVA_BYTE, bo + j + m, (byte) ((q * 256 + 242) / 243));
            }
            j += c;
            e += 5 * c;
        }
        for (int h = 0; h < 2; h++) {
            int q = 0;
            for (int n = 0; n < 4; n++) q = q * 3 + trits[e + h + 2 * n] + 1;
            w.set(ValueLayout.JAVA_BYTE, bo + 24 + h, (byte) ((q * 3 * 256 + 242) / 243));
        }
        w.set(ValueLayout.JAVA_SHORT_UNALIGNED, bo + 26, Float.floatToFloat16(d));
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

    @Test
    void iq4_nl() {
        check(GGMLType.IQ4_NL);
    }

    @Test
    void iq4NlDequantizesAndGathersAllNibbleCodes() {
        byte[] expectedTable = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        float scale = 0.5f;
        try (Arena arena = Arena.ofConfined()) {
            // Two rows x 32 elements (2 blocks of 18 bytes): block 0 covers nibbles 0..15 in
            // lower/upper halves, block 1 uses reverse codes and a second scale.
            MemorySegment wSeg = arena.allocate(36, 64);
            wSeg.set(ValueLayout.JAVA_SHORT_UNALIGNED, 0, Float.floatToFloat16(scale));
            for (int lane = 0; lane < 16; lane++) {
                int lo = lane;
                int hi = (lane + 1) & 0xF;
                wSeg.set(ValueLayout.JAVA_BYTE, 2 + lane, (byte) (lo | (hi << 4)));
            }
            float scale1 = -0.25f;
            wSeg.set(ValueLayout.JAVA_SHORT_UNALIGNED, 18, Float.floatToFloat16(scale1));
            for (int lane = 0; lane < 16; lane++) {
                int lo = 15 - lane;
                int hi = lane;
                wSeg.set(ValueLayout.JAVA_BYTE, 20 + lane, (byte) (lo | (hi << 4)));
            }
            var table = Views.wrap(wSeg, DataType.IQ4_NL, Shape.flat(2, 1));
            MemorySegment dstSeg = arena.allocate(32L * Float.BYTES, 64);
            var dst = Oracles.f32View(dstSeg, 32);

            Convert.copyToF32(table, 0, dst, 0, 32);
            for (int i = 0; i < 32; i++) {
                int code = i < 16 ? i : ((i - 16 + 1) & 0xF);
                assertEquals(
                        expectedTable[code] * scale, dstSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i));
            }

            MemorySegment gSeg = arena.allocate(64L * Float.BYTES, 64);
            var gDst = Oracles.f32View(gSeg, 64);
            Convert.gatherToF32(table, new int[] {1, 0}, 0, 2, gDst, 0, 32);
            for (int i = 0; i < 32; i++) {
                int code = i < 16 ? (15 - i) : (i - 16);
                assertEquals(
                        expectedTable[code] * scale1, gSeg.getAtIndex(ValueLayout.JAVA_FLOAT, i));
            }
            for (int i = 0; i < 32; i++) {
                int code = i < 16 ? i : ((i - 16 + 1) & 0xF);
                assertEquals(
                        expectedTable[code] * scale,
                        gSeg.getAtIndex(ValueLayout.JAVA_FLOAT, 32 + i));
            }
        }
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
