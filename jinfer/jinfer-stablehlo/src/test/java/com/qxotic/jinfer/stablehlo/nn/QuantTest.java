package com.qxotic.jinfer.stablehlo.nn;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.stablehlo.build.HloFunction;
import com.qxotic.jinfer.stablehlo.build.HloModule;
import com.qxotic.jinfer.stablehlo.testing.Hlo;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.interpret.Tensor;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

/**
 * Plan §4.2: every in-program decoder against {@code Convert.copyToF32} on random blocks, bit for
 * bit (interpreter, f32).
 */
public class QuantTest {

    /** Random blocks whose f16 fields are finite scales of either sign. */
    public static byte[] randomBlocks(Quant.Format f, long blocks, Random r) {
        return randomBlocks(f, blocks, r, Float.NaN);
    }

    /**
     * Random blocks; with a finite {@code magnitude}, block scales are set so the decoded values
     * stay within about {@code ±magnitude}.
     */
    public static byte[] randomBlocks(Quant.Format f, long blocks, Random r, float magnitude) {
        float range =
                switch (f) {
                    case Q8_0 -> 127f;
                    case Q4_K -> 63f * 15;
                    case Q5_K -> 63f * 31;
                    case Q6_K -> 127f * 32;
                    default -> 1f;
                };
        byte[] q = new byte[Math.toIntExact(blocks * f.blockBytes())];
        r.nextBytes(q);
        int[] halves =
                switch (f) {
                    case Q8_0 -> new int[] {0};
                    case Q4_K, Q5_K -> new int[] {0, 2};
                    case Q6_K -> new int[] {208};
                    default -> new int[0];
                };
        for (long blk = 0; blk < blocks; blk++) {
            for (int at : halves) {
                float scale =
                        Float.isNaN(magnitude)
                                ? (r.nextFloat() * 0.05f + 1e-4f) * (r.nextBoolean() ? 1 : -1)
                                : magnitude
                                        / range
                                        * (0.5f + 0.5f * r.nextFloat())
                                        * (at == 2 ? 0.5f : 1f);
                short h = Float.floatToFloat16(scale);
                int p = Math.toIntExact(blk * f.blockBytes() + at);
                q[p] = (byte) h;
                q[p + 1] = (byte) (h >> 8);
            }
        }
        return q;
    }

    public static DataType dataType(Quant.Format f) {
        return switch (f) {
            case Q8_0 -> DataType.Q8_0;
            case Q4_K -> DataType.Q4_K;
            case Q5_K -> DataType.Q5_K;
            case Q6_K -> DataType.Q6_K;
            default -> throw new IllegalArgumentException(f.name());
        };
    }

    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q8_0", "Q4_K", "Q5_K", "Q6_K"})
    void dequantIsBitExact(Quant.Format f) {
        long[] logical = {2, 3, 2L * f.elementsPerBlock()};
        long n = logical[0] * logical[1] * logical[2];
        long blocks = n / f.elementsPerBlock();
        byte[] raw = randomBlocks(f, blocks, new Random(f.ordinal() * 31L + 7));

        TensorType st = Quant.storage(f, logical);
        HloModule m = new HloModule();
        HloFunction fn = m.function("main");
        fn.returns(Quant.dequant(fn.body(), f, fn.arg("w", st)));
        Program p = m.build();
        Hlo.assertVerifies(p);
        Hlo.assertRoundTrips(p);
        Object out = Hlo.run(p, "main", Tensor.of(new DenseElementsAttr(st, raw, false))).get(0);
        assertArrayEquals(logical, ((Tensor) out).type().dims());
        float[] actual = Hlo.toFloats(out);

        float[] expected = new float[Math.toIntExact(n)];
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment src = arena.allocate(raw.length, 64).copyFrom(MemorySegment.ofArray(raw));
            MemorySegment dst = arena.allocate(4 * n, 64);
            MemoryView<MemorySegment> sv = Views.wrap(src, dataType(f), Shape.flat(blocks));
            MemoryView<MemorySegment> dv = Views.wrap(dst, DataType.FP32, Shape.flat(n));
            Convert.copyToF32(sv, 0, dv, 0, Math.toIntExact(n));
            MemorySegment.copy(
                    dst, java.lang.foreign.ValueLayout.JAVA_FLOAT, 0, expected, 0, expected.length);
        }
        int[] e = new int[expected.length], a = new int[actual.length];
        for (int i = 0; i < e.length; i++) {
            e[i] = Float.floatToIntBits(expected[i]);
            a[i] = Float.floatToIntBits(actual[i]);
        }
        if (!Arrays.equals(e, a)) {
            for (int i = 0; i < e.length; i++) {
                assertEquals(expected[i], actual[i], f + " element " + i);
            }
        }
    }

    @ParameterizedTest
    @EnumSource(
            value = Quant.Format.class,
            names = {"Q8_0", "Q4_K", "Q5_K", "Q6_K"})
    void storageKeepsTheGgufBytes(Quant.Format f) {
        TensorType t = Quant.storage(f, 5, 4L * f.elementsPerBlock());
        assertArrayEquals(new long[] {5, 4, f.blockBytes()}, t.dims());
    }
}
