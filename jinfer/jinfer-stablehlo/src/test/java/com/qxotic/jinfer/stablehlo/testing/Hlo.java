package com.qxotic.jinfer.stablehlo.testing;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Views;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.attr.DenseElementsAttr;
import com.qxotic.jota.stablehlo.interpret.Interpreter;
import com.qxotic.jota.stablehlo.interpret.Tensor;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.ir.StructuralEquality;
import com.qxotic.jota.stablehlo.portable.PortableArtifact;
import com.qxotic.jota.stablehlo.portable.StableHloVersion;
import com.qxotic.jota.stablehlo.text.MlirParser;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import com.qxotic.jota.stablehlo.verify.Diagnostic;
import com.qxotic.jota.stablehlo.verify.Verifier;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Test support: host values for the StableHLO {@link Interpreter}, kernel views, and the checks
 * every exported program must pass.
 */
public final class Hlo {

    private Hlo() {}

    // ------------------------------------------------------------ interpreter tensors

    public static Tensor f32(float[] values, long... dims) {
        return floats(FloatType.F32, values, dims);
    }

    public static Tensor f16(float[] values, long... dims) {
        return floats(FloatType.F16, values, dims);
    }

    public static Tensor floats(ElementType type, float[] values, long... dims) {
        TensorType t = TensorType.of(type, dims);
        FloatType ft = (FloatType) type;
        int bytes = ft.storageBytes();
        ByteBuffer bb = ByteBuffer.allocate(values.length * bytes).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : values) {
            long bits = ft.format().encode(v);
            switch (bytes) {
                case 2 -> bb.putShort((short) bits);
                case 4 -> bb.putInt((int) bits);
                case 8 -> bb.putLong(bits);
                default -> throw new IllegalArgumentException(type.toString());
            }
        }
        return Tensor.of(new DenseElementsAttr(t, bb.array(), false));
    }

    public static Tensor i32(int[] values, long... dims) {
        TensorType t = TensorType.of(IntegerType.I32, dims);
        ByteBuffer bb = ByteBuffer.allocate(values.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int v : values) {
            bb.putInt(v);
        }
        return Tensor.of(new DenseElementsAttr(t, bb.array(), false));
    }

    public static Tensor i32(int scalar) {
        return i32(new int[] {scalar});
    }

    /** The elements of an interpreter result, as floats. */
    public static float[] toFloats(Object tensor) {
        DenseElementsAttr d = ((Tensor) tensor).toDense();
        float[] out = new float[Math.toIntExact(d.numElements())];
        for (int i = 0; i < out.length; i++) {
            out[i] = (float) d.getDouble(i);
        }
        return out;
    }

    /** Verifies {@code p} (no diagnostic allowed), then interprets {@code function}. */
    public static List<Object> run(Program p, String function, Object... args) {
        assertVerifies(p);
        return Interpreter.run(p, function, List.of(args));
    }

    // ------------------------------------------------------------ program checks

    public static void assertVerifies(Program p) {
        List<Diagnostic> diagnostics = Verifier.verify(p);
        assertTrue(diagnostics.isEmpty(), () -> diagnostics + "\n" + MlirPrinter.print(p));
    }

    /** Pretty text, generic text and portable artifacts read back to the same program. */
    public static void assertRoundTrips(Program p) {
        String text = MlirPrinter.print(p);
        assertEquals(
                java.util.Optional.empty(),
                StructuralEquality.diff(p, MlirParser.parse(text)),
                () -> "pretty text:\n" + text);
        assertEquals(
                java.util.Optional.empty(),
                StructuralEquality.diff(p, MlirParser.parse(MlirPrinter.printGeneric(p))),
                "generic text");
        for (StableHloVersion v :
                List.of(StableHloVersion.parse("1.0.0"), StableHloVersion.CURRENT)) {
            byte[] artifact = PortableArtifact.serialize(p, v);
            assertEquals(
                    java.util.Optional.empty(),
                    StructuralEquality.diff(p, PortableArtifact.deserialize(artifact)),
                    "portable artifact " + v);
        }
    }

    // ------------------------------------------------------------ kernel side

    /** A dense F32 view {@code dims} holding {@code values}. */
    public static MemoryView<MemorySegment> view(
            MemoryAllocator<MemorySegment> memory, float[] values, long... dims) {
        MemoryView<MemorySegment> v = Views.allocateF32(memory, dims);
        Views.copyFromArray(v, 0, values, 0, values.length, "test");
        return v;
    }

    /** The elements of a dense F16 view, as floats. */
    public static float[] f16ToFloats(MemoryView<MemorySegment> f16) {
        int n = Math.toIntExact(f16.shape().size());
        MemorySegment base = f16.memory().base();
        float[] out = new float[n];
        for (int i = 0; i < n; i++) {
            out[i] =
                    Float.float16ToFloat(
                            base.get(
                                    java.lang.foreign.ValueLayout.JAVA_SHORT_UNALIGNED,
                                    f16.byteOffset() + 2L * i));
        }
        return out;
    }

    public static float[] random(Random r, int n, float scale) {
        float[] a = new float[n];
        for (int i = 0; i < n; i++) {
            a[i] = (float) (r.nextGaussian() * scale);
        }
        return a;
    }

    /** Max |a−b| over the elements. */
    public static double maxAbsErr(float[] expected, float[] actual) {
        double worst = 0;
        for (int i = 0; i < expected.length; i++) {
            worst = Math.max(worst, Math.abs(expected[i] - actual[i]));
        }
        return worst;
    }

    /** Max |a−b| / max(|a|, 1e-3) over the elements: the worst relative error, for reports. */
    public static double maxRelErr(float[] expected, float[] actual) {
        double worst = 0;
        for (int i = 0; i < expected.length; i++) {
            worst =
                    Math.max(
                            worst,
                            Math.abs(expected[i] - actual[i])
                                    / Math.max(Math.abs(expected[i]), 1e-3));
        }
        return worst;
    }

    /** Max |a−b| ≤ atol + rtol·|b| element-wise, with the first offending index in the message. */
    public static void assertClose(float[] expected, float[] actual, double atol, double rtol) {
        assertEquals(expected.length, actual.length, "length");
        double worst = 0;
        int at = -1;
        for (int i = 0; i < expected.length; i++) {
            double err = Math.abs(expected[i] - actual[i]);
            double bound = atol + rtol * Math.abs(expected[i]);
            if (!(err <= bound) && (at < 0 || err > worst)) {
                worst = err;
                at = i;
            }
        }
        if (at >= 0) {
            int idx = at;
            throw new AssertionError(
                    "mismatch at "
                            + idx
                            + ": expected "
                            + expected[idx]
                            + " but was "
                            + actual[idx]
                            + " (max err "
                            + worst
                            + ")\nexpected head "
                            + Arrays.toString(Arrays.copyOf(expected, Math.min(8, expected.length)))
                            + "\nactual   head "
                            + Arrays.toString(Arrays.copyOf(actual, Math.min(8, actual.length))));
        }
    }
}
