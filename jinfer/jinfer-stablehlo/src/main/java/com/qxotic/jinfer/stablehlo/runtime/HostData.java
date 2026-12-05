package com.qxotic.jinfer.stablehlo.runtime;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_INT_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_SHORT_UNALIGNED;

import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

/**
 * Dense row-major host data of the element types the exported programs use at their boundary:
 * {@code f32}, {@code f16}, {@code bf16} (weights, state) and {@code i32} (tokens, positions).
 * Little-endian, as PJRT and IREE expect on the supported hosts.
 */
public final class HostData {

    private HostData() {}

    /** Bytes per element. */
    public static int byteSize(ElementType t) {
        if (t.equals(FloatType.F32) || t.equals(IntegerType.I32)) {
            return 4;
        }
        if (t.equals(FloatType.F16) || t.equals(FloatType.BF16)) {
            return 2;
        }
        if (t.equals(IntegerType.I8)) {
            return 1;
        }
        throw new UnsupportedOperationException("element type " + t.mlir());
    }

    /** Bytes of a dense tensor of {@code type}. */
    public static long byteSize(TensorType type) {
        return Math.multiplyExact(type.numElements(), byteSize(type.elementType()));
    }

    /** {@code values} encoded as {@code t} (round to nearest even for f16 / bf16). */
    public static MemorySegment fromFloats(Arena arena, ElementType t, float[] values) {
        MemorySegment s = arena.allocate((long) values.length * byteSize(t), 64);
        if (t.equals(FloatType.F32)) {
            MemorySegment.copy(values, 0, s, JAVA_FLOAT_UNALIGNED, 0, values.length);
        } else if (t.equals(FloatType.F16)) {
            for (int i = 0; i < values.length; i++) {
                s.setAtIndex(JAVA_SHORT_UNALIGNED, i, Float.floatToFloat16(values[i]));
            }
        } else if (t.equals(FloatType.BF16)) {
            for (int i = 0; i < values.length; i++) {
                s.setAtIndex(JAVA_SHORT_UNALIGNED, i, toBf16(values[i]));
            }
        } else {
            throw new UnsupportedOperationException("float data as " + t.mlir());
        }
        return s;
    }

    /** {@code values} as {@code i32}. */
    public static MemorySegment fromInts(Arena arena, int[] values) {
        MemorySegment s = arena.allocate(Math.max(4, 4L * values.length), 64);
        MemorySegment.copy(values, 0, s, JAVA_INT_UNALIGNED, 0, values.length);
        return s.asSlice(0, 4L * values.length);
    }

    /** The elements of {@code data} (encoded as {@code t}) widened to f32. */
    public static float[] toFloats(ElementType t, MemorySegment data) {
        int n = Math.toIntExact(data.byteSize() / byteSize(t));
        float[] out = new float[n];
        if (t.equals(FloatType.F32)) {
            MemorySegment.copy(data, JAVA_FLOAT_UNALIGNED, 0, out, 0, n);
        } else if (t.equals(FloatType.F16)) {
            for (int i = 0; i < n; i++) {
                out[i] = Float.float16ToFloat(data.getAtIndex(JAVA_SHORT_UNALIGNED, i));
            }
        } else if (t.equals(FloatType.BF16)) {
            for (int i = 0; i < n; i++) {
                out[i] = Float.intBitsToFloat(data.getAtIndex(JAVA_SHORT_UNALIGNED, i) << 16);
            }
        } else {
            throw new UnsupportedOperationException("float data as " + t.mlir());
        }
        return out;
    }

    /** f32 → bf16 bits, round to nearest even; NaN stays NaN. */
    public static short toBf16(float f) {
        int bits = Float.floatToRawIntBits(f);
        if (Float.isNaN(f)) {
            return (short) ((bits >>> 16) | 0x40);
        }
        int rounding = 0x7fff + ((bits >>> 16) & 1);
        return (short) ((bits + rounding) >>> 16);
    }
}
