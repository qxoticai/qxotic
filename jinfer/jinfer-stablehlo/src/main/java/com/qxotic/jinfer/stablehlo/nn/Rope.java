package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.stablehlo.ir.Value;
import com.qxotic.jota.stablehlo.type.FloatType;

/**
 * Rotary position embedding. Mirrors {@code com.qxotic.jinfer.kernels.RoPE}: {@link #cosSin} is
 * {@code RoPE.fill}, {@link #neox} is {@code RoPE.applyNeox}, {@link #interleaved} is {@code
 * RoPE.applyInterleaved}.
 */
public final class Rope {

    private Rope() {}

    /**
     * A {@link RoPE.Schedule} reduced to what a program needs: {@code angle_j(p) = p · f_j}, and
     * cos/sin scaled by {@code amplitude}. Every jinfer schedule ({@code plain}, {@code
     * withFreqFactors}, {@code yarn}) is linear in the position; {@link #of} checks it.
     */
    public record Tables(float[] frequencies, float amplitude) {

        public int lanes() {
            return frequencies.length;
        }

        /** Frequencies {@code angles(1)} of {@code schedule}, checked linear at a few positions. */
        public static Tables of(RoPE.Schedule schedule, int lanes) {
            float[] f = new float[lanes];
            schedule.angles(1, f);
            float[] probe = new float[lanes];
            for (int p : new int[] {2, 3, 17, 1000, 32767}) {
                schedule.angles(p, probe);
                for (int j = 0; j < lanes; j++) {
                    double expected = (double) p * f[j];
                    if (Math.abs(probe[j] - expected) > 1e-5 * Math.abs(expected) + 1e-6) {
                        throw new IllegalArgumentException(
                                "RoPE schedule is not linear in the position: angle["
                                        + j
                                        + "]("
                                        + p
                                        + ") = "
                                        + probe[j]
                                        + ", expected "
                                        + expected);
                    }
                }
            }
            return new Tables(f, schedule.amplitude());
        }
    }

    /** cos and sin tables {@code [T, lanes]} for positions {@code [T]} (any integer type). */
    public static Value[] cosSin(HloBuilder b, Value positions, Tables tables) {
        long t = HloBuilder.dims(positions)[0];
        int lanes = tables.lanes();
        Value p = b.broadcastInDim(b.convert(positions, FloatType.F32), new long[] {0}, t, lanes);
        Value f =
                b.broadcastInDim(
                        b.constantF32(tables.frequencies(), lanes), new long[] {1}, t, lanes);
        Value angle = b.mul(p, f);
        Value cos = b.cos(angle);
        Value sin = b.sin(angle);
        if (tables.amplitude() != 1f) {
            cos = b.mulScalar(cos, tables.amplitude());
            sin = b.mulScalar(sin, tables.amplitude());
        }
        return new Value[] {cos, sin};
    }

    /**
     * NeoX (rotate-half) rotation of {@code x} {@code [T, H, hd]}: dim {@code j} pairs with {@code
     * j + lanes}; dims from {@code 2·lanes} on are left as they are (partial rotary). {@code cos},
     * {@code sin} are {@code [T, lanes]}.
     */
    public static Value neox(HloBuilder b, Value x, Value cos, Value sin) {
        long[] d = HloBuilder.dims(x);
        long lanes = HloBuilder.dims(cos)[1];
        long[] half = {d[0], d[1], lanes};
        Value c = b.broadcastInDim(cos, new long[] {0, 2}, half);
        Value s = b.broadcastInDim(sin, new long[] {0, 2}, half);
        Value x0 = b.sliceAxis(x, 2, 0, lanes);
        Value x1 = b.sliceAxis(x, 2, lanes, 2 * lanes);
        Value y0 = b.sub(b.mul(x0, c), b.mul(x1, s));
        Value y1 = b.add(b.mul(x0, s), b.mul(x1, c));
        if (2 * lanes == d[2]) {
            return b.concatenate(2, y0, y1);
        }
        return b.concatenate(2, y0, y1, b.sliceAxis(x, 2, 2 * lanes, d[2]));
    }

    /**
     * Interleaved (GPT-J) rotation of {@code x} {@code [T, H, hd]}: dims {@code 2j, 2j+1} pair up;
     * dims from {@code 2·lanes} on are left as they are.
     */
    public static Value interleaved(HloBuilder b, Value x, Value cos, Value sin) {
        long[] d = HloBuilder.dims(x);
        long lanes = HloBuilder.dims(cos)[1];
        Value rot = b.reshape(b.sliceAxis(x, 2, 0, 2 * lanes), d[0], d[1], lanes, 2);
        long[] q = {d[0], d[1], lanes, 1};
        Value x0 = b.sliceAxis(rot, 3, 0, 1);
        Value x1 = b.sliceAxis(rot, 3, 1, 2);
        Value c = b.broadcastInDim(cos, new long[] {0, 2}, q);
        Value s = b.broadcastInDim(sin, new long[] {0, 2}, q);
        Value y0 = b.sub(b.mul(x0, c), b.mul(x1, s));
        Value y1 = b.add(b.mul(x0, s), b.mul(x1, c));
        Value y = b.reshape(b.concatenate(3, y0, y1), d[0], d[1], 2 * lanes);
        if (2 * lanes == d[2]) {
            return y;
        }
        return b.concatenate(2, y, b.sliceAxis(x, 2, 2 * lanes, d[2]));
    }
}
