package com.qxotic.jinfer.stablehlo.nn;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jota.stablehlo.ir.Value;

/**
 * Folded Hadamard rotations (Prism checkpoints). Mirrors {@code models.qwen35.Hadamard}: {@code
 * forward} is {@code H·(D·x)} per block of {@code block} elements of each row, {@code inverse} is
 * {@code D·(H·z)}; {@code factor} is {@code D}'s signs times {@code 1/sqrt(block)} per element of
 * the row. {@code H} is the unnormalized Sylvester Walsh-Hadamard transform, emitted as {@code
 * log2(block)} butterfly stages ({@code a+b, a−b} over pairs {@code h} apart), the order of the
 * Java scalar path.
 */
public final class Hadamard {

    private Hadamard() {}

    /** {@code H·(D·x)} over the last axis ({@code W}) of {@code x} (f32). */
    public static Value forward(HloBuilder b, Value x, float[] factor, int block) {
        long[] d = HloBuilder.dims(x);
        return b.reshape(rotate(b, scale(b, rows(b, x), factor), block), d);
    }

    /** {@code D·(H·z)} over the last axis ({@code W}) of {@code z} (f32). */
    public static Value inverse(HloBuilder b, Value z, float[] factor, int block) {
        long[] d = HloBuilder.dims(z);
        return b.reshape(scale(b, rotate(b, rows(b, z), block), factor), d);
    }

    /** {@code x} as {@code [rows, W]}. */
    private static Value rows(HloBuilder b, Value x) {
        long[] d = HloBuilder.dims(x);
        long w = d[d.length - 1];
        return b.reshape(x, HloBuilder.type(x).numElements() / w, w);
    }

    /**
     * {@link #forward} of a Gated DeltaNet output whose value heads come tiled {@code [rep, nk,
     * hd]} (row-major, {@code hd} fastest) while the fold used the grouped order {@code [nk, rep,
     * hd]}: regrouped first ({@code Hadamard.forwardDeltaOut}).
     */
    public static Value forwardGrouped(
            HloBuilder b,
            Value x,
            float[] factor,
            int block,
            int headDim,
            int keyHeads,
            int repeats) {
        long[] d = HloBuilder.dims(x);
        long w = d[d.length - 1], t = HloBuilder.type(x).numElements() / w;
        Value tiled = b.reshape(x, t, repeats, keyHeads, headDim);
        Value grouped = b.reshape(b.transpose(tiled, 0, 2, 1, 3), d);
        return forward(b, grouped, factor, block);
    }

    private static Value scale(HloBuilder b, Value x, float[] factor) {
        long[] d = HloBuilder.dims(x);
        if (factor.length != d[1]) {
            throw new IllegalArgumentException(factor.length + " factors for width " + d[1]);
        }
        Value f = b.constantF32(factor, factor.length);
        return b.mul(x, b.broadcastInDim(f, new long[] {1}, d));
    }

    /** The unnormalized transform of every {@code block} of every row. */
    private static Value rotate(HloBuilder b, Value x, int block) {
        long[] d = HloBuilder.dims(x);
        long t = d[0], w = d[1];
        if (block <= 0 || (block & (block - 1)) != 0 || w % block != 0) {
            throw new IllegalArgumentException("block " + block + " for width " + w);
        }
        long groups = t * (w / block);
        Value y = x;
        for (int h = 1; h < block; h <<= 1) {
            Value pairs = b.reshape(y, groups, block / (2L * h), 2, h);
            Value a = b.sliceAxis(pairs, 2, 0, 1);
            Value c = b.sliceAxis(pairs, 2, 1, 2);
            y = b.concatenate(2, b.add(a, c), b.sub(a, c));
        }
        return b.reshape(y, t, w);
    }
}
