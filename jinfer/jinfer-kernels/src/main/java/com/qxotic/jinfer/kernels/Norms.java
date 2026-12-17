package com.qxotic.jinfer.kernels;

import static com.qxotic.jinfer.Segments.D_SPECIES;
import static com.qxotic.jinfer.Segments.F_SPECIES;
import static com.qxotic.jinfer.Segments.USE_VECTOR_API;
import static com.qxotic.jinfer.Segments.readFloat;
import static com.qxotic.jinfer.Segments.writeFloat;

import com.oracle.svm.shared.AlwaysInline;
import com.qxotic.jinfer.Parallel;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.nio.ByteOrder;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;

/**
 * Normalization kernels over views. All operands are dense FP32 (checked at entry via {@link
 * Raw#f32}); {@code USE_VECTOR_API=false} selects the scalar path with the same math.
 */
public final class Norms {
    private Norms() {}

    /**
     * RMS normalization: {@code out = weight * x / sqrt(mean(x^2) + eps)} over {@code size}
     * contiguous lanes.
     */
    public static void rmsnorm(
            MemoryView<MemorySegment> out,
            long outOffset,
            MemoryView<MemorySegment> x,
            long xOffset,
            MemoryView<MemorySegment> weight,
            int size,
            float rmsNormEps) {
        Raw o = Raw.f32(out, "out");
        Raw xv = Raw.f32(x, "x");
        Raw w = Raw.f32(weight, "weight");
        long xBase = xv.vbase() + xOffset * Float.BYTES;
        float ss =
                USE_VECTOR_API
                        ? sumOfSquaresVec(xv.vseg(), xBase, size)
                        : sumOfSquaresScalar(xv.vseg(), xBase, size);
        float scale = (float) (1.0 / Math.sqrt(ss / size + rmsNormEps));
        scaleByWeightRaw(
                o.vseg(),
                o.vbase() + outOffset * Float.BYTES,
                xv.vseg(),
                xBase,
                w.vseg(),
                w.vbase(),
                size,
                scale);
        Reference.reachabilityFence(out);
        Reference.reachabilityFence(x);
        Reference.reachabilityFence(weight);
    }

    /**
     * ggml-compatible RMSNorm: FP32 products accumulated serially in FP64, then an FP32 scale and
     * {@code (x * scale) * weight}. The reduction stays serial for reference parity; the
     * independent output lanes use SIMD when available.
     */
    public static void rmsnormGgml(
            MemoryView<MemorySegment> out,
            long outOffset,
            MemoryView<MemorySegment> x,
            long xOffset,
            MemoryView<MemorySegment> weight,
            int size,
            float rmsNormEps) {
        Raw o = Raw.f32(out, "out");
        Raw xv = Raw.f32(x, "x");
        Raw w = Raw.f32(weight, "weight");
        long xBase = xv.vbase() + xOffset * Float.BYTES;
        long oBase = o.vbase() + outOffset * Float.BYTES;
        long wBase = w.vbase();
        double sum = 0;
        int upperBound = USE_VECTOR_API ? F_SPECIES.loopBound(size) : 0;
        int i = 0;
        if (upperBound > 0) {
            int len = F_SPECIES.length();
            DoubleVector acc0 = DoubleVector.zero(D_SPECIES);
            DoubleVector acc1 = DoubleVector.zero(D_SPECIES);
            for (; i < upperBound; i += len) {
                FloatVector v = loadVec(xv.vseg(), xBase + (long) i * Float.BYTES);
                FloatVector sq = v.mul(v);
                acc0 = acc0.add(sq.convertShape(VectorOperators.F2D, D_SPECIES, 0));
                acc1 = acc1.add(sq.convertShape(VectorOperators.F2D, D_SPECIES, 1));
            }
            sum = acc0.add(acc1).reduceLanes(VectorOperators.ADD);
        }
        for (; i < size; i++) {
            float value = readFloat(xv.vseg(), xBase + (long) i * Float.BYTES);
            sum += (double) (value * value);
        }
        float mean = (float) (sum / size);
        float scale = 1f / (float) Math.sqrt(mean + rmsNormEps);
        i = 0;
        if (upperBound > 0) {
            FloatVector scaleVector = FloatVector.broadcast(F_SPECIES, scale);
            for (; i < upperBound; i += F_SPECIES.length()) {
                long byteOff = (long) i * Float.BYTES;
                loadVec(xv.vseg(), xBase + byteOff)
                        .mul(scaleVector)
                        .mul(loadVec(w.vseg(), wBase + byteOff))
                        .intoMemorySegment(o.vseg(), oBase + byteOff, ByteOrder.LITTLE_ENDIAN);
            }
        }
        for (; i < size; i++) {
            long byteOff = (long) i * Float.BYTES;
            float normalized = readFloat(xv.vseg(), xBase + byteOff) * scale;
            writeFloat(
                    o.vseg(), oBase + byteOff, normalized * readFloat(w.vseg(), wBase + byteOff));
        }
        Reference.reachabilityFence(out);
        Reference.reachabilityFence(x);
        Reference.reachabilityFence(weight);
    }

    /**
     * Per-row {@link #rmsnorm} over {@code rows} rows of {@code rowDim} lanes ({@code out == x} for
     * in-place post-norms) - the pre/post-norm idiom of a transformer block, shared by every model
     * port so none of them re-rolls the row loop.
     */
    public static void rmsnormRows(
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> x,
            MemoryView<MemorySegment> weight,
            int rows,
            int rowDim,
            float rmsNormEps) {
        if ((long) rows * rowDim <= 16_384) {
            for (int r = 0; r < rows; r++)
                rmsnorm(out, (long) r * rowDim, x, (long) r * rowDim, weight, rowDim, rmsNormEps);
            return;
        }
        Parallel.forLoop(
                rows,
                r ->
                        rmsnorm(
                                out,
                                (long) r * rowDim,
                                x,
                                (long) r * rowDim,
                                weight,
                                rowDim,
                                rmsNormEps));
    }

    /** Per-row {@link #rmsnormGgml} over the live row prefix. */
    public static void rmsnormRowsGgml(
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> x,
            MemoryView<MemorySegment> weight,
            int rows,
            int rowDim,
            float rmsNormEps) {
        if ((long) rows * rowDim <= 16_384) {
            for (int r = 0; r < rows; r++)
                rmsnormGgml(
                        out, (long) r * rowDim, x, (long) r * rowDim, weight, rowDim, rmsNormEps);
            return;
        }
        Parallel.forLoop(
                rows,
                r ->
                        rmsnormGgml(
                                out,
                                (long) r * rowDim,
                                x,
                                (long) r * rowDim,
                                weight,
                                rowDim,
                                rmsNormEps));
    }

    /**
     * Sum of squares of {@code size} contiguous lanes from {@code xOffset} (shared rms-scale
     * derivation).
     */
    public static float sumOfSquares(MemoryView<MemorySegment> x, long xOffset, int size) {
        Raw xv = Raw.f32(x, "x");
        long xBase = xv.vbase() + xOffset * Float.BYTES;
        float result =
                USE_VECTOR_API
                        ? sumOfSquaresVec(xv.vseg(), xBase, size)
                        : sumOfSquaresScalar(xv.vseg(), xBase, size);
        Reference.reachabilityFence(x);
        return result;
    }

    /**
     * {@code out = weight * scale * x} over {@code size} lanes - the apply half of {@link #rmsnorm}
     * with a caller-supplied {@code scale}.
     */
    public static void scaleByWeight(
            MemoryView<MemorySegment> out,
            long outOffset,
            MemoryView<MemorySegment> x,
            long xOffset,
            MemoryView<MemorySegment> weight,
            int size,
            float scale) {
        Raw o = Raw.f32(out, "out");
        Raw xv = Raw.f32(x, "x");
        Raw w = Raw.f32(weight, "weight");
        scaleByWeightRaw(
                o.vseg(),
                o.vbase() + outOffset * Float.BYTES,
                xv.vseg(),
                xv.vbase() + xOffset * Float.BYTES,
                w.vseg(),
                w.vbase(),
                size,
                scale);
        Reference.reachabilityFence(out);
        Reference.reachabilityFence(x);
        Reference.reachabilityFence(weight);
    }

    /**
     * Bare RMS norm (normalize to unit RMS, no learned weights). {@code out} may be {@code x} (the
     * common in-place case never copies).
     */
    public static void rmsnormNoWeight(
            MemoryView<MemorySegment> out,
            long outOffset,
            MemoryView<MemorySegment> x,
            long xOffset,
            int size,
            float eps) {
        float rms = (float) Math.sqrt(sumOfSquares(x, xOffset, size) / size + eps);
        if (out != x || outOffset != xOffset) Convert.copyF32(x, xOffset, out, outOffset, size);
        Ops.divideInPlace(out, outOffset, size, rms);
    }

    /**
     * Layer normalization: {@code out = gamma * (x - mean) / sqrt(variance + eps) + beta} over
     * {@code size} contiguous lanes; the variance is two-pass (centered), stable for large means.
     * {@code out} and {@code x} may be the same span.
     */
    public static void layerNorm(
            MemoryView<MemorySegment> out,
            long outOffset,
            MemoryView<MemorySegment> x,
            long xOffset,
            MemoryView<MemorySegment> gamma,
            MemoryView<MemorySegment> beta,
            int size,
            float eps) {
        Raw o = Raw.f32(out, "out");
        Raw xv = Raw.f32(x, "x");
        Raw g = Raw.f32(gamma, "gamma");
        Raw b = Raw.f32(beta, "beta");
        long xBase = xv.vbase() + xOffset * Float.BYTES;
        long oBase = o.vbase() + outOffset * Float.BYTES;
        long gBase = g.vbase();
        long bBase = b.vbase();

        float mean =
                (USE_VECTOR_API
                                ? sumVec(xv.vseg(), xBase, size)
                                : sumScalar(xv.vseg(), xBase, size))
                        / size;
        float variance =
                USE_VECTOR_API
                        ? sumSquaredDiffVec(xv.vseg(), xBase, size, mean)
                        : sumSquaredDiffScalar(xv.vseg(), xBase, size, mean);
        float inv = (float) (1.0 / Math.sqrt(variance / size + eps));

        int i = 0;
        if (USE_VECTOR_API) {
            int upperBound = F_SPECIES.loopBound(size);
            if (upperBound > 0) {
                FloatVector means = FloatVector.broadcast(F_SPECIES, mean);
                FloatVector invs = FloatVector.broadcast(F_SPECIES, inv);
                for (; i < upperBound; i += F_SPECIES.length()) {
                    long byteOff = (long) i * Float.BYTES;
                    loadVec(xv.vseg(), xBase + byteOff)
                            .sub(means)
                            .mul(invs)
                            .mul(loadVec(g.vseg(), gBase + byteOff))
                            .add(loadVec(b.vseg(), bBase + byteOff))
                            .intoMemorySegment(o.vseg(), oBase + byteOff, ByteOrder.LITTLE_ENDIAN);
                }
            }
        }
        for (; i < size; i++) {
            long byteOff = (long) i * Float.BYTES;
            writeFloat(
                    o.vseg(),
                    oBase + byteOff,
                    (readFloat(xv.vseg(), xBase + byteOff) - mean)
                                    * inv
                                    * readFloat(g.vseg(), gBase + byteOff)
                            + readFloat(b.vseg(), bBase + byteOff));
        }
        Reference.reachabilityFence(out);
        Reference.reachabilityFence(x);
        Reference.reachabilityFence(gamma);
        Reference.reachabilityFence(beta);
    }

    /**
     * Per-row {@link #layerNorm} over {@code rows} rows of {@code rowDim} lanes ({@code out == x}
     * for in-place norms), rows in parallel - the {@link #rmsnormRows} idiom.
     */
    public static void layerNormRows(
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> x,
            MemoryView<MemorySegment> gamma,
            MemoryView<MemorySegment> beta,
            int rows,
            int rowDim,
            float eps) {
        Parallel.forLoop(
                rows,
                r ->
                        layerNorm(
                                out,
                                (long) r * rowDim,
                                x,
                                (long) r * rowDim,
                                gamma,
                                beta,
                                rowDim,
                                eps));
    }

    /**
     * In-place LayerNorm and ReLU across channels of channel-major {@code [channel][position]}
     * data. There is a learned weight and no bias.
     */
    public static void layerNormChannelsReluInPlace(
            MemoryView<MemorySegment> x,
            MemoryView<MemorySegment> weight,
            int channels,
            int positions,
            float eps) {
        Raw xv = Raw.f32(x, "x");
        Raw w = Raw.f32(weight, "weight");
        try {
            Parallel.forLoop(
                    0,
                    positions,
                    p -> {
                        double mean = 0;
                        for (int c = 0; c < channels; c++) {
                            mean +=
                                    readFloat(
                                            xv.vseg(),
                                            xv.vbase() + ((long) c * positions + p) * Float.BYTES);
                        }
                        mean /= channels;
                        double variance = 0;
                        for (int c = 0; c < channels; c++) {
                            double d =
                                    readFloat(
                                                    xv.vseg(),
                                                    xv.vbase()
                                                            + ((long) c * positions + p)
                                                                    * Float.BYTES)
                                            - mean;
                            variance += d * d;
                        }
                        float inv = (float) (1.0 / Math.sqrt(variance / channels + eps));
                        for (int c = 0; c < channels; c++) {
                            long at = xv.vbase() + ((long) c * positions + p) * Float.BYTES;
                            float normalized =
                                    (float) ((readFloat(xv.vseg(), at) - mean) * inv)
                                            * readFloat(
                                                    w.vseg(), w.vbase() + (long) c * Float.BYTES);
                            writeFloat(xv.vseg(), at, Math.max(0f, normalized));
                        }
                    });
        } finally {
            Reference.reachabilityFence(x);
            Reference.reachabilityFence(weight);
        }
    }

    // === Vector & scalar reduction and apply helpers ===

    @AlwaysInline("hot Vector API load: a FloatVector must not cross a call in the image")
    private static FloatVector loadVec(MemorySegment seg, long byteOffset) {
        return FloatVector.fromMemorySegment(F_SPECIES, seg, byteOffset, ByteOrder.LITTLE_ENDIAN);
    }

    /** 4-way unrolled sum of squares to break the loop-carried FMA latency dependency chain. */
    private static float sumOfSquaresVec(MemorySegment seg, long base, int size) {
        int len = F_SPECIES.length();
        int step = len * 4;
        int unrollBound = size & ~(step - 1);
        int upperBound = F_SPECIES.loopBound(size);
        float ss = 0f;
        int i = 0;
        if (upperBound > 0) {
            FloatVector acc;
            if (unrollBound > 0) {
                FloatVector acc0 = FloatVector.zero(F_SPECIES);
                FloatVector acc1 = FloatVector.zero(F_SPECIES);
                FloatVector acc2 = FloatVector.zero(F_SPECIES);
                FloatVector acc3 = FloatVector.zero(F_SPECIES);
                long stride = (long) len * Float.BYTES;
                for (; i < unrollBound; i += step) {
                    long off = base + (long) i * Float.BYTES;
                    var x0 = loadVec(seg, off);
                    var x1 = loadVec(seg, off + stride);
                    var x2 = loadVec(seg, off + 2 * stride);
                    var x3 = loadVec(seg, off + 3 * stride);
                    acc0 = x0.fma(x0, acc0);
                    acc1 = x1.fma(x1, acc1);
                    acc2 = x2.fma(x2, acc2);
                    acc3 = x3.fma(x3, acc3);
                }
                acc = acc0.add(acc1).add(acc2.add(acc3));
            } else {
                acc = FloatVector.zero(F_SPECIES);
            }
            for (; i < upperBound; i += len) {
                var xvv = loadVec(seg, base + (long) i * Float.BYTES);
                acc = xvv.fma(xvv, acc);
            }
            ss = acc.reduceLanes(VectorOperators.ADD);
        }
        for (; i < size; i++) {
            float xi = readFloat(seg, base + (long) i * Float.BYTES);
            ss += xi * xi;
        }
        return ss;
    }

    private static float sumOfSquaresScalar(MemorySegment seg, long base, int size) {
        float ss = 0f;
        for (int i = 0; i < size; i++) {
            float xi = readFloat(seg, base + (long) i * Float.BYTES);
            ss += xi * xi;
        }
        return ss;
    }

    /** 4-way unrolled sum to break the loop-carried add latency dependency chain. */
    private static float sumVec(MemorySegment seg, long base, int size) {
        int len = F_SPECIES.length();
        int step = len * 4;
        int unrollBound = size & ~(step - 1);
        int upperBound = F_SPECIES.loopBound(size);
        float sum = 0f;
        int i = 0;
        if (upperBound > 0) {
            FloatVector acc;
            if (unrollBound > 0) {
                FloatVector acc0 = FloatVector.zero(F_SPECIES);
                FloatVector acc1 = FloatVector.zero(F_SPECIES);
                FloatVector acc2 = FloatVector.zero(F_SPECIES);
                FloatVector acc3 = FloatVector.zero(F_SPECIES);
                long stride = (long) len * Float.BYTES;
                for (; i < unrollBound; i += step) {
                    long off = base + (long) i * Float.BYTES;
                    acc0 = acc0.add(loadVec(seg, off));
                    acc1 = acc1.add(loadVec(seg, off + stride));
                    acc2 = acc2.add(loadVec(seg, off + 2 * stride));
                    acc3 = acc3.add(loadVec(seg, off + 3 * stride));
                }
                acc = acc0.add(acc1).add(acc2.add(acc3));
            } else {
                acc = FloatVector.zero(F_SPECIES);
            }
            for (; i < upperBound; i += len) {
                acc = acc.add(loadVec(seg, base + (long) i * Float.BYTES));
            }
            sum = acc.reduceLanes(VectorOperators.ADD);
        }
        for (; i < size; i++) {
            sum += readFloat(seg, base + (long) i * Float.BYTES);
        }
        return sum;
    }

    private static float sumScalar(MemorySegment seg, long base, int size) {
        float sum = 0f;
        for (int i = 0; i < size; i++) {
            sum += readFloat(seg, base + (long) i * Float.BYTES);
        }
        return sum;
    }

    /** 4-way unrolled centered sum of squares for two-pass {@link #layerNorm}. */
    private static float sumSquaredDiffVec(MemorySegment seg, long base, int size, float mean) {
        int len = F_SPECIES.length();
        int step = len * 4;
        int unrollBound = size & ~(step - 1);
        int upperBound = F_SPECIES.loopBound(size);
        float variance = 0f;
        int i = 0;
        if (upperBound > 0) {
            FloatVector means = FloatVector.broadcast(F_SPECIES, mean);
            FloatVector acc;
            if (unrollBound > 0) {
                FloatVector acc0 = FloatVector.zero(F_SPECIES);
                FloatVector acc1 = FloatVector.zero(F_SPECIES);
                FloatVector acc2 = FloatVector.zero(F_SPECIES);
                FloatVector acc3 = FloatVector.zero(F_SPECIES);
                long stride = (long) len * Float.BYTES;
                for (; i < unrollBound; i += step) {
                    long off = base + (long) i * Float.BYTES;
                    var d0 = loadVec(seg, off).sub(means);
                    var d1 = loadVec(seg, off + stride).sub(means);
                    var d2 = loadVec(seg, off + 2 * stride).sub(means);
                    var d3 = loadVec(seg, off + 3 * stride).sub(means);
                    acc0 = d0.fma(d0, acc0);
                    acc1 = d1.fma(d1, acc1);
                    acc2 = d2.fma(d2, acc2);
                    acc3 = d3.fma(d3, acc3);
                }
                acc = acc0.add(acc1).add(acc2.add(acc3));
            } else {
                acc = FloatVector.zero(F_SPECIES);
            }
            for (; i < upperBound; i += len) {
                var d = loadVec(seg, base + (long) i * Float.BYTES).sub(means);
                acc = d.fma(d, acc);
            }
            variance = acc.reduceLanes(VectorOperators.ADD);
        }
        for (; i < size; i++) {
            float d = readFloat(seg, base + (long) i * Float.BYTES) - mean;
            variance += d * d;
        }
        return variance;
    }

    private static float sumSquaredDiffScalar(MemorySegment seg, long base, int size, float mean) {
        float variance = 0f;
        for (int i = 0; i < size; i++) {
            float d = readFloat(seg, base + (long) i * Float.BYTES) - mean;
            variance += d * d;
        }
        return variance;
    }

    private static void scaleByWeightRaw(
            MemorySegment oSeg,
            long oBase,
            MemorySegment xSeg,
            long xBase,
            MemorySegment wSeg,
            long wBase,
            int size,
            float scale) {
        int i = 0;
        if (USE_VECTOR_API) {
            int upperBound = F_SPECIES.loopBound(size);
            if (upperBound > 0) {
                FloatVector sv = FloatVector.broadcast(F_SPECIES, scale);
                for (; i < upperBound; i += F_SPECIES.length()) {
                    long byteOff = (long) i * Float.BYTES;
                    loadVec(wSeg, wBase + byteOff)
                            .mul(sv)
                            .mul(loadVec(xSeg, xBase + byteOff))
                            .intoMemorySegment(oSeg, oBase + byteOff, ByteOrder.LITTLE_ENDIAN);
                }
            }
        }
        for (; i < size; i++) {
            long byteOff = (long) i * Float.BYTES;
            writeFloat(
                    oSeg,
                    oBase + byteOff,
                    readFloat(wSeg, wBase + byteOff) * scale * readFloat(xSeg, xBase + byteOff));
        }
    }
}
