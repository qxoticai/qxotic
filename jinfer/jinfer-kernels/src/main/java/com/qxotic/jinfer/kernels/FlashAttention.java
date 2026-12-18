package com.qxotic.jinfer.kernels;

import static com.qxotic.jinfer.Segments.F16_BYTES;
import static com.qxotic.jinfer.Segments.readFloat;
import static com.qxotic.jinfer.Segments.readFloat16;
import static com.qxotic.jinfer.Segments.writeFloat;

import com.oracle.svm.core.NeverInline;
import com.oracle.svm.shared.AlwaysInline;
import com.qxotic.jinfer.Parallel;
import com.qxotic.jinfer.RuntimeFlags;
import com.qxotic.jinfer.Segments;
import com.qxotic.jinfer.Views;
import com.qxotic.jota.DataType;
import com.qxotic.jota.memory.MemoryAllocator;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.Reference;
import java.nio.ByteOrder;
import java.util.Arrays;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.VectorOperators;

/**
 * Online-softmax accumulation and normalization over a head vector, plus per-thread tile scratch.
 * Q/output are FP32-checked {@link Raw}s; K/V sources are F32 or F16 {@link Src}s. Anything else
 * falls back to scalar.
 */
public final class FlashAttention {

    private static final ByteOrder LE = ByteOrder.LITTLE_ENDIAN;

    /** Q/K tile sizes for block-tiled prefill (cache-friendly inner loops). */
    static final int Br = 64;

    static final int Bc = 64;

    /**
     * A K/V source: F32 or F16, extracted once at kernel entry (the old {@code instanceof
     * F16FloatTensor} dispatch, now a dtype check + a boolean).
     */
    record Src(Raw raw, boolean f16) {}

    private static Src src(MemoryView<MemorySegment> view, String name) {
        DataType dt = view.dataType();
        if (dt != DataType.FP32 && dt != DataType.FP16) {
            throw new IllegalArgumentException(
                    name + ": expected FP32 or FP16 but was " + dt.name());
        }
        return new Src(Raw.of(view, dt, name), dt == DataType.FP16);
    }

    /** Scalar element read of a source (the old virtual {@code getFloat}). */
    @AlwaysInline(
            "hot scalar accessor: must inline into kernels (profiled out-of-line on CE native)")
    private static float srcFloat(Src s, long elemOff) {
        return s.f16()
                ? readFloat16(s.raw().vseg(), s.raw().vbase() + elemOff * F16_BYTES)
                : readFloat(s.raw().vseg(), s.raw().vbase() + elemOff * Float.BYTES);
    }

    /**
     * Per-slot scratch: on-heap L1-friendly score, running softmax stats, packed Q/O, transposed K
     * panel, and staged K/V block arrays.
     */
    static final class Buffers {
        float[] s = new float[Br * Bc];
        float[] m = new float[Br];
        double[] l = new double[Br];
        long[] kvOff = new long[Bc];
        float[] qBuf = new float[0];
        float[] oBuf = new float[0];
        float[] kPanel = new float[0];
        float[] kvTmp = new float[0];

        float[] ensureS(int cap) {
            if (s.length < cap) s = new float[cap];
            return s;
        }

        float[] ensureM(int cap) {
            if (m.length < cap) m = new float[cap];
            return m;
        }

        double[] ensureL(int cap) {
            if (l.length < cap) l = new double[cap];
            return l;
        }

        long[] ensureKvOff(int cap) {
            if (kvOff.length < cap) kvOff = new long[cap];
            return kvOff;
        }

        float[] ensureQBuf(int cap) {
            if (qBuf.length < cap) qBuf = new float[cap];
            return qBuf;
        }

        float[] ensureOBuf(int cap) {
            if (oBuf.length < cap) oBuf = new float[cap];
            return oBuf;
        }

        float[] ensureKPanel(int cap) {
            if (kPanel.length < cap) kPanel = new float[cap];
            return kPanel;
        }

        float[] ensureKvTmp(int cap) {
            if (kvTmp.length < cap) kvTmp = new float[cap];
            return kvTmp;
        }
    }

    /**
     * Run-time-initialized per-slot scratch holder. Kept separate from {@link FlashAttention} so
     * the outer class stays build-time-initialized in native images (constants and
     * {@code @NeverInline} tiles fold cleanly) while {@code BUFFERS} sizes by the running host's
     * thread budget.
     */
    static final class SlotBuffers {
        private SlotBuffers() {}

        static final Buffers[] BUFFERS = new Buffers[Parallel.threads()];
        static final ThreadLocal<float[]> SOFTMAX_ROW = ThreadLocal.withInitial(() -> new float[0]);
    }

    @AlwaysInline("hot scalar helper in attention inner loops")
    static Buffers buffers(int slot) {
        Buffers b = SlotBuffers.BUFFERS[slot];
        if (b == null) SlotBuffers.BUFFERS[slot] = b = new Buffers(); // one writer per slot
        return b;
    }

    /** Decodes {@code nKeys} strided F16 K/V rows into contiguous {@code float[]} scratch. */
    @NeverInline("a memory-in, memory-out decode: its own Vector API expansion unit in the image")
    static void decodeF16LinearToArray(
            Raw src,
            long baseElemOff,
            long rowStride,
            int nKeys,
            int headSize,
            float[] dst,
            int dstRow0) {
        MemorySegment sSeg = src.vseg();
        long sBase = src.vbase();
        if (!Segments.USE_VECTOR_API) {
            for (int j = 0; j < nKeys; j++) {
                long rowByte = sBase + (baseElemOff + (long) j * rowStride) * F16_BYTES;
                int dstBase = (dstRow0 + j) * headSize;
                for (int d = 0; d < headSize; d++) {
                    dst[dstBase + d] = readFloat16(sSeg, rowByte + (long) d * F16_BYTES);
                }
            }
            return;
        }
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int bound = sp.loopBound(headSize);
        for (int j = 0; j < nKeys; j++) {
            long rowByte = sBase + (baseElemOff + (long) j * rowStride) * F16_BYTES;
            int dstBase = (dstRow0 + j) * headSize;
            for (int d = 0; d < bound; d += len) {
                Convert.f16ToF32Vector(sSeg, rowByte + (long) d * F16_BYTES)
                        .intoArray(dst, dstBase + d);
            }
            for (int d = bound; d < headSize; d++) {
                dst[dstBase + d] = readFloat16(sSeg, rowByte + (long) d * F16_BYTES);
            }
        }
    }

    /** Decodes {@code nKeys} indexed F16 K/V rows into contiguous {@code float[]} scratch. */
    @NeverInline("a memory-in, memory-out decode: its own Vector API expansion unit in the image")
    static void decodeF16ToArray(
            Raw src,
            long[] kvOff,
            int runStart,
            int nKeys,
            int headSize,
            float[] dst,
            int dstRow0) {
        MemorySegment sSeg = src.vseg();
        long sBase = src.vbase();
        if (!Segments.USE_VECTOR_API) {
            for (int j = 0; j < nKeys; j++) {
                long rowByte = sBase + kvOff[runStart + j] * F16_BYTES;
                int dstBase = (dstRow0 + j) * headSize;
                for (int d = 0; d < headSize; d++) {
                    dst[dstBase + d] = readFloat16(sSeg, rowByte + (long) d * F16_BYTES);
                }
            }
            return;
        }
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int bound = sp.loopBound(headSize);
        for (int j = 0; j < nKeys; j++) {
            long rowByte = sBase + kvOff[runStart + j] * F16_BYTES;
            int dstBase = (dstRow0 + j) * headSize;
            for (int d = 0; d < bound; d += len) {
                Convert.f16ToF32Vector(sSeg, rowByte + (long) d * F16_BYTES)
                        .intoArray(dst, dstBase + d);
            }
            for (int d = bound; d < headSize; d++) {
                dst[dstBase + d] = readFloat16(sSeg, rowByte + (long) d * F16_BYTES);
            }
        }
    }

    /** Copies {@code nKeys} strided F32 K/V rows into contiguous {@code float[]} scratch. */
    private static void copyF32LinearToArray(
            Raw src,
            long baseElemOff,
            long rowStride,
            int nKeys,
            int headSize,
            float[] dst,
            int dstRow0) {
        MemorySegment sSeg = src.vseg();
        long sBase = src.vbase();
        for (int j = 0; j < nKeys; j++) {
            long rowByte = sBase + (baseElemOff + (long) j * rowStride) * Float.BYTES;
            MemorySegment.copy(sSeg, FLOAT_LE, rowByte, dst, (dstRow0 + j) * headSize, headSize);
        }
    }

    /** Copies {@code nKeys} indexed F32 K/V rows into contiguous {@code float[]} scratch. */
    private static void copyF32ToArray(
            Raw src,
            long[] kvOff,
            int runStart,
            int nKeys,
            int headSize,
            float[] dst,
            int dstRow0) {
        MemorySegment sSeg = src.vseg();
        long sBase = src.vbase();
        for (int j = 0; j < nKeys; j++) {
            long rowByte = sBase + kvOff[runStart + j] * Float.BYTES;
            MemorySegment.copy(sSeg, FLOAT_LE, rowByte, dst, (dstRow0 + j) * headSize, headSize);
        }
    }

    /**
     * Decodes {@code nKeys} strided F16 V rows into {@code d}-blocked {@code
     * [headSize/64][totalRows][64]} scratch so each 64-dim block stays contiguous and
     * L1d-conflict-free during PV.
     */
    @NeverInline("a memory-in, memory-out decode: its own Vector API expansion unit in the image")
    static void decodeF16LinearToVBlocks(
            Raw src,
            long baseElemOff,
            long rowStride,
            int nKeys,
            int headSize,
            float[] dst,
            int dstRow0,
            int totalRows) {
        MemorySegment sSeg = src.vseg();
        long sBase = src.vbase();
        int nBlocks = headSize >> 6;
        int blockElems = totalRows * 64;
        for (int j = 0; j < nKeys; j++) {
            long rowByte = sBase + (baseElemOff + (long) j * rowStride) * F16_BYTES;
            int rowOff = (dstRow0 + j) * 64;
            for (int db = 0, d = 0; db < nBlocks; db++, d += 64) {
                int dstIdx = db * blockElems + rowOff;
                for (int off = 0; off < 64; off += 16) {
                    Convert.f16ToF32Vector(sSeg, rowByte + (long) (d + off) * F16_BYTES)
                            .intoArray(dst, dstIdx + off);
                }
            }
        }
    }

    /** Indexed F16 decode into {@code [headSize/64][totalRows][64]} scratch. */
    @NeverInline("a memory-in, memory-out decode: its own Vector API expansion unit in the image")
    static void decodeF16ToVBlocks(
            Raw src,
            long[] kvOff,
            int runStart,
            int nKeys,
            int headSize,
            float[] dst,
            int dstRow0,
            int totalRows) {
        MemorySegment sSeg = src.vseg();
        long sBase = src.vbase();
        int nBlocks = headSize >> 6;
        int blockElems = totalRows * 64;
        for (int j = 0; j < nKeys; j++) {
            long rowByte = sBase + kvOff[runStart + j] * F16_BYTES;
            int rowOff = (dstRow0 + j) * 64;
            for (int db = 0, d = 0; db < nBlocks; db++, d += 64) {
                int dstIdx = db * blockElems + rowOff;
                for (int off = 0; off < 64; off += 16) {
                    Convert.f16ToF32Vector(sSeg, rowByte + (long) (d + off) * F16_BYTES)
                            .intoArray(dst, dstIdx + off);
                }
            }
        }
    }

    /** Strided F32 copy into {@code [headSize/64][totalRows][64]} scratch. */
    private static void copyF32LinearToVBlocks(
            Raw src,
            long baseElemOff,
            long rowStride,
            int nKeys,
            int headSize,
            float[] dst,
            int dstRow0,
            int totalRows) {
        MemorySegment sSeg = src.vseg();
        long sBase = src.vbase();
        int nBlocks = headSize >> 6;
        int blockElems = totalRows * 64;
        for (int j = 0; j < nKeys; j++) {
            long rowByte = sBase + (baseElemOff + (long) j * rowStride) * Float.BYTES;
            int rowOff = (dstRow0 + j) * 64;
            for (int db = 0, d = 0; db < nBlocks; db++, d += 64) {
                MemorySegment.copy(
                        sSeg,
                        FLOAT_LE,
                        rowByte + (long) d * Float.BYTES,
                        dst,
                        db * blockElems + rowOff,
                        64);
            }
        }
    }

    /** Indexed F32 copy into {@code [headSize/64][totalRows][64]} scratch. */
    private static void copyF32ToVBlocks(
            Raw src,
            long[] kvOff,
            int runStart,
            int nKeys,
            int headSize,
            float[] dst,
            int dstRow0,
            int totalRows) {
        MemorySegment sSeg = src.vseg();
        long sBase = src.vbase();
        int nBlocks = headSize >> 6;
        int blockElems = totalRows * 64;
        for (int j = 0; j < nKeys; j++) {
            long rowByte = sBase + kvOff[runStart + j] * Float.BYTES;
            int rowOff = (dstRow0 + j) * 64;
            for (int db = 0, d = 0; db < nBlocks; db++, d += 64) {
                MemorySegment.copy(
                        sSeg,
                        FLOAT_LE,
                        rowByte + (long) d * Float.BYTES,
                        dst,
                        db * blockElems + rowOff,
                        64);
            }
        }
    }

    /**
     * Packs {@code nRows} query rows into contiguous {@code dst}, pre-multiplied by {@code scale}.
     */
    @NeverInline("a memory-in, memory-out pack: its own Vector API expansion unit in the image")
    static void packScaledQToArray(
            Raw q,
            int qRow0,
            int qStride,
            int hHead,
            int nRows,
            int headSize,
            float scale,
            float[] dst,
            int dstRow0) {
        MemorySegment qSeg = q.vseg();
        long qBase = q.vbase();
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int bound = sp.loopBound(headSize);
        FloatVector vScale = FloatVector.broadcast(sp, scale);
        for (int i = 0; i < nRows; i++) {
            long srcByte = qBase + ((long) (qRow0 + i) * qStride + hHead) * Float.BYTES;
            int dstBase = (dstRow0 + i) * headSize;
            for (int d = 0; d < bound; d += len) {
                FloatVector.fromMemorySegment(sp, qSeg, srcByte + (long) d * Float.BYTES, LE)
                        .mul(vScale)
                        .intoArray(dst, dstBase + d);
            }
            for (int d = bound; d < headSize; d++) {
                dst[dstBase + d] = readFloat(qSeg, srcByte + (long) d * Float.BYTES) * scale;
            }
        }
    }

    /** Scales {@code out[off, off + headSize)} in place by {@code scale}. */
    @NeverInline("a memory-in, memory-out rescale: its own Vector API expansion unit in the image")
    static void normalizeArray(float[] out, int off, int headSize, float scale) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int bound = sp.loopBound(headSize);
        FloatVector vScale = FloatVector.broadcast(sp, scale);
        for (int d = 0; d < bound; d += len) {
            FloatVector.fromArray(sp, out, off + d).mul(vScale).intoArray(out, off + d);
        }
        for (int d = bound; d < headSize; d++) {
            out[off + d] *= scale;
        }
    }

    /** Writes {@code src[srcOff, srcOff + headSize) * scale} into {@code dst[dstElemOff, ...)}. */
    @NeverInline("a memory-in, memory-out store: its own Vector API expansion unit in the image")
    static void storeNormalized(
            float[] src, int srcOff, Raw dst, long dstElemOff, int headSize, float scale) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int bound = sp.loopBound(headSize);
        FloatVector vScale = FloatVector.broadcast(sp, scale);
        MemorySegment dSeg = dst.vseg();
        long dBase = dst.vbase() + dstElemOff * Float.BYTES;
        for (int d = 0; d < bound; d += len) {
            FloatVector.fromArray(sp, src, srcOff + d)
                    .mul(vScale)
                    .intoMemorySegment(dSeg, dBase + (long) d * Float.BYTES, LE);
        }
        for (int d = bound; d < headSize; d++) {
            writeFloat(dSeg, dBase + (long) d * Float.BYTES, src[srcOff + d] * scale);
        }
    }

    // ---- the fused softmax pass: vectorized exp over a score row ----------------------------
    // The polynomial, its constants, its scalar mirror and its ACCURACY CONTRACT live in FastMath
    // (gated by ExpAccuracyTest); the vector body is fused inline below: a helper returning a
    // vector, or inlined into a caller that is over the native-image expansion budget, stays boxed
    // (measured 9ns vs 0.19ns per element). A memory-in, memory-out @NeverInline helper would be
    // the other correct shape.

    /**
     * Softmax of each row of a score matrix, in place: {@code rows} rows of {@code columns} F32
     * scores from the view's start, each first multiplied by {@code scale}. For attention computed
     * as matrix products (scores, then this, then scores times values); the exp is the vector one
     * of the tile kernels.
     */
    public static void softmaxRows(
            MemoryView<MemorySegment> scores, int rows, int columns, float scale) {
        Views.requireDense(scores, DataType.FP32, "scores");
        Views.checkAlive(scores, "scores");
        MemorySegment segment = scores.memory().base();
        long at = scores.byteOffset();
        Parallel.forLoop(
                rows,
                row -> {
                    float[] s = SlotBuffers.SOFTMAX_ROW.get();
                    if (s.length < columns) SlotBuffers.SOFTMAX_ROW.set(s = new float[columns]);
                    long from = at + (long) row * columns * Float.BYTES;
                    MemorySegment.copy(segment, FLOAT_LE, from, s, 0, columns);
                    for (int j = 0; j < columns; j++) s[j] *= scale;
                    float inverse =
                            (float) (1 / expRowInPlace(s, 0, columns, rowMax(s, 0, columns)));
                    for (int j = 0; j < columns; j++) s[j] *= inverse;
                    MemorySegment.copy(s, 0, segment, FLOAT_LE, from, columns);
                });
    }

    private static final ValueLayout.OfFloat FLOAT_LE = ValueLayout.JAVA_FLOAT_UNALIGNED;

    /** Max over {@code S[base, base+n)} - the block row max feeding the online rescale. */
    @NeverInline("memory-in scalar-out vector reduction: its own expansion unit")
    static float rowMax(float[] S, int base, int n) {
        int j = 0;
        float max = Float.NEGATIVE_INFINITY;
        if (Segments.USE_VECTOR_API) {
            var sp = Segments.F_SPECIES;
            int len = sp.length();
            int bound = sp.loopBound(n);
            if (bound > 0) {
                FloatVector acc0 = FloatVector.broadcast(sp, Float.NEGATIVE_INFINITY);
                int twoLen = 2 * len;
                if (bound >= twoLen) {
                    FloatVector acc1 = acc0;
                    int bound2 = bound - len;
                    for (; j < bound2; j += twoLen) {
                        acc0 = acc0.max(FloatVector.fromArray(sp, S, base + j));
                        acc1 = acc1.max(FloatVector.fromArray(sp, S, base + j + len));
                    }
                    acc0 = acc0.max(acc1);
                }
                for (; j < bound; j += len) {
                    acc0 = acc0.max(FloatVector.fromArray(sp, S, base + j));
                }
                max = acc0.reduceLanes(VectorOperators.MAX);
            }
        }
        for (; j < n; j++) max = Math.max(max, S[base + j]);
        return max;
    }

    /**
     * The exp leg of the online softmax, fused: {@code S[j] = e^(S[j]-max)} in place over the live
     * columns, returning their sum. One vectorized pass replaces the scalar per-score {@code
     * Math.exp} that used to dominate long-context prefill (measured 2.7ns per score; this is
     * ~0.3ns).
     */
    @NeverInline("memory-in memory-out vector exp: its own expansion unit")
    static double expRowInPlace(float[] S, int base, int n, float max) {
        int j = 0;
        double sum = 0;
        if (Segments.USE_VECTOR_API) {
            var sp = Segments.F_SPECIES;
            int len = sp.length();
            int bound = sp.loopBound(n);
            if (bound > 0) {
                // the exp body is fused INLINE (see the note above the row helpers): an inlined
                // helper joins its caller's expansion budget, and over budget nothing expands -
                // measured 9ns/element vs 0.19ns fused
                FloatVector mv = FloatVector.broadcast(sp, max);
                FloatVector acc = FloatVector.zero(sp);
                FloatVector vLog2e = FloatVector.broadcast(sp, FastMath.EXP_LOG2E);
                FloatVector vMagic = FloatVector.broadcast(sp, FastMath.EXP_MAGIC);
                FloatVector vHi = FloatVector.broadcast(sp, FastMath.EXP_NLN2_HI);
                FloatVector vLo = FloatVector.broadcast(sp, FastMath.EXP_NLN2_LO);
                FloatVector vC6 = FloatVector.broadcast(sp, FastMath.EXP_C6);
                FloatVector vC5 = FloatVector.broadcast(sp, FastMath.EXP_C5);
                FloatVector vC4 = FloatVector.broadcast(sp, FastMath.EXP_C4);
                FloatVector vC3 = FloatVector.broadcast(sp, FastMath.EXP_C3);
                FloatVector vC2 = FloatVector.broadcast(sp, FastMath.EXP_C2);
                FloatVector vOne = FloatVector.broadcast(sp, 1f);
                FloatVector vZero = FloatVector.zero(sp);
                FloatVector vUnder = FloatVector.broadcast(sp, FastMath.EXP_UNDERFLOW);
                for (; j < bound; j += len) {
                    FloatVector x = FloatVector.fromArray(sp, S, base + j).sub(mv);
                    FloatVector xc = x.max(vUnder);
                    FloatVector t = xc.fma(vLog2e, vMagic);
                    FloatVector nn = t.sub(vMagic);
                    FloatVector r = nn.fma(vHi, xc);
                    r = nn.fma(vLo, r);
                    IntVector e =
                            ((IntVector) nn.convert(VectorOperators.F2I, 0))
                                    .add(127)
                                    .lanewise(VectorOperators.LSHL, 23);
                    FloatVector p = vC6.fma(r, vC5);
                    p = p.fma(r, vC4);
                    p = p.fma(r, vC3);
                    p = p.fma(r, vC2);
                    p = p.fma(r, vOne);
                    p = p.fma(r, vOne);
                    p =
                            p.mul(e.reinterpretAsFloats())
                                    .blend(vZero, x.compare(VectorOperators.LT, vUnder));
                    p.intoArray(S, base + j);
                    acc = acc.add(p);
                }
                sum = acc.reduceLanes(VectorOperators.ADD);
            }
        }
        for (; j < n; j++) {
            float p = FastMath.expNeg(S[base + j] - max);
            S[base + j] = p;
            sum += p;
        }
        return sum;
    }

    /** {@code out[off, off+n) = value}, the old F32 {@code fillInPlace}. */
    private static void fillF32(Raw out, long off, int n, float value) {
        if (Segments.USE_VECTOR_API) {
            FloatVector fill = FloatVector.broadcast(Segments.F_SPECIES, value);
            int upperBound = Segments.F_SPECIES.loopBound(n);
            int i = 0;
            for (; i < upperBound; i += Segments.F_SPECIES.length()) {
                fill.intoMemorySegment(
                        out.vseg(), out.vbase() + (off + i) * Float.BYTES, ByteOrder.LITTLE_ENDIAN);
            }
            for (; i < n; i++) {
                writeFloat(out.vseg(), out.vbase() + (off + i) * Float.BYTES, value);
            }
            return;
        }
        for (int i = 0; i < n; i++) {
            writeFloat(out.vseg(), out.vbase() + (off + i) * Float.BYTES, value);
        }
    }

    /** out[outOffset, +headSize] *= scale (rescale the running output on a new row max). */
    @AlwaysInline(
            "hot Vector API helper: escaping FloatVector boxes per call (see"
                    + " hotspot_compile_commands)")
    static void normalize(Raw out, int outOffset, int headSize, float scale) {
        if (Segments.USE_VECTOR_API) {
            FloatVector scaleVector = FloatVector.broadcast(Segments.F_SPECIES, scale);
            int upperBound = Segments.F_SPECIES.loopBound(headSize);
            for (int i = 0; i < upperBound; i += Segments.F_SPECIES.length()) {
                long byteOffset = out.vbase() + (long) (outOffset + i) * Float.BYTES;
                FloatVector.fromMemorySegment(
                                Segments.F_SPECIES, out.vseg(), byteOffset, ByteOrder.LITTLE_ENDIAN)
                        .mul(scaleVector)
                        .intoMemorySegment(out.vseg(), byteOffset, ByteOrder.LITTLE_ENDIAN);
            }
            for (int i = upperBound; i < headSize; i++) {
                long byteOffset = out.vbase() + (long) (outOffset + i) * Float.BYTES;
                writeFloat(out.vseg(), byteOffset, readFloat(out.vseg(), byteOffset) * scale);
            }
            return;
        }
        for (int i = 0; i < headSize; i++) {
            long byteOffset = out.vbase() + (long) (outOffset + i) * Float.BYTES;
            writeFloat(out.vseg(), byteOffset, readFloat(out.vseg(), byteOffset) * scale);
        }
    }

    /** out[outOffset, +headSize] += scale * value[valueOffset, +headSize]. */
    @AlwaysInline(
            "hot Vector API helper: escaping FloatVector boxes per call (see"
                    + " hotspot_compile_commands)")
    static void accumulate(
            Raw out, int outOffset, Src value, long valueOffset, int headSize, float scale) {
        if (Segments.USE_VECTOR_API) {
            FloatVector scaleVector = FloatVector.broadcast(Segments.F_SPECIES, scale);
            int upperBound = Segments.F_SPECIES.loopBound(headSize);
            if (!value.f16()) {
                Raw valueF32 = value.raw();
                for (int d = 0; d < upperBound; d += Segments.F_SPECIES.length()) {
                    long byteOffset = out.vbase() + (long) (outOffset + d) * Float.BYTES;
                    FloatVector acc =
                            FloatVector.fromMemorySegment(
                                    Segments.F_SPECIES,
                                    out.vseg(),
                                    byteOffset,
                                    ByteOrder.LITTLE_ENDIAN);
                    FloatVector v =
                            FloatVector.fromMemorySegment(
                                    Segments.F_SPECIES,
                                    valueF32.vseg(),
                                    valueF32.vbase() + (valueOffset + d) * Float.BYTES,
                                    ByteOrder.LITTLE_ENDIAN);
                    v.fma(scaleVector, acc)
                            .intoMemorySegment(out.vseg(), byteOffset, ByteOrder.LITTLE_ENDIAN);
                }
            } else {
                Raw f16Value = value.raw();
                for (int d = 0; d < upperBound; d += Segments.F_SPECIES.length()) {
                    long byteOffset = out.vbase() + (long) (outOffset + d) * Float.BYTES;
                    FloatVector acc =
                            FloatVector.fromMemorySegment(
                                    Segments.F_SPECIES,
                                    out.vseg(),
                                    byteOffset,
                                    ByteOrder.LITTLE_ENDIAN);
                    FloatVector v =
                            Convert.f16ToF32Vector(
                                    f16Value.vseg(),
                                    f16Value.vbase() + (valueOffset + d) * F16_BYTES);
                    v.fma(scaleVector, acc)
                            .intoMemorySegment(out.vseg(), byteOffset, ByteOrder.LITTLE_ENDIAN);
                }
            }
            for (int d = upperBound; d < headSize; d++) {
                long byteOffset = out.vbase() + (long) (outOffset + d) * Float.BYTES;
                writeFloat(
                        out.vseg(),
                        byteOffset,
                        readFloat(out.vseg(), byteOffset)
                                + srcFloat(value, valueOffset + d) * scale);
            }
            return;
        }
        for (int d = 0; d < headSize; d++) {
            long byteOffset = out.vbase() + (long) (outOffset + d) * Float.BYTES;
            writeFloat(
                    out.vseg(),
                    byteOffset,
                    readFloat(out.vseg(), byteOffset) + srcFloat(value, valueOffset + d) * scale);
        }
    }

    @AlwaysInline("hot scalar helper in attention inner loops")
    private static float sinkInvDenom(float m, double l, Raw sinks, long idx) {
        float sink = readFloat(sinks.vseg(), sinks.vbase() + idx * Float.BYTES);
        float newM = Math.max(m, sink);
        float factor = m == Float.NEGATIVE_INFINITY ? 0f : (float) Math.exp(m - newM);
        double denom = l * factor + Math.exp(sink - newM);
        return denom == 0.0 ? 0f : (float) (factor / denom);
    }

    // ---- score dots: the decode/rolling paths' q·k (old virtual FloatTensor.dot) -------------

    /** F32·F32 single-accumulator vector dot (old {@code F32FloatTensor.vectorDot}). */
    private static float vectorDotF32(Raw a, long aOff, Raw b, long bOff, int size) {
        FloatVector val = FloatVector.zero(Segments.F_SPECIES);
        int upperBound = Segments.F_SPECIES.loopBound(size);
        for (int i = 0; i < upperBound; i += Segments.F_SPECIES.length()) {
            var av =
                    FloatVector.fromMemorySegment(
                            Segments.F_SPECIES,
                            a.vseg(),
                            a.vbase() + (aOff + i) * Float.BYTES,
                            ByteOrder.LITTLE_ENDIAN);
            var bv =
                    FloatVector.fromMemorySegment(
                            Segments.F_SPECIES,
                            b.vseg(),
                            b.vbase() + (bOff + i) * Float.BYTES,
                            ByteOrder.LITTLE_ENDIAN);
            val = av.fma(bv, val);
        }
        float result = val.reduceLanes(VectorOperators.ADD);
        for (int i = upperBound; i < size; i++) {
            result +=
                    readFloat(a.vseg(), a.vbase() + (aOff + i) * Float.BYTES)
                            * readFloat(b.vseg(), b.vbase() + (bOff + i) * Float.BYTES);
        }
        return result;
    }

    /** F16·F32 single-accumulator vector dot (old {@code F16FloatTensor.vectorDotF32}). */
    private static float vectorDotF16F32(Raw f16, long f16Off, Raw f32, long f32Off, int size) {
        assert Segments.S_SPECIES_HALF.length() == Segments.F_SPECIES.length();
        FloatVector val = FloatVector.zero(Segments.F_SPECIES);
        int upperBound = Segments.F_SPECIES.loopBound(size);
        for (int i = 0; i < upperBound; i += Segments.F_SPECIES.length()) {
            FloatVector thatVector =
                    FloatVector.fromMemorySegment(
                            Segments.F_SPECIES,
                            f32.vseg(),
                            f32.vbase() + (f32Off + i) * Float.BYTES,
                            ByteOrder.LITTLE_ENDIAN);
            FloatVector thizVector =
                    Convert.f16ToF32Vector(f16.vseg(), f16.vbase() + (f16Off + i) * 2L);
            val = thizVector.fma(thatVector, val);
        }
        float result = val.reduceLanes(VectorOperators.ADD);
        for (int i = upperBound; i < size; i++) {
            result +=
                    readFloat16(f16.vseg(), f16.vbase() + (f16Off + i) * F16_BYTES)
                            * readFloat(f32.vseg(), f32.vbase() + (f32Off + i) * Float.BYTES);
        }
        return result;
    }

    /** {@code q[qOff, +n) . k[kOff, +n)} for an F32 query against an F32-or-F16 key source. */
    private static float dotQK(Raw q, long qOff, Src k, long kOff, int n) {
        if (Segments.USE_VECTOR_API) {
            return k.f16()
                    ? vectorDotF16F32(k.raw(), kOff, q, qOff, n)
                    : vectorDotF32(q, qOff, k.raw(), kOff, n);
        }
        float sum = 0;
        for (int i = 0; i < n; i++) {
            sum +=
                    readFloat(q.vseg(), q.vbase() + (qOff + i) * Float.BYTES)
                            * srcFloat(k, kOff + i);
        }
        return sum;
    }

    // ---- array-backed QK^T panel & PV microkernels ------------------------------------------

    /**
     * Transposes {@code nKeys} rows of {@code src[nKeys, headSize]} into {@code panel} laid out as
     * {@code [nStrips][headSize][F_SPECIES.length()]} with zero-padding past {@code nKeys}.
     */
    @NeverInline("a memory-in, memory-out transpose: its own compilation unit")
    static void transposeKToPanel(float[] src, int nKeys, int headSize, float[] panel) {
        int len = Segments.F_SPECIES.length();
        int fullStrips = nKeys / len;
        if (len == 16) {
            for (int ks = 0; ks < fullStrips; ks++) {
                int k0 = ks * 16 * headSize;
                int k1 = k0 + headSize, k2 = k1 + headSize, k3 = k2 + headSize;
                int k4 = k3 + headSize, k5 = k4 + headSize, k6 = k5 + headSize, k7 = k6 + headSize;
                int k8 = k7 + headSize,
                        k9 = k8 + headSize,
                        k10 = k9 + headSize,
                        k11 = k10 + headSize;
                int k12 = k11 + headSize,
                        k13 = k12 + headSize,
                        k14 = k13 + headSize,
                        k15 = k14 + headSize;
                int p = ks * headSize * 16;
                for (int d = 0; d < headSize; d++, p += 16) {
                    panel[p] = src[k0 + d];
                    panel[p + 1] = src[k1 + d];
                    panel[p + 2] = src[k2 + d];
                    panel[p + 3] = src[k3 + d];
                    panel[p + 4] = src[k4 + d];
                    panel[p + 5] = src[k5 + d];
                    panel[p + 6] = src[k6 + d];
                    panel[p + 7] = src[k7 + d];
                    panel[p + 8] = src[k8 + d];
                    panel[p + 9] = src[k9 + d];
                    panel[p + 10] = src[k10 + d];
                    panel[p + 11] = src[k11 + d];
                    panel[p + 12] = src[k12 + d];
                    panel[p + 13] = src[k13 + d];
                    panel[p + 14] = src[k14 + d];
                    panel[p + 15] = src[k15 + d];
                }
            }
        } else if (len == 8) {
            for (int ks = 0; ks < fullStrips; ks++) {
                int k0 = ks * 8 * headSize;
                int k1 = k0 + headSize, k2 = k1 + headSize, k3 = k2 + headSize;
                int k4 = k3 + headSize, k5 = k4 + headSize, k6 = k5 + headSize, k7 = k6 + headSize;
                int p = ks * headSize * 8;
                for (int d = 0; d < headSize; d++, p += 8) {
                    panel[p] = src[k0 + d];
                    panel[p + 1] = src[k1 + d];
                    panel[p + 2] = src[k2 + d];
                    panel[p + 3] = src[k3 + d];
                    panel[p + 4] = src[k4 + d];
                    panel[p + 5] = src[k5 + d];
                    panel[p + 6] = src[k6 + d];
                    panel[p + 7] = src[k7 + d];
                }
            }
        } else {
            for (int ks = 0; ks < fullStrips; ks++) {
                int kBase = ks * len;
                int p = ks * headSize * len;
                for (int d = 0; d < headSize; d++, p += len) {
                    for (int j = 0; j < len; j++) {
                        panel[p + j] = src[(kBase + j) * headSize + d];
                    }
                }
            }
        }
        int rem = nKeys - fullStrips * len;
        if (rem > 0) {
            int kBase = fullStrips * len;
            int p = fullStrips * headSize * len;
            for (int d = 0; d < headSize; d++, p += len) {
                int j = 0;
                for (; j < rem; j++) {
                    panel[p + j] = src[(kBase + j) * headSize + d];
                }
                for (; j < len; j++) {
                    panel[p + j] = 0f;
                }
            }
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkPanel8x2(
            float[] qBuf,
            int qRow0,
            int headSize,
            float[] kPanel,
            int nStrips,
            float[] S,
            int sRow0,
            int sStride) {
        var sp = Segments.F_SPECIES;
        int qb0 = qRow0 * headSize,
                qb1 = qb0 + headSize,
                qb2 = qb1 + headSize,
                qb3 = qb2 + headSize;
        int qb4 = qb3 + headSize, qb5 = qb4 + headSize, qb6 = qb5 + headSize, qb7 = qb6 + headSize;
        int sr0 = sRow0, sr1 = sr0 + sStride, sr2 = sr1 + sStride, sr3 = sr2 + sStride;
        int sr4 = sr3 + sStride, sr5 = sr4 + sStride, sr6 = sr5 + sStride, sr7 = sr6 + sStride;
        int stripElems = headSize * 16;
        for (int ks = 0; ks + 1 < nStrips; ks += 2) {
            int kp0 = ks * stripElems;
            int kp1 = kp0 + stripElems;
            FloatVector c00 = FloatVector.zero(sp), c01 = c00;
            FloatVector c10 = c00, c11 = c00;
            FloatVector c20 = c00, c21 = c00;
            FloatVector c30 = c00, c31 = c00;
            FloatVector c40 = c00, c41 = c00;
            FloatVector c50 = c00, c51 = c00;
            FloatVector c60 = c00, c61 = c00;
            FloatVector c70 = c00, c71 = c00;
            for (int d = 0; d < headSize; d++, kp0 += 16, kp1 += 16) {
                FloatVector kv0 = FloatVector.fromArray(sp, kPanel, kp0);
                FloatVector kv1 = FloatVector.fromArray(sp, kPanel, kp1);
                FloatVector qv = FloatVector.broadcast(sp, qBuf[qb0 + d]);
                c00 = qv.fma(kv0, c00);
                c01 = qv.fma(kv1, c01);
                qv = FloatVector.broadcast(sp, qBuf[qb1 + d]);
                c10 = qv.fma(kv0, c10);
                c11 = qv.fma(kv1, c11);
                qv = FloatVector.broadcast(sp, qBuf[qb2 + d]);
                c20 = qv.fma(kv0, c20);
                c21 = qv.fma(kv1, c21);
                qv = FloatVector.broadcast(sp, qBuf[qb3 + d]);
                c30 = qv.fma(kv0, c30);
                c31 = qv.fma(kv1, c31);
                qv = FloatVector.broadcast(sp, qBuf[qb4 + d]);
                c40 = qv.fma(kv0, c40);
                c41 = qv.fma(kv1, c41);
                qv = FloatVector.broadcast(sp, qBuf[qb5 + d]);
                c50 = qv.fma(kv0, c50);
                c51 = qv.fma(kv1, c51);
                qv = FloatVector.broadcast(sp, qBuf[qb6 + d]);
                c60 = qv.fma(kv0, c60);
                c61 = qv.fma(kv1, c61);
                qv = FloatVector.broadcast(sp, qBuf[qb7 + d]);
                c70 = qv.fma(kv0, c70);
                c71 = qv.fma(kv1, c71);
            }
            int col0 = ks * 16;
            int col1 = col0 + 16;
            c00.intoArray(S, sr0 + col0);
            c01.intoArray(S, sr0 + col1);
            c10.intoArray(S, sr1 + col0);
            c11.intoArray(S, sr1 + col1);
            c20.intoArray(S, sr2 + col0);
            c21.intoArray(S, sr2 + col1);
            c30.intoArray(S, sr3 + col0);
            c31.intoArray(S, sr3 + col1);
            c40.intoArray(S, sr4 + col0);
            c41.intoArray(S, sr4 + col1);
            c50.intoArray(S, sr5 + col0);
            c51.intoArray(S, sr5 + col1);
            c60.intoArray(S, sr6 + col0);
            c61.intoArray(S, sr6 + col1);
            c70.intoArray(S, sr7 + col0);
            c71.intoArray(S, sr7 + col1);
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkPanel4x2(
            float[] qBuf,
            int qRow0,
            int headSize,
            float[] kPanel,
            int nStrips,
            float[] S,
            int sRow0,
            int sStride) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int qb0 = qRow0 * headSize,
                qb1 = qb0 + headSize,
                qb2 = qb1 + headSize,
                qb3 = qb2 + headSize;
        int sr0 = sRow0, sr1 = sr0 + sStride, sr2 = sr1 + sStride, sr3 = sr2 + sStride;
        int stripElems = headSize * len;
        for (int ks = 0; ks + 1 < nStrips; ks += 2) {
            int kp0 = ks * stripElems;
            int kp1 = kp0 + stripElems;
            FloatVector c00 = FloatVector.zero(sp), c01 = c00;
            FloatVector c10 = c00, c11 = c00;
            FloatVector c20 = c00, c21 = c00;
            FloatVector c30 = c00, c31 = c00;
            for (int d = 0; d < headSize; d++, kp0 += len, kp1 += len) {
                FloatVector kv0 = FloatVector.fromArray(sp, kPanel, kp0);
                FloatVector kv1 = FloatVector.fromArray(sp, kPanel, kp1);
                FloatVector qv = FloatVector.broadcast(sp, qBuf[qb0 + d]);
                c00 = qv.fma(kv0, c00);
                c01 = qv.fma(kv1, c01);
                qv = FloatVector.broadcast(sp, qBuf[qb1 + d]);
                c10 = qv.fma(kv0, c10);
                c11 = qv.fma(kv1, c11);
                qv = FloatVector.broadcast(sp, qBuf[qb2 + d]);
                c20 = qv.fma(kv0, c20);
                c21 = qv.fma(kv1, c21);
                qv = FloatVector.broadcast(sp, qBuf[qb3 + d]);
                c30 = qv.fma(kv0, c30);
                c31 = qv.fma(kv1, c31);
            }
            int col0 = ks * len;
            int col1 = col0 + len;
            c00.intoArray(S, sr0 + col0);
            c01.intoArray(S, sr0 + col1);
            c10.intoArray(S, sr1 + col0);
            c11.intoArray(S, sr1 + col1);
            c20.intoArray(S, sr2 + col0);
            c21.intoArray(S, sr2 + col1);
            c30.intoArray(S, sr3 + col0);
            c31.intoArray(S, sr3 + col1);
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkPanel4x1(
            float[] qBuf,
            int qRow0,
            int headSize,
            float[] kPanel,
            int stripIdx,
            float[] S,
            int sRow0,
            int sStride) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int qb0 = qRow0 * headSize,
                qb1 = qb0 + headSize,
                qb2 = qb1 + headSize,
                qb3 = qb2 + headSize;
        int kp = stripIdx * headSize * len;
        FloatVector c0 = FloatVector.zero(sp), c1 = c0, c2 = c0, c3 = c0;
        for (int d = 0; d < headSize; d++, kp += len) {
            FloatVector kv = FloatVector.fromArray(sp, kPanel, kp);
            c0 = FloatVector.broadcast(sp, qBuf[qb0 + d]).fma(kv, c0);
            c1 = FloatVector.broadcast(sp, qBuf[qb1 + d]).fma(kv, c1);
            c2 = FloatVector.broadcast(sp, qBuf[qb2 + d]).fma(kv, c2);
            c3 = FloatVector.broadcast(sp, qBuf[qb3 + d]).fma(kv, c3);
        }
        int sr = sRow0 + stripIdx * len;
        c0.intoArray(S, sr);
        c1.intoArray(S, sr + sStride);
        c2.intoArray(S, sr + 2 * sStride);
        c3.intoArray(S, sr + 3 * sStride);
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkPanel1x1(
            float[] qBuf,
            int qRow0,
            int headSize,
            float[] kPanel,
            int stripIdx,
            float[] S,
            int sRow0) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int qb = qRow0 * headSize;
        int kp = stripIdx * headSize * len;
        FloatVector c = FloatVector.zero(sp);
        for (int d = 0; d < headSize; d++, kp += len) {
            c =
                    FloatVector.broadcast(sp, qBuf[qb + d])
                            .fma(FloatVector.fromArray(sp, kPanel, kp), c);
        }
        c.intoArray(S, sRow0 + stripIdx * len);
    }

    static void qkPanel(
            float[] qBuf,
            int qRow0,
            int nRows,
            int headSize,
            float[] kPanel,
            int nStrips,
            float[] S,
            int sRow0,
            int sStride) {
        int len = Segments.F_SPECIES.length();
        int r = 0;
        if (len == 16) {
            for (; r + 7 < nRows; r += 8) {
                int qBase = qRow0 + r;
                int sBase = sRow0 + r * sStride;
                if (nStrips >= 2) {
                    qkPanel8x2(qBuf, qBase, headSize, kPanel, nStrips, S, sBase, sStride);
                }
                if ((nStrips & 1) != 0) {
                    qkPanel4x1(qBuf, qBase, headSize, kPanel, nStrips - 1, S, sBase, sStride);
                    qkPanel4x1(
                            qBuf,
                            qBase + 4,
                            headSize,
                            kPanel,
                            nStrips - 1,
                            S,
                            sBase + 4 * sStride,
                            sStride);
                }
            }
        }
        for (; r + 3 < nRows; r += 4) {
            int qBase = qRow0 + r;
            int sBase = sRow0 + r * sStride;
            if (nStrips >= 2) {
                qkPanel4x2(qBuf, qBase, headSize, kPanel, nStrips, S, sBase, sStride);
            }
            if ((nStrips & 1) != 0) {
                qkPanel4x1(qBuf, qBase, headSize, kPanel, nStrips - 1, S, sBase, sStride);
            }
        }
        for (; r < nRows; r++) {
            int qBase = qRow0 + r;
            int sBase = sRow0 + r * sStride;
            for (int s = 0; s < nStrips; s++) {
                qkPanel1x1(qBuf, qBase, headSize, kPanel, s, S, sBase);
            }
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void pvTile4x64Block(
            float[] oBuf,
            int oRow0,
            int headSize,
            int dOff,
            float[] vBuf,
            int vBlockBase,
            int nKeys,
            float[] P,
            int pRow0,
            int pStride) {
        var sp = Segments.F_SPECIES;
        int ob0 = oRow0 * headSize + dOff,
                ob1 = ob0 + headSize,
                ob2 = ob1 + headSize,
                ob3 = ob2 + headSize;
        int p0 = pRow0, p1 = p0 + pStride, p2 = p1 + pStride, p3 = p2 + pStride;
        FloatVector o00 = FloatVector.fromArray(sp, oBuf, ob0);
        FloatVector o01 = FloatVector.fromArray(sp, oBuf, ob0 + 16);
        FloatVector o02 = FloatVector.fromArray(sp, oBuf, ob0 + 32);
        FloatVector o03 = FloatVector.fromArray(sp, oBuf, ob0 + 48);
        FloatVector o10 = FloatVector.fromArray(sp, oBuf, ob1);
        FloatVector o11 = FloatVector.fromArray(sp, oBuf, ob1 + 16);
        FloatVector o12 = FloatVector.fromArray(sp, oBuf, ob1 + 32);
        FloatVector o13 = FloatVector.fromArray(sp, oBuf, ob1 + 48);
        FloatVector o20 = FloatVector.fromArray(sp, oBuf, ob2);
        FloatVector o21 = FloatVector.fromArray(sp, oBuf, ob2 + 16);
        FloatVector o22 = FloatVector.fromArray(sp, oBuf, ob2 + 32);
        FloatVector o23 = FloatVector.fromArray(sp, oBuf, ob2 + 48);
        FloatVector o30 = FloatVector.fromArray(sp, oBuf, ob3);
        FloatVector o31 = FloatVector.fromArray(sp, oBuf, ob3 + 16);
        FloatVector o32 = FloatVector.fromArray(sp, oBuf, ob3 + 32);
        FloatVector o33 = FloatVector.fromArray(sp, oBuf, ob3 + 48);
        for (int k = 0, vBase = vBlockBase; k < nKeys; k++, vBase += 64) {
            FloatVector v0 = FloatVector.fromArray(sp, vBuf, vBase);
            FloatVector v1 = FloatVector.fromArray(sp, vBuf, vBase + 16);
            FloatVector v2 = FloatVector.fromArray(sp, vBuf, vBase + 32);
            FloatVector v3 = FloatVector.fromArray(sp, vBuf, vBase + 48);
            FloatVector w = FloatVector.broadcast(sp, P[p0 + k]);
            o00 = v0.fma(w, o00);
            o01 = v1.fma(w, o01);
            o02 = v2.fma(w, o02);
            o03 = v3.fma(w, o03);
            w = FloatVector.broadcast(sp, P[p1 + k]);
            o10 = v0.fma(w, o10);
            o11 = v1.fma(w, o11);
            o12 = v2.fma(w, o12);
            o13 = v3.fma(w, o13);
            w = FloatVector.broadcast(sp, P[p2 + k]);
            o20 = v0.fma(w, o20);
            o21 = v1.fma(w, o21);
            o22 = v2.fma(w, o22);
            o23 = v3.fma(w, o23);
            w = FloatVector.broadcast(sp, P[p3 + k]);
            o30 = v0.fma(w, o30);
            o31 = v1.fma(w, o31);
            o32 = v2.fma(w, o32);
            o33 = v3.fma(w, o33);
        }
        o00.intoArray(oBuf, ob0);
        o01.intoArray(oBuf, ob0 + 16);
        o02.intoArray(oBuf, ob0 + 32);
        o03.intoArray(oBuf, ob0 + 48);
        o10.intoArray(oBuf, ob1);
        o11.intoArray(oBuf, ob1 + 16);
        o12.intoArray(oBuf, ob1 + 32);
        o13.intoArray(oBuf, ob1 + 48);
        o20.intoArray(oBuf, ob2);
        o21.intoArray(oBuf, ob2 + 16);
        o22.intoArray(oBuf, ob2 + 32);
        o23.intoArray(oBuf, ob2 + 48);
        o30.intoArray(oBuf, ob3);
        o31.intoArray(oBuf, ob3 + 16);
        o32.intoArray(oBuf, ob3 + 32);
        o33.intoArray(oBuf, ob3 + 48);
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void pvTile2x64Block(
            float[] oBuf,
            int oRow0,
            int headSize,
            int dOff,
            float[] vBuf,
            int vBlockBase,
            int nKeys,
            float[] P,
            int pRow0,
            int pStride) {
        var sp = Segments.F_SPECIES;
        int ob0 = oRow0 * headSize + dOff, ob1 = ob0 + headSize;
        int p0 = pRow0, p1 = p0 + pStride;
        FloatVector o00 = FloatVector.fromArray(sp, oBuf, ob0);
        FloatVector o01 = FloatVector.fromArray(sp, oBuf, ob0 + 16);
        FloatVector o02 = FloatVector.fromArray(sp, oBuf, ob0 + 32);
        FloatVector o03 = FloatVector.fromArray(sp, oBuf, ob0 + 48);
        FloatVector o10 = FloatVector.fromArray(sp, oBuf, ob1);
        FloatVector o11 = FloatVector.fromArray(sp, oBuf, ob1 + 16);
        FloatVector o12 = FloatVector.fromArray(sp, oBuf, ob1 + 32);
        FloatVector o13 = FloatVector.fromArray(sp, oBuf, ob1 + 48);
        for (int k = 0, vBase = vBlockBase; k < nKeys; k++, vBase += 64) {
            FloatVector v0 = FloatVector.fromArray(sp, vBuf, vBase);
            FloatVector v1 = FloatVector.fromArray(sp, vBuf, vBase + 16);
            FloatVector v2 = FloatVector.fromArray(sp, vBuf, vBase + 32);
            FloatVector v3 = FloatVector.fromArray(sp, vBuf, vBase + 48);
            FloatVector w = FloatVector.broadcast(sp, P[p0 + k]);
            o00 = v0.fma(w, o00);
            o01 = v1.fma(w, o01);
            o02 = v2.fma(w, o02);
            o03 = v3.fma(w, o03);
            w = FloatVector.broadcast(sp, P[p1 + k]);
            o10 = v0.fma(w, o10);
            o11 = v1.fma(w, o11);
            o12 = v2.fma(w, o12);
            o13 = v3.fma(w, o13);
        }
        o00.intoArray(oBuf, ob0);
        o01.intoArray(oBuf, ob0 + 16);
        o02.intoArray(oBuf, ob0 + 32);
        o03.intoArray(oBuf, ob0 + 48);
        o10.intoArray(oBuf, ob1);
        o11.intoArray(oBuf, ob1 + 16);
        o12.intoArray(oBuf, ob1 + 32);
        o13.intoArray(oBuf, ob1 + 48);
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void pvTile1x64Block(
            float[] oBuf,
            int oRow0,
            int headSize,
            int dOff,
            float[] vBuf,
            int vBlockBase,
            int nKeys,
            float[] P,
            int pRow0) {
        var sp = Segments.F_SPECIES;
        int ob0 = oRow0 * headSize + dOff;
        FloatVector o0 = FloatVector.fromArray(sp, oBuf, ob0);
        FloatVector o1 = FloatVector.fromArray(sp, oBuf, ob0 + 16);
        FloatVector o2 = FloatVector.fromArray(sp, oBuf, ob0 + 32);
        FloatVector o3 = FloatVector.fromArray(sp, oBuf, ob0 + 48);
        for (int k = 0, vBase = vBlockBase; k < nKeys; k++, vBase += 64) {
            FloatVector w = FloatVector.broadcast(sp, P[pRow0 + k]);
            o0 = FloatVector.fromArray(sp, vBuf, vBase).fma(w, o0);
            o1 = FloatVector.fromArray(sp, vBuf, vBase + 16).fma(w, o1);
            o2 = FloatVector.fromArray(sp, vBuf, vBase + 32).fma(w, o2);
            o3 = FloatVector.fromArray(sp, vBuf, vBase + 48).fma(w, o3);
        }
        o0.intoArray(oBuf, ob0);
        o1.intoArray(oBuf, ob0 + 16);
        o2.intoArray(oBuf, ob0 + 32);
        o3.intoArray(oBuf, ob0 + 48);
    }

    static void pvArrayBlock64(
            float[] oBuf,
            int oRow0,
            int nRows,
            int headSize,
            int dOff,
            float[] vBuf,
            int vBlockBase,
            int nKeys,
            float[] P,
            int pRow0,
            int pStride) {
        pvArrayBlock64(
                oBuf, oRow0, nRows, headSize, dOff, vBuf, vBlockBase, nKeys, P, pRow0, pStride, -1);
    }

    private static void pvArrayBlock64(
            float[] oBuf,
            int oRow0,
            int nRows,
            int headSize,
            int dOff,
            float[] vBuf,
            int vBlockBase,
            int nKeys,
            float[] P,
            int pRow0,
            int pStride,
            int firstRowKeys) {
        int r = 0;
        for (; r + 3 < nRows; r += 4) {
            int kLim = firstRowKeys < 0 ? nKeys : Math.min(nKeys, firstRowKeys + r + 3);
            pvTile4x64Block(
                    oBuf,
                    oRow0 + r,
                    headSize,
                    dOff,
                    vBuf,
                    vBlockBase,
                    kLim,
                    P,
                    pRow0 + r * pStride,
                    pStride);
        }
        if (r + 1 < nRows) {
            int kLim = firstRowKeys < 0 ? nKeys : Math.min(nKeys, firstRowKeys + r + 1);
            pvTile2x64Block(
                    oBuf,
                    oRow0 + r,
                    headSize,
                    dOff,
                    vBuf,
                    vBlockBase,
                    kLim,
                    P,
                    pRow0 + r * pStride,
                    pStride);
            r += 2;
        }
        if (r < nRows) {
            int kLim = firstRowKeys < 0 ? nKeys : Math.min(nKeys, firstRowKeys + r);
            pvTile1x64Block(
                    oBuf,
                    oRow0 + r,
                    headSize,
                    dOff,
                    vBuf,
                    vBlockBase,
                    kLim,
                    P,
                    pRow0 + r * pStride);
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void pvTile4VecArray(
            float[] oBuf,
            int oRow0,
            int headSize,
            int bound,
            float[] vBuf,
            int nKeys,
            float[] P,
            int pRow0,
            int pStride) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int ob0 = oRow0 * headSize,
                ob1 = ob0 + headSize,
                ob2 = ob1 + headSize,
                ob3 = ob2 + headSize;
        int p0 = pRow0, p1 = p0 + pStride, p2 = p1 + pStride, p3 = p2 + pStride;
        for (int d = 0; d < bound; d += len) {
            FloatVector o0 = FloatVector.fromArray(sp, oBuf, ob0 + d);
            FloatVector o1 = FloatVector.fromArray(sp, oBuf, ob1 + d);
            FloatVector o2 = FloatVector.fromArray(sp, oBuf, ob2 + d);
            FloatVector o3 = FloatVector.fromArray(sp, oBuf, ob3 + d);
            for (int k = 0, vBase = d; k < nKeys; k++, vBase += headSize) {
                FloatVector v = FloatVector.fromArray(sp, vBuf, vBase);
                o0 = v.fma(FloatVector.broadcast(sp, P[p0 + k]), o0);
                o1 = v.fma(FloatVector.broadcast(sp, P[p1 + k]), o1);
                o2 = v.fma(FloatVector.broadcast(sp, P[p2 + k]), o2);
                o3 = v.fma(FloatVector.broadcast(sp, P[p3 + k]), o3);
            }
            o0.intoArray(oBuf, ob0 + d);
            o1.intoArray(oBuf, ob1 + d);
            o2.intoArray(oBuf, ob2 + d);
            o3.intoArray(oBuf, ob3 + d);
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void pvTile2VecArray(
            float[] oBuf,
            int oRow0,
            int headSize,
            int bound,
            float[] vBuf,
            int nKeys,
            float[] P,
            int pRow0,
            int pStride) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int ob0 = oRow0 * headSize, ob1 = ob0 + headSize;
        int p0 = pRow0, p1 = p0 + pStride;
        for (int d = 0; d < bound; d += len) {
            FloatVector o0 = FloatVector.fromArray(sp, oBuf, ob0 + d);
            FloatVector o1 = FloatVector.fromArray(sp, oBuf, ob1 + d);
            for (int k = 0, vBase = d; k < nKeys; k++, vBase += headSize) {
                FloatVector v = FloatVector.fromArray(sp, vBuf, vBase);
                o0 = v.fma(FloatVector.broadcast(sp, P[p0 + k]), o0);
                o1 = v.fma(FloatVector.broadcast(sp, P[p1 + k]), o1);
            }
            o0.intoArray(oBuf, ob0 + d);
            o1.intoArray(oBuf, ob1 + d);
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void pvTile1VecArray(
            float[] oBuf,
            int oRow0,
            int headSize,
            int bound,
            float[] vBuf,
            int nKeys,
            float[] P,
            int pRow0) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int ob0 = oRow0 * headSize;
        for (int d = 0; d < bound; d += len) {
            FloatVector o0 = FloatVector.fromArray(sp, oBuf, ob0 + d);
            for (int k = 0, vBase = d; k < nKeys; k++, vBase += headSize) {
                o0 =
                        FloatVector.fromArray(sp, vBuf, vBase)
                                .fma(FloatVector.broadcast(sp, P[pRow0 + k]), o0);
            }
            o0.intoArray(oBuf, ob0 + d);
        }
    }

    private static void pvScalarTail(
            float[] oBuf,
            int oRow0,
            int nRows,
            int headSize,
            int bound,
            float[] vBuf,
            int nKeys,
            float[] P,
            int pRow0,
            int pStride) {
        for (int r = 0; r < nRows; r++) {
            int ob = (oRow0 + r) * headSize;
            int pr = pRow0 + r * pStride;
            for (int d = bound; d < headSize; d++) {
                float acc = oBuf[ob + d];
                for (int k = 0, vBase = d; k < nKeys; k++, vBase += headSize) {
                    acc += P[pr + k] * vBuf[vBase];
                }
                oBuf[ob + d] = acc;
            }
        }
    }

    static void pvArray(
            float[] oBuf,
            int oRow0,
            int nRows,
            int headSize,
            float[] vBuf,
            int nKeys,
            float[] P,
            int pRow0,
            int pStride) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        if (len == 16 && headSize == 64) {
            pvArrayBlock64(oBuf, oRow0, nRows, 64, 0, vBuf, 0, nKeys, P, pRow0, pStride);
            return;
        }
        int bound = sp.loopBound(headSize);
        int r = 0;
        for (; r + 3 < nRows; r += 4) {
            if (bound > 0) {
                pvTile4VecArray(
                        oBuf,
                        oRow0 + r,
                        headSize,
                        bound,
                        vBuf,
                        nKeys,
                        P,
                        pRow0 + r * pStride,
                        pStride);
            }
            if (bound < headSize) {
                pvScalarTail(
                        oBuf,
                        oRow0 + r,
                        4,
                        headSize,
                        bound,
                        vBuf,
                        nKeys,
                        P,
                        pRow0 + r * pStride,
                        pStride);
            }
        }
        if (r + 1 < nRows) {
            if (bound > 0) {
                pvTile2VecArray(
                        oBuf,
                        oRow0 + r,
                        headSize,
                        bound,
                        vBuf,
                        nKeys,
                        P,
                        pRow0 + r * pStride,
                        pStride);
            }
            if (bound < headSize) {
                pvScalarTail(
                        oBuf,
                        oRow0 + r,
                        2,
                        headSize,
                        bound,
                        vBuf,
                        nKeys,
                        P,
                        pRow0 + r * pStride,
                        pStride);
            }
            r += 2;
        }
        if (r < nRows) {
            if (bound > 0) {
                pvTile1VecArray(
                        oBuf, oRow0 + r, headSize, bound, vBuf, nKeys, P, pRow0 + r * pStride);
            }
            if (bound < headSize) {
                pvScalarTail(
                        oBuf,
                        oRow0 + r,
                        1,
                        headSize,
                        bound,
                        vBuf,
                        nKeys,
                        P,
                        pRow0 + r * pStride,
                        pStride);
            }
        }
    }

    // ---- prefill -----------------------------------------------------------------------------

    /**
     * Block-tiled causal flash attention over a contiguous full-context F32 KV cache (scale =
     * 1/sqrt(headSize)). Q/output are packed at stride {@code queryDim}, the cache at stride {@code
     * kvDim}; GQA via {@code kvMul}. Online softmax, register-tiled QK/PV, parallel over (head,
     * query block). Writes the attention output into {@code out}. Shared by the plain-causal models
     * (Llama3/Nemotron/Qwen3.5); GptOss keeps its own variant for attention sinks + SWA.
     */
    public static void causalPrefill(
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> cK,
            MemoryView<MemorySegment> cV,
            int nHeads,
            int startPos,
            int seqLen,
            int headSize,
            int kvDim,
            int queryDim,
            int kvMul) {
        causalPrefill(
                q,
                out,
                cK,
                cV,
                nHeads,
                startPos,
                seqLen,
                headSize,
                kvDim,
                queryDim,
                kvMul,
                1.0f / (float) Math.sqrt(headSize));
    }

    /**
     * As above, with an explicit QK score {@code scale} (Granite uses a custom attention scale
     * rather than 1/sqrt(headSize)).
     */
    public static void causalPrefill(
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> cK,
            MemoryView<MemorySegment> cV,
            int nHeads,
            int startPos,
            int seqLen,
            int headSize,
            int kvDim,
            int queryDim,
            int kvMul,
            float scale) {
        Raw qRaw = Raw.f32(q, "q");
        Raw outRaw = Raw.f32(out, "out");
        Src ck = src(cK, "cK");
        Src cv = src(cV, "cV");
        if (ck.f16() != cv.f16()) {
            throw new IllegalArgumentException("cK and cV must have the same data type");
        }
        try {
            if (Segments.USE_VECTOR_API) {
                prefillVector(
                        qRaw, outRaw, ck, cv, ck, cv, false, nHeads, startPos, seqLen, headSize,
                        kvDim, queryDim, kvDim, kvMul, scale, 0, 0, null, false, null, 0);
            } else {
                prefillScalar(
                        qRaw, outRaw, ck, cv, ck, cv, false, nHeads, startPos, seqLen, headSize,
                        kvDim, queryDim, kvDim, kvMul, scale, 0, 0, null, false, null, 0);
            }
        } finally {
            Reference.reachabilityFence(q);
            Reference.reachabilityFence(out);
            Reference.reachabilityFence(cK);
            Reference.reachabilityFence(cV);
        }
    }

    /**
     * Sliding-window (or full) block-tiled flash attention over a SPLIT KV source: an
     * already-cached prefix (positions {@code < startPos}, stride {@code kvDim}, addressed through
     * the ring) followed by this chunk's freshly-projected K/V (positions {@code >= startPos},
     * stride {@code batchKvStride}).
     *
     * <p>{@code window <= 0} is unbounded (full causal); {@code window > 0} attends only {@code
     * [q-window+1, q]}. {@code ringMask} (= {@code ringLen-1}, a power-of-two mask, or {@code 0}
     * for a linear cache) maps a cache position to its physical slot - this is the SWA ring: a slot
     * is reused by {@code pos + ringLen}, which is provably out of every future window, so eviction
     * is a plain overwrite with no bookkeeping. {@code sinks} (nullable) is a per-head attention
     * sink: a virtual key with value 0, so it only adds {@code exp(sink-max)} to each row's softmax
     * denominator (folded once at the final normalize) - the "attend to nothing" escape valve that
     * keeps SWA stable as old keys are evicted. Online softmax + register-tiled QK/PV, parallel
     * over (head, query block); {@code scale} is the QK score scale. Used by LFM2.5 (full or
     * ring-SWA, no sinks) and gpt-oss (ring-SWA/full + sinks); the plain-causal single-source
     * models keep {@link #causalPrefill}.
     */
    public static void slidingWindowPrefill(
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> cK,
            MemoryView<MemorySegment> cV,
            MemoryView<MemorySegment> bK,
            MemoryView<MemorySegment> bV,
            int nHeads,
            int startPos,
            int seqLen,
            int headSize,
            int kvDim,
            int queryStride,
            int batchKvStride,
            int kvMul,
            float scale,
            int window,
            int ringMask,
            MemoryView<MemorySegment> sinks) {
        prefill(
                q,
                out,
                cK,
                cV,
                bK,
                bV,
                nHeads,
                startPos,
                seqLen,
                headSize,
                kvDim,
                queryStride,
                batchKvStride,
                kvMul,
                scale,
                window,
                ringMask,
                sinks,
                false,
                null,
                0);
    }

    /**
     * {@link #slidingWindowPrefill} with a relative-position bias and per-query sinks: {@code bias}
     * is {@code [seqLen * nHeads][extent]}, and a key {@code d < extent} positions behind query row
     * {@code i} of head {@code h} scores {@code bias[(i * nHeads + h) * extent + d]} more (farther
     * keys get none). {@code sinks} is then {@code [seqLen][nHeads]}, one sink per query row.
     */
    public static void relativePrefill(
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> cK,
            MemoryView<MemorySegment> cV,
            MemoryView<MemorySegment> bK,
            MemoryView<MemorySegment> bV,
            int nHeads,
            int startPos,
            int seqLen,
            int headSize,
            int kvDim,
            int queryStride,
            int batchKvStride,
            int kvMul,
            float scale,
            int window,
            int ringMask,
            MemoryView<MemorySegment> sinks,
            MemoryView<MemorySegment> bias,
            int extent) {
        prefill(
                q,
                out,
                cK,
                cV,
                bK,
                bV,
                nHeads,
                startPos,
                seqLen,
                headSize,
                kvDim,
                queryStride,
                batchKvStride,
                kvMul,
                scale,
                window,
                ringMask,
                sinks,
                false,
                bias,
                extent);
    }

    /**
     * Prefix-LM prefill: the chunk attends causally to the cached prefix ({@code startPos} keys)
     * but bidirectionally within itself (every chunk row sees every chunk row). Used for gemma
     * multimodal image blocks, which the decoder attends to non-causally
     * (mtmd_decode_use_non_causal).
     */
    public static void slidingWindowPrefill(
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> cK,
            MemoryView<MemorySegment> cV,
            MemoryView<MemorySegment> bK,
            MemoryView<MemorySegment> bV,
            int nHeads,
            int startPos,
            int seqLen,
            int headSize,
            int kvDim,
            int queryStride,
            int batchKvStride,
            int kvMul,
            float scale,
            int window,
            int ringMask,
            MemoryView<MemorySegment> sinks,
            boolean bidir) {
        prefill(
                q,
                out,
                cK,
                cV,
                bK,
                bV,
                nHeads,
                startPos,
                seqLen,
                headSize,
                kvDim,
                queryStride,
                batchKvStride,
                kvMul,
                scale,
                window,
                ringMask,
                sinks,
                bidir,
                null,
                0);
    }

    /**
     * Bidirectional (non-causal) full attention over a single K/V source (e.g. a ViT): every query
     * attends to every key. Online-softmax, no materialized score matrix; K/V may be F16. {@code
     * bK}/{@code bV} are the keys/values ([seqLen, kvDim]); {@code stride} is the per-row stride of
     * q/out.
     */
    public static void bidirectionalPrefill(
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> bK,
            MemoryView<MemorySegment> bV,
            int nHeads,
            int seqLen,
            int headSize,
            int kvDim,
            int stride,
            int kvMul,
            float scale) {
        prefill(
                q, out, bK, bV, bK, bV, nHeads, 0, seqLen, headSize, kvDim, stride, kvDim, kvMul,
                scale, 0, 0, null, true, null, 0);
    }

    private static void loadKvToArray(
            Src cache,
            Src batch,
            boolean splitKv,
            int startPos,
            int kvStart,
            int cacheCount,
            int batchCount,
            int kvDim,
            int batchKvStride,
            int kvHeadOffset,
            int ringMask,
            long[] kvOff,
            int headSize,
            float[] dst) {
        if (cacheCount > 0) {
            if (ringMask == 0 || !splitKv) {
                long baseOff = (long) kvStart * kvDim + kvHeadOffset;
                if (cache.f16()) {
                    decodeF16LinearToArray(
                            cache.raw(), baseOff, kvDim, cacheCount, headSize, dst, 0);
                } else {
                    copyF32LinearToArray(cache.raw(), baseOff, kvDim, cacheCount, headSize, dst, 0);
                }
            } else {
                if (cache.f16()) {
                    decodeF16ToArray(cache.raw(), kvOff, 0, cacheCount, headSize, dst, 0);
                } else {
                    copyF32ToArray(cache.raw(), kvOff, 0, cacheCount, headSize, dst, 0);
                }
            }
        }
        if (batchCount > 0) {
            long batchBase =
                    (long) (kvStart + cacheCount - startPos) * batchKvStride + kvHeadOffset;
            if (batch.f16()) {
                decodeF16LinearToArray(
                        batch.raw(),
                        batchBase,
                        batchKvStride,
                        batchCount,
                        headSize,
                        dst,
                        cacheCount);
            } else {
                copyF32LinearToArray(
                        batch.raw(),
                        batchBase,
                        batchKvStride,
                        batchCount,
                        headSize,
                        dst,
                        cacheCount);
            }
        }
    }

    private static void loadVBlocksToArray(
            Src cache,
            Src batch,
            boolean splitKv,
            int startPos,
            int kvStart,
            int cacheCount,
            int batchCount,
            int kvDim,
            int batchKvStride,
            int kvHeadOffset,
            int ringMask,
            long[] kvOff,
            int headSize,
            float[] dst,
            int totalRows) {
        if (cacheCount > 0) {
            if (ringMask == 0 || !splitKv) {
                long baseOff = (long) kvStart * kvDim + kvHeadOffset;
                if (cache.f16()) {
                    decodeF16LinearToVBlocks(
                            cache.raw(), baseOff, kvDim, cacheCount, headSize, dst, 0, totalRows);
                } else {
                    copyF32LinearToVBlocks(
                            cache.raw(), baseOff, kvDim, cacheCount, headSize, dst, 0, totalRows);
                }
            } else {
                if (cache.f16()) {
                    decodeF16ToVBlocks(
                            cache.raw(), kvOff, 0, cacheCount, headSize, dst, 0, totalRows);
                } else {
                    copyF32ToVBlocks(
                            cache.raw(), kvOff, 0, cacheCount, headSize, dst, 0, totalRows);
                }
            }
        }
        if (batchCount > 0) {
            long batchBase =
                    (long) (kvStart + cacheCount - startPos) * batchKvStride + kvHeadOffset;
            if (batch.f16()) {
                decodeF16LinearToVBlocks(
                        batch.raw(),
                        batchBase,
                        batchKvStride,
                        batchCount,
                        headSize,
                        dst,
                        cacheCount,
                        totalRows);
            } else {
                copyF32LinearToVBlocks(
                        batch.raw(),
                        batchBase,
                        batchKvStride,
                        batchCount,
                        headSize,
                        dst,
                        cacheCount,
                        totalRows);
            }
        }
    }

    private static void prefill(
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> cK,
            MemoryView<MemorySegment> cV,
            MemoryView<MemorySegment> bK,
            MemoryView<MemorySegment> bV,
            int nHeads,
            int startPos,
            int seqLen,
            int headSize,
            int kvDim,
            int queryStride,
            int batchKvStride,
            int kvMul,
            float scale,
            int window,
            int ringMask,
            MemoryView<MemorySegment> sinks,
            boolean bidir,
            MemoryView<MemorySegment> bias,
            int extent) {
        // ringMask must be all-ones (ringLen a power of two) for `pos & ringMask` to equal `pos %
        // ringLen`;
        // the authoritative fail-fast is the per-model config check (e.g. Llama.Configuration), at
        // model
        // creation time. This guards future ring adopters against a silently-wrong addressing mask.
        assert ringMask == 0 || (ringMask & (ringMask + 1)) == 0
                : "SWA ring length must be a power of two, got mask " + ringMask;
        Raw qRaw = Raw.f32(q, "q");
        Raw outRaw = Raw.f32(out, "out");
        Src ck = src(cK, "cK");
        Src cv = src(cV, "cV");
        if (ck.f16() != cv.f16()) {
            throw new IllegalArgumentException("cK and cV must have the same data type");
        }
        Src bk = src(bK, "bK");
        Src bv = src(bV, "bV");
        Raw sinksRaw = sinks != null ? Raw.f32(sinks, "sinks") : null;
        Raw biasRaw = bias != null ? Raw.f32(bias, "bias") : null;

        try {
            if (Segments.USE_VECTOR_API) {
                prefillVector(
                        qRaw,
                        outRaw,
                        ck,
                        cv,
                        bk,
                        bv,
                        true,
                        nHeads,
                        startPos,
                        seqLen,
                        headSize,
                        kvDim,
                        queryStride,
                        batchKvStride,
                        kvMul,
                        scale,
                        window,
                        ringMask,
                        sinksRaw,
                        bidir,
                        biasRaw,
                        extent);
            } else {
                prefillScalar(
                        qRaw,
                        outRaw,
                        ck,
                        cv,
                        bk,
                        bv,
                        true,
                        nHeads,
                        startPos,
                        seqLen,
                        headSize,
                        kvDim,
                        queryStride,
                        batchKvStride,
                        kvMul,
                        scale,
                        window,
                        ringMask,
                        sinksRaw,
                        bidir,
                        biasRaw,
                        extent);
            }
        } finally {
            Reference.reachabilityFence(q);
            Reference.reachabilityFence(out);
            Reference.reachabilityFence(cK);
            Reference.reachabilityFence(cV);
            Reference.reachabilityFence(bK);
            Reference.reachabilityFence(bV);
            Reference.reachabilityFence(sinks);
            Reference.reachabilityFence(bias);
        }
    }

    private static void prefillVector(
            Raw qRaw,
            Raw outRaw,
            Src ck,
            Src cv,
            Src bk,
            Src bv,
            boolean splitKv,
            int nHeads,
            int startPos,
            int seqLen,
            int headSize,
            int kvDim,
            int queryStride,
            int batchKvStride,
            int kvMul,
            float scale,
            int window,
            int ringMask,
            Raw sinksRaw,
            boolean bidir,
            Raw biasRaw,
            int extent) {
        if (seqLen <= 0) return;
        int bc = headSize <= 64 ? 128 : 64;
        int nKvHeads = Math.max(1, nHeads / kvMul);
        int threads = Parallel.threads();
        int qBlocks128 = (seqLen + 127) / 128;
        int qBlocks64 = (seqLen + 63) / 64;
        int qBlocks32 = (seqLen + 31) / 32;
        final int br;
        final int groupSize;
        if (headSize <= 64 && nKvHeads * qBlocks128 >= 2 * threads) {
            br = 128;
            groupSize = kvMul;
        } else if (nKvHeads * qBlocks64 >= 2 * threads) {
            br = 64;
            groupSize = kvMul;
        } else if (startPos < seqLen && nKvHeads * qBlocks32 >= 2 * threads) {
            br = 32;
            groupSize = kvMul;
        } else {
            br = 64;
            int chosen = 1;
            for (int g = kvMul; g >= 1; g--) {
                if (kvMul % g == 0 && (nHeads / g) * qBlocks64 >= threads) {
                    chosen = g;
                    break;
                }
            }
            groupSize = chosen;
        }

        int attStart = window > 0 ? Math.max(0, startPos - window + 1) : 0;
        int nQBlocks = (seqLen + br - 1) / br;
        int nGroups = nHeads / groupSize;
        int len = Segments.F_SPECIES.length();
        boolean vBlocked = len == 16 && headSize > 64 && (headSize & 63) == 0;
        int nStripsMax = (bc + len - 1) / len;
        int sStrideMax = nStripsMax * len;

        Parallel.shared()
                .run(
                        nGroups * nQBlocks,
                        (idx, slot) -> {
                            int qb = (nQBlocks - 1) - (idx / nGroups);
                            int gIdx = idx % nGroups;
                            int qStart = qb * br;
                            int qEnd = Math.min(seqLen, qStart + br);
                            int brRows = qEnd - qStart;
                            int h0 = gIdx * groupSize;
                            int kvHeadOffset = (h0 / kvMul) * headSize;

                            Buffers buffers = buffers(slot);
                            float[] qBuf = buffers.ensureQBuf(groupSize * brRows * headSize);
                            float[] oBuf = buffers.ensureOBuf(groupSize * brRows * headSize);
                            float[] M = buffers.ensureM(groupSize * brRows);
                            double[] L = buffers.ensureL(groupSize * brRows);
                            float[] S = buffers.ensureS(groupSize * brRows * sStrideMax);
                            float[] kPanel = buffers.ensureKPanel(nStripsMax * headSize * len);
                            float[] kvTmp = buffers.ensureKvTmp(bc * headSize);
                            long[] kvOff =
                                    (splitKv && ringMask != 0) ? buffers.ensureKvOff(bc) : null;

                            for (int g = 0; g < groupSize; g++) {
                                int row0 = g * brRows;
                                packScaledQToArray(
                                        qRaw,
                                        qStart,
                                        queryStride,
                                        (h0 + g) * headSize,
                                        brRows,
                                        headSize,
                                        scale,
                                        qBuf,
                                        row0);
                            }
                            Arrays.fill(oBuf, 0, groupSize * brRows * headSize, 0f);
                            Arrays.fill(M, 0, groupSize * brRows, Float.NEGATIVE_INFINITY);
                            Arrays.fill(L, 0, groupSize * brRows, 0.0);

                            int blockMaxQ = bidir ? startPos + seqLen - 1 : startPos + qEnd - 1;
                            int firstKv = attStart;
                            if (window > 0) {
                                int lowest = Math.max(attStart, startPos + qStart - window + 1);
                                firstKv = attStart + (lowest - attStart) / bc * bc;
                            }
                            for (int kvStart = firstKv; kvStart <= blockMaxQ; kvStart += bc) {
                                int kvEnd = Math.min(seqLen + startPos, kvStart + bc);
                                int bcRows = kvEnd - kvStart;
                                if (bcRows <= 0) continue;

                                int validRowStart =
                                        bidir ? 0 : Math.max(0, kvStart - (startPos + qStart));
                                int validRowEnd =
                                        (!bidir && window > 0)
                                                ? Math.min(
                                                        brRows,
                                                        kvEnd + window - 1 - (startPos + qStart))
                                                : brRows;
                                int validRows = validRowEnd - validRowStart;
                                if (validRows <= 0) continue;

                                int nStrips = (bcRows + len - 1) / len;
                                int sStride = nStrips * len;
                                int cacheCount =
                                        splitKv
                                                ? Math.max(0, Math.min(bcRows, startPos - kvStart))
                                                : bcRows;
                                int batchCount = bcRows - cacheCount;
                                if (kvOff != null && cacheCount > 0) {
                                    for (int j = 0; j < cacheCount; j++) {
                                        int kvPos = kvStart + j;
                                        kvOff[j] = (long) (kvPos & ringMask) * kvDim + kvHeadOffset;
                                    }
                                }

                                // K phase: stage K into kvTmp, transpose to kPanel, run QK^T +
                                // softmax for each head in the group
                                loadKvToArray(
                                        ck,
                                        bk,
                                        splitKv,
                                        startPos,
                                        kvStart,
                                        cacheCount,
                                        batchCount,
                                        kvDim,
                                        batchKvStride,
                                        kvHeadOffset,
                                        ringMask,
                                        kvOff,
                                        headSize,
                                        kvTmp);
                                transposeKToPanel(kvTmp, bcRows, headSize, kPanel);

                                for (int g = 0; g < groupSize; g++) {
                                    int h = h0 + g;
                                    int qRow0 = g * brRows;
                                    int sGroupBase = qRow0 * sStride;
                                    for (int i0 = 0; i0 < brRows; i0 += 8) {
                                        int subRows = Math.min(8, brRows - i0);
                                        if (!bidir
                                                && (i0 + subRows - 1 < validRowStart
                                                        || i0 >= validRowEnd)) {
                                            continue;
                                        }
                                        qkPanel(
                                                qBuf,
                                                qRow0 + i0,
                                                subRows,
                                                headSize,
                                                kPanel,
                                                nStrips,
                                                S,
                                                sGroupBase + i0 * sStride,
                                                sStride);

                                        for (int i = i0; i < i0 + subRows; i++) {
                                            int globalQ = qStart + i + startPos;
                                            int qAttStart =
                                                    window > 0
                                                            ? Math.max(0, globalQ - window + 1)
                                                            : 0;
                                            int rowBase = sGroupBase + i * sStride;
                                            int lo =
                                                    Math.min(
                                                            bcRows,
                                                            Math.max(0, qAttStart - kvStart));
                                            int hi =
                                                    bidir
                                                            ? bcRows
                                                            : Math.min(
                                                                    bcRows, globalQ - kvStart + 1);
                                            if (hi <= lo) {
                                                Arrays.fill(S, rowBase, rowBase + bcRows, 0f);
                                                continue;
                                            }
                                            if (lo > 0) Arrays.fill(S, rowBase, rowBase + lo, 0f);
                                            if (hi < bcRows)
                                                Arrays.fill(S, rowBase + hi, rowBase + bcRows, 0f);
                                            if (biasRaw != null) {
                                                int nearest = globalQ - kvStart;
                                                long row =
                                                        ((long) (qStart + i) * nHeads + h) * extent;
                                                for (int j = Math.max(lo, nearest - extent + 1);
                                                        j < hi;
                                                        j++) {
                                                    S[rowBase + j] +=
                                                            readFloat(
                                                                    biasRaw.vseg(),
                                                                    biasRaw.vbase()
                                                                            + (row + nearest - j)
                                                                                    * Float.BYTES);
                                                }
                                            }
                                            float blockMax = rowMax(S, rowBase + lo, hi - lo);
                                            int mlIdx = qRow0 + i;
                                            float rowM = M[mlIdx];
                                            double rowL = L[mlIdx];
                                            float newMax = Math.max(rowM, blockMax);
                                            if (newMax > rowM) {
                                                float rst = FastMath.expNeg(rowM - newMax);
                                                if (rowM != Float.NEGATIVE_INFINITY) {
                                                    normalizeArray(
                                                            oBuf, mlIdx * headSize, headSize, rst);
                                                }
                                                rowL *= rst;
                                                rowM = newMax;
                                            }
                                            M[mlIdx] = rowM;
                                            L[mlIdx] =
                                                    rowL
                                                            + expRowInPlace(
                                                                    S, rowBase + lo, hi - lo, rowM);
                                        }
                                    }
                                }

                                // V phase: reuse kvTmp for V so K and V never evict each other
                                int firstRowKeys =
                                        bidir
                                                ? -1
                                                : (startPos + qStart + validRowStart) - kvStart + 1;
                                if (vBlocked) {
                                    loadVBlocksToArray(
                                            cv,
                                            bv,
                                            splitKv,
                                            startPos,
                                            kvStart,
                                            cacheCount,
                                            batchCount,
                                            kvDim,
                                            batchKvStride,
                                            kvHeadOffset,
                                            ringMask,
                                            kvOff,
                                            headSize,
                                            kvTmp,
                                            bcRows);
                                    int blockElems = bcRows * 64;
                                    for (int db = 0, dOff = 0; dOff < headSize; db++, dOff += 64) {
                                        int vBlockBase = db * blockElems;
                                        for (int g = 0; g < groupSize; g++) {
                                            int qRow0 = g * brRows + validRowStart;
                                            pvArrayBlock64(
                                                    oBuf,
                                                    qRow0,
                                                    validRows,
                                                    headSize,
                                                    dOff,
                                                    kvTmp,
                                                    vBlockBase,
                                                    bcRows,
                                                    S,
                                                    qRow0 * sStride,
                                                    sStride,
                                                    firstRowKeys);
                                        }
                                    }
                                } else {
                                    loadKvToArray(
                                            cv,
                                            bv,
                                            splitKv,
                                            startPos,
                                            kvStart,
                                            cacheCount,
                                            batchCount,
                                            kvDim,
                                            batchKvStride,
                                            kvHeadOffset,
                                            ringMask,
                                            kvOff,
                                            headSize,
                                            kvTmp);
                                    for (int g = 0; g < groupSize; g++) {
                                        int qRow0 = g * brRows + validRowStart;
                                        pvArray(
                                                oBuf,
                                                qRow0,
                                                validRows,
                                                headSize,
                                                kvTmp,
                                                bcRows,
                                                S,
                                                qRow0 * sStride,
                                                sStride);
                                    }
                                }
                            }

                            if (sinksRaw == null) {
                                for (int g = 0; g < groupSize; g++) {
                                    int hHead = (h0 + g) * headSize;
                                    int qRow0 = g * brRows;
                                    for (int i = 0; i < brRows; i++) {
                                        int mlIdx = qRow0 + i;
                                        float inv = L[mlIdx] == 0.0 ? 0f : (float) (1.0 / L[mlIdx]);
                                        storeNormalized(
                                                oBuf,
                                                mlIdx * headSize,
                                                outRaw,
                                                (long) (qStart + i) * queryStride + hHead,
                                                headSize,
                                                inv);
                                    }
                                }
                            } else {
                                for (int g = 0; g < groupSize; g++) {
                                    int h = h0 + g;
                                    int hHead = h * headSize;
                                    int qRow0 = g * brRows;
                                    for (int i = 0; i < brRows; i++) {
                                        int mlIdx = qRow0 + i;
                                        long sinkRow =
                                                biasRaw != null ? (long) (qStart + i) * nHeads : 0;
                                        float inv =
                                                sinkInvDenom(
                                                        M[mlIdx], L[mlIdx], sinksRaw, sinkRow + h);
                                        storeNormalized(
                                                oBuf,
                                                mlIdx * headSize,
                                                outRaw,
                                                (long) (qStart + i) * queryStride + hHead,
                                                headSize,
                                                inv);
                                    }
                                }
                            }
                        });
    }

    private static void prefillScalar(
            Raw qRaw,
            Raw outRaw,
            Src ck,
            Src cv,
            Src bk,
            Src bv,
            boolean splitKv,
            int nHeads,
            int startPos,
            int seqLen,
            int headSize,
            int kvDim,
            int queryStride,
            int batchKvStride,
            int kvMul,
            float scale,
            int window,
            int ringMask,
            Raw sinksRaw,
            boolean bidir,
            Raw biasRaw,
            int extent) {
        int attStart = window > 0 ? Math.max(0, startPos - window + 1) : 0;
        int nQBlocks = (seqLen + Br - 1) / Br;
        Parallel.shared()
                .run(
                        nHeads * nQBlocks,
                        (idx, slot) -> {
                            int h = idx / nQBlocks;
                            int qStart = (idx % nQBlocks) * Br;
                            Buffers buffers = buffers(slot);
                            float[] S = buffers.ensureS(Br * Bc);
                            float[] M = buffers.ensureM(Br);
                            double[] L = buffers.ensureL(Br);
                            long[] kvOff = buffers.ensureKvOff(Bc);
                            int hHead = h * headSize;
                            int kvHeadOffset = (h / kvMul) * headSize;

                            int qEnd = Math.min(seqLen, qStart + Br);
                            int BrRows = qEnd - qStart;
                            for (int i = 0; i < BrRows; i++) {
                                M[i] = Float.NEGATIVE_INFINITY;
                                L[i] = 0.0;
                                fillF32(
                                        outRaw,
                                        (long) (qStart + i) * queryStride + hHead,
                                        headSize,
                                        0f);
                            }

                            int blockMaxQ = bidir ? startPos + seqLen - 1 : startPos + qEnd - 1;
                            int firstKv = attStart;
                            if (window > 0) {
                                int lowest = Math.max(attStart, startPos + qStart - window + 1);
                                firstKv = attStart + (lowest - attStart) / Bc * Bc;
                            }
                            for (int kvStart = firstKv; kvStart <= blockMaxQ; kvStart += Bc) {
                                int kvEnd = Math.min(seqLen + startPos, kvStart + Bc);
                                int BcRows = kvEnd - kvStart;
                                if (BcRows <= 0) continue;

                                int cacheCount =
                                        splitKv
                                                ? Math.max(0, Math.min(BcRows, startPos - kvStart))
                                                : BcRows;
                                for (int j = 0; j < BcRows; j++) {
                                    int kvPos = kvStart + j;
                                    kvOff[j] =
                                            (!splitKv || kvPos < startPos)
                                                    ? (long)
                                                                            (ringMask != 0
                                                                                            && splitKv
                                                                                    ? (kvPos
                                                                                            & ringMask)
                                                                                    : kvPos)
                                                                    * kvDim
                                                            + kvHeadOffset
                                                    : (long) (kvPos - startPos) * batchKvStride
                                                            + kvHeadOffset;
                                }

                                for (int i = 0; i < BrRows; i++) {
                                    int qOffset = (qStart + i) * queryStride + hHead;
                                    int rowBase = i * BcRows;
                                    for (int j = 0; j < BcRows; j++) {
                                        S[rowBase + j] =
                                                dotQK(
                                                                qRaw,
                                                                qOffset,
                                                                j < cacheCount ? ck : bk,
                                                                kvOff[j],
                                                                headSize)
                                                        * scale;
                                    }
                                    int globalQ = qStart + i + startPos;
                                    int qAttStart =
                                            window > 0 ? Math.max(0, globalQ - window + 1) : 0;
                                    int lo = Math.min(BcRows, Math.max(0, qAttStart - kvStart));
                                    int hi =
                                            bidir
                                                    ? BcRows
                                                    : Math.min(BcRows, globalQ - kvStart + 1);
                                    if (hi <= lo) {
                                        Arrays.fill(S, rowBase, rowBase + BcRows, 0f);
                                        continue;
                                    }
                                    Arrays.fill(S, rowBase, rowBase + lo, 0f);
                                    Arrays.fill(S, rowBase + hi, rowBase + BcRows, 0f);
                                    if (biasRaw != null) {
                                        int nearest = globalQ - kvStart;
                                        long row = ((long) (qStart + i) * nHeads + h) * extent;
                                        for (int j = Math.max(lo, nearest - extent + 1);
                                                j < hi;
                                                j++) {
                                            S[rowBase + j] +=
                                                    readFloat(
                                                            biasRaw.vseg(),
                                                            biasRaw.vbase()
                                                                    + (row + nearest - j)
                                                                            * Float.BYTES);
                                        }
                                    }
                                    float blockMax = rowMax(S, rowBase + lo, hi - lo);
                                    float rowM = M[i];
                                    double rowL = L[i];
                                    float newMax = Math.max(rowM, blockMax);
                                    if (newMax > rowM) {
                                        float rst = FastMath.expNeg(rowM - newMax);
                                        normalize(
                                                outRaw,
                                                (qStart + i) * queryStride + hHead,
                                                headSize,
                                                rst);
                                        rowL *= rst;
                                        rowM = newMax;
                                    }
                                    M[i] = rowM;
                                    L[i] = rowL + expRowInPlace(S, rowBase + lo, hi - lo, rowM);
                                }

                                for (int i = 0; i < BrRows; i++) {
                                    int oOffset = (qStart + i) * queryStride + hHead;
                                    int rowBase = i * BcRows;
                                    for (int j = 0; j < BcRows; j++) {
                                        float p = S[rowBase + j];
                                        if (p != 0f)
                                            accumulate(
                                                    outRaw,
                                                    oOffset,
                                                    j < cacheCount ? cv : bv,
                                                    kvOff[j],
                                                    headSize,
                                                    p);
                                    }
                                }
                            }

                            if (sinksRaw == null) {
                                for (int i = 0; i < BrRows; i++) {
                                    normalize(
                                            outRaw,
                                            (qStart + i) * queryStride + hHead,
                                            headSize,
                                            (float) (1.0 / L[i]));
                                }
                            } else {
                                for (int i = 0; i < BrRows; i++) {
                                    long sinkRow =
                                            biasRaw != null ? (long) (qStart + i) * nHeads : 0;
                                    float inv = sinkInvDenom(M[i], L[i], sinksRaw, sinkRow + h);
                                    normalize(
                                            outRaw,
                                            (qStart + i) * queryStride + hHead,
                                            headSize,
                                            inv);
                                }
                            }
                        });
    }

    /**
     * Online-softmax attention for a SINGLE query position (decode), parallel over heads. Streams
     * keys with a running max/sum so the score row is never materialized. The decode counterpart to
     * {@link #slidingWindowPrefill}; shared by every model's {@code seqLen == 1} path.
     *
     * <p>Keys/values for positions {@code [attStart, position)} come from the cache {@code cK/cV},
     * ring-addressed via {@code ringMask} ({@code = window-1} for SWA, {@code 0} for a linear
     * cache). The current token (position {@code position}) is read from the batch buffer {@code
     * bK/bV} at {@code (head/kvMul)*headSize} when {@code bK != null}; when {@code bK == null} the
     * caller has already written the current token into the cache, so it is read from there like
     * any other key. Each score is multiplied by {@code scale}. {@code sinks} (nullable) is a
     * per-head attention sink: a virtual key (score=sink, value 0) that adds {@code exp(sink-max)}
     * to the denominator only. Writes the attention output into {@code out} (heads packed at stride
     * {@code headSize}).
     */
    static void rollingDecode(
            Raw q,
            Raw out,
            Src cK,
            Src cV,
            Src bK,
            Src bV,
            int nHeads,
            int position,
            int attStart,
            int headSize,
            int kvDim,
            int kvMul,
            float scale,
            int ringMask,
            Raw sinks,
            Raw bias,
            int extent) {
        Parallel.forLoop(
                0,
                nHeads,
                h -> {
                    int kvHeadOffset = (h / kvMul) * headSize;
                    int qOff = h * headSize;
                    fillF32(out, qOff, headSize, 0f);
                    float m = Float.NEGATIVE_INFINITY;
                    double l = 0.0;
                    for (int t = attStart; t <= position; t++) {
                        boolean cur = bK != null && t >= position;
                        long off =
                                cur
                                        ? kvHeadOffset
                                        : ((long) (ringMask != 0 ? (t & ringMask) : t) * kvDim
                                                + kvHeadOffset);
                        float score = dotQK(q, qOff, cur ? bK : cK, off, headSize) * scale;
                        if (bias != null) score += relativeBias(bias, h, position - t, extent);
                        if (score > m) { // new running max -> rescale accumulator
                            float rescale = (float) Math.exp(m - score);
                            FlashAttention.normalize(out, qOff, headSize, rescale);
                            l *= rescale;
                            m = score;
                        }
                        float p = (float) Math.exp(score - m);
                        FlashAttention.accumulate(out, qOff, cur ? bV : cV, off, headSize, p);
                        l += p;
                    }
                    if (sinks == null) {
                        normalize(out, qOff, headSize, (float) (1.0 / l));
                    } else { // fold the per-head sink into the denominator
                        normalize(out, qOff, headSize, sinkInvDenom(m, l, sinks, h));
                    }
                });
    }

    /** Head {@code h}'s bias for a key {@code distance} behind the one decode query. */
    @AlwaysInline("hot scalar helper in attention inner loops")
    private static float relativeBias(Raw bias, int h, int distance, int extent) {
        return distance < extent
                ? readFloat(
                        bias.vseg(), bias.vbase() + ((long) h * extent + distance) * Float.BYTES)
                : 0f;
    }

    /**
     * Reusable per-sequence scratch for {@link #flashDecode} partials (one per {@code State}).
     * Draws from the state's arena so it dies with the state - it is state memory, and an ofAuto
     * buffer here survived close() in every family (plus one orphaned copy per lazy regrowth).
     */
    public static final class DecodeScratch {
        private final MemoryAllocator<MemorySegment> allocator;
        MemorySegment o;
        float[] m;
        double[] l;

        public DecodeScratch(MemoryAllocator<MemorySegment> allocator) {
            this.allocator = allocator;
        }

        void ensure(int totalPartials, int headSize) {
            long oBytes = (long) totalPartials * headSize * Float.BYTES;
            if (o == null || o.byteSize() < oBytes) o = allocator.allocateMemory(oBytes, 64).base();
            if (m == null || m.length < totalPartials) m = new float[totalPartials];
            if (l == null || l.length < totalPartials) l = new double[totalPartials];
        }

        private Raw oRaw() {
            return new Raw(Segments.vectorSegment(o), Segments.vectorBase(o));
        }
    }

    /**
     * Flash-decoding for a SINGLE query (decode): same result as {@link #rollingDecode} but the
     * attended range is split into {@code nPartitions} slices computed in parallel - each does its
     * own online softmax into a partial (O, m, l), then the partials are merged per head. Breaking
     * the long serial running-max/sum chain across cores lowers per-token latency at long context
     * (measured +3% at 4k, +10% at 16k on a 32-head model). Below {@link
     * RuntimeFlags#DECODE_BLOCK_SIZE} keys there is nothing to gain, so it falls through to {@link
     * #rollingDecode}. All other arguments (cache ± batch buffer, {@code ringMask}, {@code scale},
     * {@code sinks}) match {@code rollingDecode}.
     */
    public static void flashDecode(
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> cK,
            MemoryView<MemorySegment> cV,
            MemoryView<MemorySegment> bK,
            MemoryView<MemorySegment> bV,
            int nHeads,
            int position,
            int attStart,
            int headSize,
            int kvDim,
            int kvMul,
            float scale,
            int ringMask,
            MemoryView<MemorySegment> sinks,
            DecodeScratch scratch) {
        flashDecode(
                q, out, cK, cV, bK, bV, nHeads, position, attStart, headSize, kvDim, kvMul, scale,
                ringMask, sinks, null, 0, scratch);
    }

    /**
     * {@link #flashDecode} with the relative-position bias of {@link #relativePrefill}: {@code
     * bias} is {@code [nHeads][extent]} for the one query.
     */
    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkDecode64G2(
            float[] qBuf, int qRow0, float[] kBuf, int nKeys, float[] S, int s0, int s1) {
        var sp = Segments.F_SPECIES;
        int qb0 = qRow0 * 64, qb1 = qb0 + 64;
        FloatVector q00 = FloatVector.fromArray(sp, qBuf, qb0);
        FloatVector q01 = FloatVector.fromArray(sp, qBuf, qb0 + 16);
        FloatVector q02 = FloatVector.fromArray(sp, qBuf, qb0 + 32);
        FloatVector q03 = FloatVector.fromArray(sp, qBuf, qb0 + 48);
        FloatVector q10 = FloatVector.fromArray(sp, qBuf, qb1);
        FloatVector q11 = FloatVector.fromArray(sp, qBuf, qb1 + 16);
        FloatVector q12 = FloatVector.fromArray(sp, qBuf, qb1 + 32);
        FloatVector q13 = FloatVector.fromArray(sp, qBuf, qb1 + 48);
        int k = 0;
        int kb = 0;
        for (; k + 1 < nKeys; k += 2, kb += 128) {
            FloatVector k00 = FloatVector.fromArray(sp, kBuf, kb);
            FloatVector k01 = FloatVector.fromArray(sp, kBuf, kb + 16);
            FloatVector k02 = FloatVector.fromArray(sp, kBuf, kb + 32);
            FloatVector k03 = FloatVector.fromArray(sp, kBuf, kb + 48);
            FloatVector a00 = q00.mul(k00);
            a00 = q01.fma(k01, a00);
            a00 = q02.fma(k02, a00);
            a00 = q03.fma(k03, a00);
            FloatVector a10 = q10.mul(k00);
            a10 = q11.fma(k01, a10);
            a10 = q12.fma(k02, a10);
            a10 = q13.fma(k03, a10);
            FloatVector k10 = FloatVector.fromArray(sp, kBuf, kb + 64);
            FloatVector k11 = FloatVector.fromArray(sp, kBuf, kb + 80);
            FloatVector k12 = FloatVector.fromArray(sp, kBuf, kb + 96);
            FloatVector k13 = FloatVector.fromArray(sp, kBuf, kb + 112);
            FloatVector a01 = q00.mul(k10);
            a01 = q01.fma(k11, a01);
            a01 = q02.fma(k12, a01);
            a01 = q03.fma(k13, a01);
            FloatVector a11 = q10.mul(k10);
            a11 = q11.fma(k11, a11);
            a11 = q12.fma(k12, a11);
            a11 = q13.fma(k13, a11);
            S[s0 + k] = a00.reduceLanes(VectorOperators.ADD);
            S[s0 + k + 1] = a01.reduceLanes(VectorOperators.ADD);
            S[s1 + k] = a10.reduceLanes(VectorOperators.ADD);
            S[s1 + k + 1] = a11.reduceLanes(VectorOperators.ADD);
        }
        for (; k < nKeys; k++, kb += 64) {
            FloatVector k0 = FloatVector.fromArray(sp, kBuf, kb);
            FloatVector k1 = FloatVector.fromArray(sp, kBuf, kb + 16);
            FloatVector k2 = FloatVector.fromArray(sp, kBuf, kb + 32);
            FloatVector k3 = FloatVector.fromArray(sp, kBuf, kb + 48);
            FloatVector a0 = q00.mul(k0);
            a0 = q01.fma(k1, a0);
            a0 = q02.fma(k2, a0);
            a0 = q03.fma(k3, a0);
            FloatVector a1 = q10.mul(k0);
            a1 = q11.fma(k1, a1);
            a1 = q12.fma(k2, a1);
            a1 = q13.fma(k3, a1);
            S[s0 + k] = a0.reduceLanes(VectorOperators.ADD);
            S[s1 + k] = a1.reduceLanes(VectorOperators.ADD);
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkDecode64G4(
            float[] qBuf, int qRow0, float[] kBuf, int nKeys, float[] S, int sRow0, int sStride) {
        var sp = Segments.F_SPECIES;
        int qb0 = qRow0 * 64, qb1 = qb0 + 64, qb2 = qb1 + 64, qb3 = qb2 + 64;
        FloatVector q00 = FloatVector.fromArray(sp, qBuf, qb0);
        FloatVector q01 = FloatVector.fromArray(sp, qBuf, qb0 + 16);
        FloatVector q02 = FloatVector.fromArray(sp, qBuf, qb0 + 32);
        FloatVector q03 = FloatVector.fromArray(sp, qBuf, qb0 + 48);
        FloatVector q10 = FloatVector.fromArray(sp, qBuf, qb1);
        FloatVector q11 = FloatVector.fromArray(sp, qBuf, qb1 + 16);
        FloatVector q12 = FloatVector.fromArray(sp, qBuf, qb1 + 32);
        FloatVector q13 = FloatVector.fromArray(sp, qBuf, qb1 + 48);
        FloatVector q20 = FloatVector.fromArray(sp, qBuf, qb2);
        FloatVector q21 = FloatVector.fromArray(sp, qBuf, qb2 + 16);
        FloatVector q22 = FloatVector.fromArray(sp, qBuf, qb2 + 32);
        FloatVector q23 = FloatVector.fromArray(sp, qBuf, qb2 + 48);
        FloatVector q30 = FloatVector.fromArray(sp, qBuf, qb3);
        FloatVector q31 = FloatVector.fromArray(sp, qBuf, qb3 + 16);
        FloatVector q32 = FloatVector.fromArray(sp, qBuf, qb3 + 32);
        FloatVector q33 = FloatVector.fromArray(sp, qBuf, qb3 + 48);
        int sr0 = sRow0, sr1 = sr0 + sStride, sr2 = sr1 + sStride, sr3 = sr2 + sStride;
        for (int k = 0, kb = 0; k < nKeys; k++, kb += 64) {
            FloatVector k0 = FloatVector.fromArray(sp, kBuf, kb);
            FloatVector k1 = FloatVector.fromArray(sp, kBuf, kb + 16);
            FloatVector k2 = FloatVector.fromArray(sp, kBuf, kb + 32);
            FloatVector k3 = FloatVector.fromArray(sp, kBuf, kb + 48);
            FloatVector a0 = q00.mul(k0);
            a0 = q01.fma(k1, a0);
            a0 = q02.fma(k2, a0);
            a0 = q03.fma(k3, a0);
            FloatVector a1 = q10.mul(k0);
            a1 = q11.fma(k1, a1);
            a1 = q12.fma(k2, a1);
            a1 = q13.fma(k3, a1);
            FloatVector a2 = q20.mul(k0);
            a2 = q21.fma(k1, a2);
            a2 = q22.fma(k2, a2);
            a2 = q23.fma(k3, a2);
            FloatVector a3 = q30.mul(k0);
            a3 = q31.fma(k1, a3);
            a3 = q32.fma(k2, a3);
            a3 = q33.fma(k3, a3);
            S[sr0 + k] = a0.reduceLanes(VectorOperators.ADD);
            S[sr1 + k] = a1.reduceLanes(VectorOperators.ADD);
            S[sr2 + k] = a2.reduceLanes(VectorOperators.ADD);
            S[sr3 + k] = a3.reduceLanes(VectorOperators.ADD);
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkDecode64G1(
            float[] qBuf, int qRow0, float[] kBuf, int nKeys, float[] S, int s0) {
        var sp = Segments.F_SPECIES;
        int qb = qRow0 * 64;
        FloatVector q0 = FloatVector.fromArray(sp, qBuf, qb);
        FloatVector q1 = FloatVector.fromArray(sp, qBuf, qb + 16);
        FloatVector q2 = FloatVector.fromArray(sp, qBuf, qb + 32);
        FloatVector q3 = FloatVector.fromArray(sp, qBuf, qb + 48);
        int k = 0;
        int kb = 0;
        for (; k + 3 < nKeys; k += 4, kb += 256) {
            FloatVector a0 = q0.mul(FloatVector.fromArray(sp, kBuf, kb));
            a0 = q1.fma(FloatVector.fromArray(sp, kBuf, kb + 16), a0);
            a0 = q2.fma(FloatVector.fromArray(sp, kBuf, kb + 32), a0);
            a0 = q3.fma(FloatVector.fromArray(sp, kBuf, kb + 48), a0);

            FloatVector a1 = q0.mul(FloatVector.fromArray(sp, kBuf, kb + 64));
            a1 = q1.fma(FloatVector.fromArray(sp, kBuf, kb + 80), a1);
            a1 = q2.fma(FloatVector.fromArray(sp, kBuf, kb + 96), a1);
            a1 = q3.fma(FloatVector.fromArray(sp, kBuf, kb + 112), a1);

            FloatVector a2 = q0.mul(FloatVector.fromArray(sp, kBuf, kb + 128));
            a2 = q1.fma(FloatVector.fromArray(sp, kBuf, kb + 144), a2);
            a2 = q2.fma(FloatVector.fromArray(sp, kBuf, kb + 160), a2);
            a2 = q3.fma(FloatVector.fromArray(sp, kBuf, kb + 176), a2);

            FloatVector a3 = q0.mul(FloatVector.fromArray(sp, kBuf, kb + 192));
            a3 = q1.fma(FloatVector.fromArray(sp, kBuf, kb + 208), a3);
            a3 = q2.fma(FloatVector.fromArray(sp, kBuf, kb + 224), a3);
            a3 = q3.fma(FloatVector.fromArray(sp, kBuf, kb + 240), a3);

            S[s0 + k] = a0.reduceLanes(VectorOperators.ADD);
            S[s0 + k + 1] = a1.reduceLanes(VectorOperators.ADD);
            S[s0 + k + 2] = a2.reduceLanes(VectorOperators.ADD);
            S[s0 + k + 3] = a3.reduceLanes(VectorOperators.ADD);
        }
        for (; k < nKeys; k++, kb += 64) {
            FloatVector a = q0.mul(FloatVector.fromArray(sp, kBuf, kb));
            a = q1.fma(FloatVector.fromArray(sp, kBuf, kb + 16), a);
            a = q2.fma(FloatVector.fromArray(sp, kBuf, kb + 32), a);
            a = q3.fma(FloatVector.fromArray(sp, kBuf, kb + 48), a);
            S[s0 + k] = a.reduceLanes(VectorOperators.ADD);
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkDecodeGenericG2(
            float[] qBuf,
            int qRow0,
            int headSize,
            float[] kBuf,
            int nKeys,
            float[] S,
            int s0,
            int s1) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int bound = sp.loopBound(headSize);
        int qb0 = qRow0 * headSize, qb1 = qb0 + headSize;
        for (int k = 0, kb = 0; k < nKeys; k++, kb += headSize) {
            FloatVector a0 = FloatVector.zero(sp), a1 = a0;
            for (int d = 0; d < bound; d += len) {
                FloatVector kv = FloatVector.fromArray(sp, kBuf, kb + d);
                a0 = FloatVector.fromArray(sp, qBuf, qb0 + d).fma(kv, a0);
                a1 = FloatVector.fromArray(sp, qBuf, qb1 + d).fma(kv, a1);
            }
            float r0 = a0.reduceLanes(VectorOperators.ADD);
            float r1 = a1.reduceLanes(VectorOperators.ADD);
            for (int d = bound; d < headSize; d++) {
                float kv = kBuf[kb + d];
                r0 += qBuf[qb0 + d] * kv;
                r1 += qBuf[qb1 + d] * kv;
            }
            S[s0 + k] = r0;
            S[s1 + k] = r1;
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkDecodeGenericG1(
            float[] qBuf, int qRow0, int headSize, float[] kBuf, int nKeys, float[] S, int s0) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int bound = sp.loopBound(headSize);
        int qb = qRow0 * headSize;
        for (int k = 0, kb = 0; k < nKeys; k++, kb += headSize) {
            FloatVector a = FloatVector.zero(sp);
            for (int d = 0; d < bound; d += len) {
                a =
                        FloatVector.fromArray(sp, qBuf, qb + d)
                                .fma(FloatVector.fromArray(sp, kBuf, kb + d), a);
            }
            float r = a.reduceLanes(VectorOperators.ADD);
            for (int d = bound; d < headSize; d++) {
                r += qBuf[qb + d] * kBuf[kb + d];
            }
            S[s0 + k] = r;
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkDecodeWideG4(
            float[] qBuf,
            int qRow0,
            int headSize,
            float[] kBuf,
            int nKeys,
            float[] S,
            int sRow0,
            int sStride) {
        var sp = Segments.F_SPECIES;
        int qb0 = qRow0 * headSize,
                qb1 = qb0 + headSize,
                qb2 = qb1 + headSize,
                qb3 = qb2 + headSize;
        int sr0 = sRow0, sr1 = sr0 + sStride, sr2 = sr1 + sStride, sr3 = sr2 + sStride;
        for (int k = 0, kb = 0; k < nKeys; k++, kb += headSize) {
            FloatVector a0 = FloatVector.zero(sp), a1 = a0, a2 = a0, a3 = a0;
            for (int d = 0; d < headSize; d += 64) {
                FloatVector k0 = FloatVector.fromArray(sp, kBuf, kb + d);
                FloatVector k1 = FloatVector.fromArray(sp, kBuf, kb + d + 16);
                FloatVector k2 = FloatVector.fromArray(sp, kBuf, kb + d + 32);
                FloatVector k3 = FloatVector.fromArray(sp, kBuf, kb + d + 48);
                a0 = FloatVector.fromArray(sp, qBuf, qb0 + d).fma(k0, a0);
                a0 = FloatVector.fromArray(sp, qBuf, qb0 + d + 16).fma(k1, a0);
                a0 = FloatVector.fromArray(sp, qBuf, qb0 + d + 32).fma(k2, a0);
                a0 = FloatVector.fromArray(sp, qBuf, qb0 + d + 48).fma(k3, a0);
                a1 = FloatVector.fromArray(sp, qBuf, qb1 + d).fma(k0, a1);
                a1 = FloatVector.fromArray(sp, qBuf, qb1 + d + 16).fma(k1, a1);
                a1 = FloatVector.fromArray(sp, qBuf, qb1 + d + 32).fma(k2, a1);
                a1 = FloatVector.fromArray(sp, qBuf, qb1 + d + 48).fma(k3, a1);
                a2 = FloatVector.fromArray(sp, qBuf, qb2 + d).fma(k0, a2);
                a2 = FloatVector.fromArray(sp, qBuf, qb2 + d + 16).fma(k1, a2);
                a2 = FloatVector.fromArray(sp, qBuf, qb2 + d + 32).fma(k2, a2);
                a2 = FloatVector.fromArray(sp, qBuf, qb2 + d + 48).fma(k3, a2);
                a3 = FloatVector.fromArray(sp, qBuf, qb3 + d).fma(k0, a3);
                a3 = FloatVector.fromArray(sp, qBuf, qb3 + d + 16).fma(k1, a3);
                a3 = FloatVector.fromArray(sp, qBuf, qb3 + d + 32).fma(k2, a3);
                a3 = FloatVector.fromArray(sp, qBuf, qb3 + d + 48).fma(k3, a3);
            }
            S[sr0 + k] = a0.reduceLanes(VectorOperators.ADD);
            S[sr1 + k] = a1.reduceLanes(VectorOperators.ADD);
            S[sr2 + k] = a2.reduceLanes(VectorOperators.ADD);
            S[sr3 + k] = a3.reduceLanes(VectorOperators.ADD);
        }
    }

    static void qkDecode(
            float[] qBuf,
            int nHeadsGroup,
            int headSize,
            float[] kBuf,
            int nKeys,
            float[] S,
            int sStride) {
        int len = Segments.F_SPECIES.length();
        boolean fast64 = len == 16 && headSize == 64;
        boolean wide64 = len == 16 && headSize > 64 && (headSize & 63) == 0;
        int g = 0;
        if (fast64) {
            for (; g + 3 < nHeadsGroup; g += 4) {
                qkDecode64G4(qBuf, g, kBuf, nKeys, S, g * sStride, sStride);
            }
        } else if (wide64) {
            for (; g + 3 < nHeadsGroup; g += 4) {
                qkDecodeWideG4(qBuf, g, headSize, kBuf, nKeys, S, g * sStride, sStride);
            }
        }
        for (; g + 1 < nHeadsGroup; g += 2) {
            int s0 = g * sStride;
            int s1 = s0 + sStride;
            if (fast64) {
                qkDecode64G2(qBuf, g, kBuf, nKeys, S, s0, s1);
            } else {
                qkDecodeGenericG2(qBuf, g, headSize, kBuf, nKeys, S, s0, s1);
            }
        }
        for (; g < nHeadsGroup; g++) {
            int s0 = g * sStride;
            if (fast64) {
                qkDecode64G1(qBuf, g, kBuf, nKeys, S, s0);
            } else {
                qkDecodeGenericG1(qBuf, g, headSize, kBuf, nKeys, S, s0);
            }
        }
    }

    public static void flashDecode(
            MemoryView<MemorySegment> q,
            MemoryView<MemorySegment> out,
            MemoryView<MemorySegment> cK,
            MemoryView<MemorySegment> cV,
            MemoryView<MemorySegment> bK,
            MemoryView<MemorySegment> bV,
            int nHeads,
            int position,
            int attStart,
            int headSize,
            int kvDim,
            int kvMul,
            float scale,
            int ringMask,
            MemoryView<MemorySegment> sinks,
            MemoryView<MemorySegment> bias,
            int extent,
            DecodeScratch scratch) {
        Raw qRaw = Raw.f32(q, "q");
        Raw outRaw = Raw.f32(out, "out");
        Src ck = src(cK, "cK");
        Src cv = src(cV, "cV");
        Src bk = bK != null ? src(bK, "bK") : null;
        Src bv = bV != null ? src(bV, "bV") : null;
        Raw sinksRaw = sinks != null ? Raw.f32(sinks, "sinks") : null;
        Raw biasRaw = bias != null ? Raw.f32(bias, "bias") : null;
        int range = position - attStart + 1;
        try {
            if (!Segments.USE_VECTOR_API || range < 32) {
                int nParts =
                        Math.max(
                                1,
                                Math.min(
                                        RuntimeFlags.THREADS,
                                        range / RuntimeFlags.DECODE_BLOCK_SIZE + 1));
                if (nParts == 1) {
                    rollingDecode(
                            qRaw, outRaw, ck, cv, bk, bv, nHeads, position, attStart, headSize,
                            kvDim, kvMul, scale, ringMask, sinksRaw, biasRaw, extent);
                    return;
                }
                int blockSize = range / nParts;
                int totalPartials = nParts * nHeads;
                scratch.ensure(totalPartials, headSize);
                Raw pO = scratch.oRaw();
                float[] pM = scratch.m;
                double[] pL = scratch.l;
                Parallel.shared()
                        .run(
                                totalPartials,
                                (task, slot) -> {
                                    int p = task / nHeads, h = task - p * nHeads;
                                    int tStart = attStart + p * blockSize;
                                    int tEnd =
                                            (p + 1 == nParts)
                                                    ? position + 1
                                                    : attStart + (p + 1) * blockSize;
                                    int kvHeadOffset = (h / kvMul) * headSize;
                                    int qOff = h * headSize;
                                    int oOff = task * headSize;
                                    fillF32(pO, oOff, headSize, 0f);
                                    float m = Float.NEGATIVE_INFINITY;
                                    double l = 0.0;
                                    for (int t = tStart; t < tEnd; t++) {
                                        boolean cur = bk != null && t >= position;
                                        long off =
                                                cur
                                                        ? kvHeadOffset
                                                        : ((long)
                                                                                (ringMask != 0
                                                                                        ? (t
                                                                                                & ringMask)
                                                                                        : t)
                                                                        * kvDim
                                                                + kvHeadOffset);
                                        float score =
                                                dotQK(qRaw, qOff, cur ? bk : ck, off, headSize)
                                                        * scale;
                                        if (biasRaw != null)
                                            score += relativeBias(biasRaw, h, position - t, extent);
                                        if (score > m) {
                                            float rescale = (float) Math.exp(m - score);
                                            normalize(pO, oOff, headSize, rescale);
                                            l *= rescale;
                                            m = score;
                                        }
                                        float prob = (float) Math.exp(score - m);
                                        accumulate(pO, oOff, cur ? bv : cv, off, headSize, prob);
                                        l += prob;
                                    }
                                    pM[task] = m;
                                    pL[task] = l;
                                });
                Src pOSrc = new Src(pO, false);
                Parallel.forLoop(
                        0,
                        nHeads,
                        h ->
                                mergeDecodeHead(
                                        h, nHeads, nParts, headSize, outRaw, pOSrc, pM, pL,
                                        sinksRaw));
                return;
            }

            int nKvHeads = Math.max(1, nHeads / kvMul);
            int threads = RuntimeFlags.THREADS;
            final int nParts;
            final int gSize;
            if (range < RuntimeFlags.DECODE_BLOCK_SIZE) {
                if (nKvHeads >= threads) {
                    nParts = 1;
                    gSize = kvMul;
                } else if (range >= 256) {
                    gSize = kvMul;
                    nParts =
                            Math.max(1, Math.min(range / 128, (threads + nKvHeads - 1) / nKvHeads));
                } else {
                    nParts = 1;
                    int chosen = 1;
                    for (int g = kvMul; g >= 1; g--) {
                        if (kvMul % g == 0 && (nHeads / g) >= threads) {
                            chosen = g;
                            break;
                        }
                    }
                    gSize = chosen;
                }
            } else {
                gSize = kvMul;
                int targetTasks = threads * 4;
                int maxParts = Math.max(1, range / RuntimeFlags.DECODE_BLOCK_SIZE);
                nParts = Math.max(1, Math.min(maxParts, (targetTasks + nKvHeads - 1) / nKvHeads));
            }

            int nGroups = nHeads / gSize;
            int totalTasks = nParts * nGroups;
            int blockSize = range / nParts;
            int decodeBc = headSize <= 64 ? 128 : 64;

            final Raw pO;
            final float[] pM;
            final double[] pL;
            if (nParts > 1) {
                scratch.ensure(nParts * nHeads, headSize);
                pO = scratch.oRaw();
                pM = scratch.m;
                pL = scratch.l;
            } else {
                pO = null;
                pM = null;
                pL = null;
            }

            Parallel.shared()
                    .run(
                            totalTasks,
                            (taskIdx, slot) -> {
                                int p = taskIdx / nGroups;
                                int gIdx = taskIdx - p * nGroups;
                                int tStart = attStart + p * blockSize;
                                int tEnd =
                                        (p + 1 == nParts)
                                                ? position + 1
                                                : attStart + (p + 1) * blockSize;
                                int h0 = gIdx * gSize;
                                int kvHeadOffset = (h0 / kvMul) * headSize;

                                Buffers buf = buffers(slot);
                                float[] qBuf = buf.ensureQBuf(gSize * headSize);
                                float[] oBuf = buf.ensureOBuf(gSize * headSize);
                                float[] M = buf.ensureM(gSize);
                                double[] L = buf.ensureL(gSize);
                                float[] S = buf.ensureS(gSize * decodeBc);
                                float[] kvTmp = buf.ensureKvTmp(decodeBc * headSize);
                                long[] kvOff = ringMask != 0 ? buf.ensureKvOff(decodeBc) : null;

                                packScaledQToArray(
                                        qRaw,
                                        0,
                                        headSize,
                                        h0 * headSize,
                                        gSize,
                                        headSize,
                                        scale,
                                        qBuf,
                                        0);
                                Arrays.fill(oBuf, 0, gSize * headSize, 0f);
                                Arrays.fill(M, 0, gSize, Float.NEGATIVE_INFINITY);
                                Arrays.fill(L, 0, gSize, 0.0);

                                for (int tb = tStart; tb < tEnd; tb += decodeBc) {
                                    int nKeys = Math.min(decodeBc, tEnd - tb);
                                    int cacheKeys =
                                            (bk != null && tb + nKeys > position)
                                                    ? Math.max(0, position - tb)
                                                    : nKeys;
                                    int batchKeys = nKeys - cacheKeys;

                                    if (ringMask != 0 && cacheKeys > 0) {
                                        for (int j = 0; j < cacheKeys; j++) {
                                            kvOff[j] =
                                                    (long) ((tb + j) & ringMask) * kvDim
                                                            + kvHeadOffset;
                                        }
                                    }
                                    loadKvToArray(
                                            ck,
                                            bk,
                                            true,
                                            position,
                                            tb,
                                            cacheKeys,
                                            batchKeys,
                                            kvDim,
                                            0,
                                            kvHeadOffset,
                                            ringMask,
                                            kvOff,
                                            headSize,
                                            kvTmp);

                                    qkDecode(qBuf, gSize, headSize, kvTmp, nKeys, S, nKeys);

                                    for (int g = 0; g < gSize; g++) {
                                        int rowBase = g * nKeys;
                                        if (biasRaw != null) {
                                            int h = h0 + g;
                                            int maxDist = position - tb;
                                            int kFrom = Math.max(0, maxDist - extent + 1);
                                            long biasBase = (long) h * extent;
                                            for (int k = kFrom; k < nKeys; k++) {
                                                S[rowBase + k] +=
                                                        readFloat(
                                                                biasRaw.vseg(),
                                                                biasRaw.vbase()
                                                                        + (biasBase + (maxDist - k))
                                                                                * Float.BYTES);
                                            }
                                        }
                                        float blockMax = rowMax(S, rowBase, nKeys);
                                        float rowM = M[g];
                                        double rowL = L[g];
                                        float newMax = Math.max(rowM, blockMax);
                                        if (newMax > rowM) {
                                            float rst = FastMath.expNeg(rowM - newMax);
                                            if (rowM != Float.NEGATIVE_INFINITY) {
                                                normalizeArray(oBuf, g * headSize, headSize, rst);
                                            }
                                            rowL *= rst;
                                            rowM = newMax;
                                        }
                                        M[g] = rowM;
                                        L[g] = rowL + expRowInPlace(S, rowBase, nKeys, rowM);
                                    }

                                    loadKvToArray(
                                            cv,
                                            bv,
                                            true,
                                            position,
                                            tb,
                                            cacheKeys,
                                            batchKeys,
                                            kvDim,
                                            0,
                                            kvHeadOffset,
                                            ringMask,
                                            kvOff,
                                            headSize,
                                            kvTmp);

                                    pvArray(oBuf, 0, gSize, headSize, kvTmp, nKeys, S, 0, nKeys);
                                }

                                if (nParts == 1) {
                                    for (int g = 0; g < gSize; g++) {
                                        int h = h0 + g;
                                        float inv =
                                                sinksRaw == null
                                                        ? (L[g] == 0.0 ? 0f : (float) (1.0 / L[g]))
                                                        : sinkInvDenom(M[g], L[g], sinksRaw, h);
                                        storeNormalized(
                                                oBuf,
                                                g * headSize,
                                                outRaw,
                                                (long) h * headSize,
                                                headSize,
                                                inv);
                                    }
                                } else {
                                    for (int g = 0; g < gSize; g++) {
                                        int partialIdx = p * nHeads + (h0 + g);
                                        MemorySegment.copy(
                                                oBuf,
                                                g * headSize,
                                                pO.vseg(),
                                                FLOAT_LE,
                                                pO.vbase()
                                                        + (long) partialIdx
                                                                * headSize
                                                                * Float.BYTES,
                                                headSize);
                                        pM[partialIdx] = M[g];
                                        pL[partialIdx] = L[g];
                                    }
                                }
                            });

            if (nParts > 1) {
                Src pOSrc = new Src(pO, false);
                if ((long) nHeads * nParts * headSize <= 16384) {
                    for (int h = 0; h < nHeads; h++) {
                        mergeDecodeHead(
                                h, nHeads, nParts, headSize, outRaw, pOSrc, pM, pL, sinksRaw);
                    }
                } else {
                    Parallel.forLoop(
                            0,
                            nHeads,
                            h ->
                                    mergeDecodeHead(
                                            h, nHeads, nParts, headSize, outRaw, pOSrc, pM, pL,
                                            sinksRaw));
                }
            }
        } finally {
            Reference.reachabilityFence(q);
            Reference.reachabilityFence(out);
            Reference.reachabilityFence(cK);
            Reference.reachabilityFence(cV);
            Reference.reachabilityFence(bK);
            Reference.reachabilityFence(bV);
            Reference.reachabilityFence(sinks);
            Reference.reachabilityFence(bias);
            Reference.reachabilityFence(scratch);
        }
    }

    private static void mergeDecodeHead(
            int h,
            int nHeads,
            int nParts,
            int headSize,
            Raw outRaw,
            Src pOSrc,
            float[] pM,
            double[] pL,
            Raw sinksRaw) {
        int qOff = h * headSize;
        float gM = Float.NEGATIVE_INFINITY;
        for (int p = 0; p < nParts; p++) gM = Math.max(gM, pM[p * nHeads + h]);
        fillF32(outRaw, qOff, headSize, 0f);
        double gL = 0.0;
        for (int p = 0; p < nParts; p++) {
            int task = p * nHeads + h;
            float pm = pM[task];
            if (pm == Float.NEGATIVE_INFINITY) continue;
            float w = (float) Math.exp(pm - gM);
            accumulate(outRaw, qOff, pOSrc, (long) task * headSize, headSize, w);
            gL += pL[task] * w;
        }
        float inv =
                sinksRaw == null
                        ? (gL == 0.0 ? 0f : (float) (1.0 / gL))
                        : sinkInvDenom(gM, gL, sinksRaw, h);
        normalize(outRaw, qOff, headSize, inv);
    }

    private FlashAttention() {}
}
