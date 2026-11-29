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
import java.lang.foreign.Arena;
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
     * Query-row tile width for the register-tiled QK^T / PV kernels: each key/value vector is
     * loaded (and F16-decoded) once and reused across QT consecutive query rows. Kept at 4 (not 8)
     * because native-image expands the Vector API per method only under a bounded op count: 8
     * accumulators + per-key f16 decode overflow that budget and the whole tile compiles to BOXED
     * vectors (~15x slower, measured) - slower than the per-position rolling fallback. The tiles
     * are therefore @NeverInline: each is its own expansion unit, and the caller's size no longer
     * counts against them. 4 live accumulators stay register-resident and intrinsified (same width
     * as the rolling 4x4 tile), still giving 4x key/value decode reuse over the rolling path's 1x.
     */
    static final int QT = 4;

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
     * Per-slot scratch: the Br×Bc score tile, per-row running max/sum, and per-block K/V offsets.
     */
    static final class Buffers {
        final float[] s = new float[Br * Bc];
        final float[] m = new float[Br];
        final double[] l = new double[Br];
        final long[] kvOff = new long[Bc];
        MemorySegment kDec, vDec; // F16-cache block decode scratch, grown to Bc*headSize
        Raw kDecRaw, vDecRaw;

        Raw kDec(int capacity) {
            if (kDec == null || kDec.byteSize() < (long) capacity * Float.BYTES) {
                kDec = Arena.ofAuto().allocate((long) capacity * Float.BYTES, 64);
                kDecRaw = new Raw(Segments.vectorSegment(kDec), Segments.vectorBase(kDec));
            }
            return kDecRaw;
        }

        Raw vDec(int capacity) {
            if (vDec == null || vDec.byteSize() < (long) capacity * Float.BYTES) {
                vDec = Arena.ofAuto().allocate((long) capacity * Float.BYTES, 64);
                vDecRaw = new Raw(Segments.vectorSegment(vDec), Segments.vectorBase(vDec));
            }
            return vDecRaw;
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

    static Buffers buffers(int slot) {
        Buffers b = SlotBuffers.BUFFERS[slot];
        if (b == null) SlotBuffers.BUFFERS[slot] = b = new Buffers(); // one writer per slot
        return b;
    }

    /**
     * Decodes an F16 cache run into F32 scratch ONCE per kv-block. The F16 tile paths converted
     * every key per row-tile (Br/QT times) through the castShape pipeline - the measured 15x
     * cache-leg tax on F16-cache models. Decoding first runs the fast F32 tiles; f16->f32 uses the
     * SAME vector converter (exact on every half), so results are bit-identical to the direct F16
     * tiles.
     */
    @NeverInline("a memory-in, memory-out decode: its own Vector API expansion unit in the image")
    static void decodeF16Run(Src src, long[] kvOff, int count, int headSize, Raw dst) {
        if (!Segments.USE_VECTOR_API) {
            for (int j = 0; j < count; j++) {
                long so = kvOff[j];
                long dstByte = dst.vbase() + (long) j * headSize * Float.BYTES;
                for (int d = 0; d < headSize; d++) {
                    writeFloat(
                            dst.vseg(),
                            dst.vbase() + ((long) j * headSize + d) * Float.BYTES,
                            readFloat16(
                                    src.raw().vseg(), src.raw().vbase() + (so + d) * F16_BYTES));
                }
            }
            return;
        }
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int bound = sp.loopBound(headSize);
        for (int j = 0; j < count; j++) {
            long so = kvOff[j];
            long dstByte = dst.vbase() + (long) j * headSize * Float.BYTES;
            for (int d = 0; d < bound; d += len) {
                loadF16(src.raw(), so + d)
                        .intoMemorySegment(
                                dst.vseg(),
                                dstByte + (long) d * Float.BYTES,
                                ByteOrder.LITTLE_ENDIAN);
            }
            for (int d = bound; d < headSize; d++) {
                writeFloat(
                        dst.vseg(),
                        dst.vbase() + ((long) j * headSize + d) * Float.BYTES,
                        readFloat16(src.raw().vseg(), src.raw().vbase() + (so + d) * F16_BYTES));
            }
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
    static float rowMax(float[] S, int base, int n) {
        int j = 0;
        float max = Float.NEGATIVE_INFINITY;
        if (Segments.USE_VECTOR_API) {
            var sp = Segments.F_SPECIES;
            int bound = sp.loopBound(n);
            if (bound > 0) {
                FloatVector acc = FloatVector.broadcast(sp, Float.NEGATIVE_INFINITY);
                for (; j < bound; j += sp.length()) {
                    acc = acc.max(FloatVector.fromArray(sp, S, base + j));
                }
                max = acc.reduceLanes(VectorOperators.MAX);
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

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void pvTileF16(
            Raw out,
            Raw value,
            long[] kvOff,
            int runStart,
            int nKeys,
            float[] P,
            int bound,
            int ob0,
            int ob1,
            int ob2,
            int ob3,
            int p0,
            int p1,
            int p2,
            int p3) {
        // The species is read from the constant here, NOT taken as a parameter: a species that
        // arrives as an argument is only constant while this method is inlined, and the moment the
        // JIT compiles the tile standalone every FloatVector.broadcast below de-intrinsifies into
        // an allocating FloatSpecies.broadcastBits. Reading Segments.F_SPECIES keeps the broadcast
        // a register splat whatever the inliner decides.
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        // Native image: the f16->f32 conversion chain fused into the fma accumulation defeats the
        // AOT Vector API expansion for this graph (the whole component stays boxed; the same code
        // expands fine in isolation). Routing the converted vector through a tiny L1-hot scratch
        // array splits the dataflow into two independently-expandable components. JVM JIT expands
        // the fused form fine, so this detour is image-only.
        float[] conv = Segments.IN_NATIVE_IMAGE ? new float[len] : null;
        for (int d = 0; d < bound; d += len) {
            FloatVector o0 = loadF32(out, ob0 + d),
                    o1 = loadF32(out, ob1 + d),
                    o2 = loadF32(out, ob2 + d),
                    o3 = loadF32(out, ob3 + d);
            for (int k = 0; k < nKeys; k++) {
                int col = runStart + k;
                FloatVector v;
                if (Segments.IN_NATIVE_IMAGE) {
                    loadF16(value, kvOff[col] + d).intoArray(conv, 0);
                    v = FloatVector.fromArray(sp, conv, 0);
                } else {
                    v = loadF16(value, kvOff[col] + d);
                }
                o0 = v.fma(FloatVector.broadcast(sp, P[p0 + col]), o0);
                o1 = v.fma(FloatVector.broadcast(sp, P[p1 + col]), o1);
                o2 = v.fma(FloatVector.broadcast(sp, P[p2 + col]), o2);
                o3 = v.fma(FloatVector.broadcast(sp, P[p3 + col]), o3);
            }
            o0.intoMemorySegment(
                    out.vseg(),
                    out.vbase() + (long) (ob0 + d) * Float.BYTES,
                    ByteOrder.LITTLE_ENDIAN);
            o1.intoMemorySegment(
                    out.vseg(),
                    out.vbase() + (long) (ob1 + d) * Float.BYTES,
                    ByteOrder.LITTLE_ENDIAN);
            o2.intoMemorySegment(
                    out.vseg(),
                    out.vbase() + (long) (ob2 + d) * Float.BYTES,
                    ByteOrder.LITTLE_ENDIAN);
            o3.intoMemorySegment(
                    out.vseg(),
                    out.vbase() + (long) (ob3 + d) * Float.BYTES,
                    ByteOrder.LITTLE_ENDIAN);
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void pvTileF32(
            Raw out,
            Raw value,
            long[] kvOff,
            int runStart,
            int nKeys,
            float[] P,
            int bound,
            int ob0,
            int ob1,
            int ob2,
            int ob3,
            int p0,
            int p1,
            int p2,
            int p3) {
        // constant species, not a parameter - see pvTileF16
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        for (int d = 0; d < bound; d += len) {
            FloatVector o0 = loadF32(out, ob0 + d),
                    o1 = loadF32(out, ob1 + d),
                    o2 = loadF32(out, ob2 + d),
                    o3 = loadF32(out, ob3 + d);
            for (int k = 0; k < nKeys; k++) {
                int col = runStart + k;
                FloatVector v = loadF32(value, kvOff[col] + d);
                o0 = v.fma(FloatVector.broadcast(sp, P[p0 + col]), o0);
                o1 = v.fma(FloatVector.broadcast(sp, P[p1 + col]), o1);
                o2 = v.fma(FloatVector.broadcast(sp, P[p2 + col]), o2);
                o3 = v.fma(FloatVector.broadcast(sp, P[p3 + col]), o3);
            }
            o0.intoMemorySegment(
                    out.vseg(),
                    out.vbase() + (long) (ob0 + d) * Float.BYTES,
                    ByteOrder.LITTLE_ENDIAN);
            o1.intoMemorySegment(
                    out.vseg(),
                    out.vbase() + (long) (ob1 + d) * Float.BYTES,
                    ByteOrder.LITTLE_ENDIAN);
            o2.intoMemorySegment(
                    out.vseg(),
                    out.vbase() + (long) (ob2 + d) * Float.BYTES,
                    ByteOrder.LITTLE_ENDIAN);
            o3.intoMemorySegment(
                    out.vseg(),
                    out.vbase() + (long) (ob3 + d) * Float.BYTES,
                    ByteOrder.LITTLE_ENDIAN);
        }
    }

    @AlwaysInline(
            "hot Vector API helper: escaping FloatVector boxes per call (see"
                    + " hotspot_compile_commands)")
    private static FloatVector loadF32(Raw t, long off) {
        return FloatVector.fromMemorySegment(
                Segments.F_SPECIES,
                t.vseg(),
                t.vbase() + off * Float.BYTES,
                ByteOrder.LITTLE_ENDIAN);
    }

    /** Decode F_SPECIES.length() consecutive F16 values to an F32 vector (IEEE half -> single). */
    @AlwaysInline(
            "hot Vector API helper: escaping FloatVector boxes per call (see"
                    + " hotspot_compile_commands)")
    private static FloatVector loadF16(Raw t, long off) {
        return Convert.f16ToF32Vector(t.vseg(), t.vbase() + off * F16_BYTES);
    }

    /**
     * Fully-unrolled QK^T for the ubiquitous headSize=64 on 512-bit lanes. The generic path's
     * dimension loop runs only FOUR iterations per key, so compare/branch/addressing bookkeeping
     * rivals its 16 FMAs (perf: the two hottest instructions in the prefill lambda were a cmp and a
     * mov, not FMAs). Here the query vectors are hoisted across the key loop and the key body is
     * branch-free. F32 keys only: the prefill decodes its F16 cache to F32 scratch before QK
     * (decodeF16Run, its own expansion unit), so this tile never carries the conversion chain.
     * Accumulation order matches the generic path exactly - scores are bit-identical.
     */
    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkTile64F32(
            Raw q,
            int qb0,
            int qStride,
            Raw key,
            long[] kvOff,
            int runStart,
            int nKeys,
            float scale,
            float[] S,
            int sRow0,
            int BcRows) {
        int qb1 = qb0 + qStride, qb2 = qb0 + 2 * qStride, qb3 = qb0 + 3 * qStride;
        FloatVector q00 = loadF32(q, qb0),
                q01 = loadF32(q, qb0 + 16),
                q02 = loadF32(q, qb0 + 32),
                q03 = loadF32(q, qb0 + 48);
        FloatVector q10 = loadF32(q, qb1),
                q11 = loadF32(q, qb1 + 16),
                q12 = loadF32(q, qb1 + 32),
                q13 = loadF32(q, qb1 + 48);
        FloatVector q20 = loadF32(q, qb2),
                q21 = loadF32(q, qb2 + 16),
                q22 = loadF32(q, qb2 + 32),
                q23 = loadF32(q, qb2 + 48);
        FloatVector q30 = loadF32(q, qb3),
                q31 = loadF32(q, qb3 + 16),
                q32 = loadF32(q, qb3 + 32),
                q33 = loadF32(q, qb3 + 48);
        for (int k = 0; k < nKeys; k++) {
            long ko = kvOff[runStart + k];
            FloatVector k0 = loadF32(key, ko),
                    k1 = loadF32(key, ko + 16),
                    k2 = loadF32(key, ko + 32),
                    k3 = loadF32(key, ko + 48);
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
            int col = runStart + k;
            S[sRow0 + col] = a0.reduceLanes(VectorOperators.ADD) * scale;
            S[sRow0 + BcRows + col] = a1.reduceLanes(VectorOperators.ADD) * scale;
            S[sRow0 + 2 * BcRows + col] = a2.reduceLanes(VectorOperators.ADD) * scale;
            S[sRow0 + 3 * BcRows + col] = a3.reduceLanes(VectorOperators.ADD) * scale;
        }
    }

    /**
     * ONE query row of the tile's exact math (single accumulator, ascending chunks, reduce, scalar
     * tail) - the partial row-group fallback ({@code qr < QT}). It must be BIT-IDENTICAL to a tile
     * row: rows land in full or partial groups depending on the chunk shape, and a fallback that
     * rounds differently (q.dot's multi-accumulator order) leaks the chunk shape into the scores -
     * caught by Qwen35CacheRun's cached-vs-uncached reply gate when the F16 caches moved to
     * decode-first.
     */
    @AlwaysInline(
            "hot Vector API helper: escaping FloatVector boxes per call (see"
                    + " hotspot_compile_commands)")
    private static void qkRowF32(
            Raw q,
            int qOffset,
            Raw key,
            long[] kvOff,
            int runStart,
            int nKeys,
            int headSize,
            float scale,
            float[] S,
            int sRowBase) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        int bound = sp.loopBound(headSize);
        for (int k = 0; k < nKeys; k++) {
            long ko = kvOff[runStart + k];
            FloatVector a = FloatVector.zero(sp);
            for (int d = 0; d < bound; d += len) {
                a = loadF32(q, qOffset + d).fma(loadF32(key, ko + d), a);
            }
            float s = a.reduceLanes(VectorOperators.ADD);
            for (int d = bound; d < headSize; d++) {
                s +=
                        readFloat(q.vseg(), q.vbase() + (long) (qOffset + d) * Float.BYTES)
                                * readFloat(key.vseg(), key.vbase() + (ko + d) * Float.BYTES);
            }
            S[sRowBase + runStart + k] = s * scale;
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    private static void qkTileWideF32(
            Raw q,
            int qb0,
            int qStride,
            Raw key,
            long[] kvOff,
            int runStart,
            int nKeys,
            int headSize,
            float scale,
            float[] S,
            int sRow0,
            int BcRows) {
        // The loads call the Vector API directly, not loadF32. The JIT inlines this tile into the
        // attention loop, where each helper call draws on one inlining budget, and a call left out
        // returns its vector boxed on every step (GraalVM 25.5 left four out here: the tile ran 7x
        // slower). Vector API methods are inlined as they are parsed, outside that budget.
        var F = Segments.F_SPECIES;
        MemorySegment qs = q.vseg(), ks = key.vseg();
        long v = 16L * Float.BYTES; // one vector: the caller runs this tile at 16 lanes only
        long q0 = q.vbase() + (long) qb0 * Float.BYTES, qStep = (long) qStride * Float.BYTES;
        long q1 = q0 + qStep, q2 = q1 + qStep, q3 = q2 + qStep;
        for (int k = 0; k < nKeys; k++) {
            long kRow = key.vbase() + kvOff[runStart + k] * Float.BYTES;
            FloatVector a0 = FloatVector.zero(F), a1 = a0, a2 = a0, a3 = a0;
            for (int d = 0; d < headSize; d += 64) {
                long o = (long) d * Float.BYTES;
                FloatVector k0 = FloatVector.fromMemorySegment(F, ks, kRow + o, LE),
                        k1 = FloatVector.fromMemorySegment(F, ks, kRow + o + v, LE),
                        k2 = FloatVector.fromMemorySegment(F, ks, kRow + o + 2 * v, LE),
                        k3 = FloatVector.fromMemorySegment(F, ks, kRow + o + 3 * v, LE);
                a0 = FloatVector.fromMemorySegment(F, qs, q0 + o, LE).fma(k0, a0);
                a0 = FloatVector.fromMemorySegment(F, qs, q0 + o + v, LE).fma(k1, a0);
                a0 = FloatVector.fromMemorySegment(F, qs, q0 + o + 2 * v, LE).fma(k2, a0);
                a0 = FloatVector.fromMemorySegment(F, qs, q0 + o + 3 * v, LE).fma(k3, a0);
                a1 = FloatVector.fromMemorySegment(F, qs, q1 + o, LE).fma(k0, a1);
                a1 = FloatVector.fromMemorySegment(F, qs, q1 + o + v, LE).fma(k1, a1);
                a1 = FloatVector.fromMemorySegment(F, qs, q1 + o + 2 * v, LE).fma(k2, a1);
                a1 = FloatVector.fromMemorySegment(F, qs, q1 + o + 3 * v, LE).fma(k3, a1);
                a2 = FloatVector.fromMemorySegment(F, qs, q2 + o, LE).fma(k0, a2);
                a2 = FloatVector.fromMemorySegment(F, qs, q2 + o + v, LE).fma(k1, a2);
                a2 = FloatVector.fromMemorySegment(F, qs, q2 + o + 2 * v, LE).fma(k2, a2);
                a2 = FloatVector.fromMemorySegment(F, qs, q2 + o + 3 * v, LE).fma(k3, a2);
                a3 = FloatVector.fromMemorySegment(F, qs, q3 + o, LE).fma(k0, a3);
                a3 = FloatVector.fromMemorySegment(F, qs, q3 + o + v, LE).fma(k1, a3);
                a3 = FloatVector.fromMemorySegment(F, qs, q3 + o + 2 * v, LE).fma(k2, a3);
                a3 = FloatVector.fromMemorySegment(F, qs, q3 + o + 3 * v, LE).fma(k3, a3);
            }
            int col = runStart + k;
            S[sRow0 + col] = a0.reduceLanes(VectorOperators.ADD) * scale;
            S[sRow0 + BcRows + col] = a1.reduceLanes(VectorOperators.ADD) * scale;
            S[sRow0 + 2 * BcRows + col] = a2.reduceLanes(VectorOperators.ADD) * scale;
            S[sRow0 + 3 * BcRows + col] = a3.reduceLanes(VectorOperators.ADD) * scale;
        }
    }

    @NeverInline("a memory-in, memory-out tile: its own Vector API expansion unit in the image")
    static void qkTile(
            Raw q,
            int qBase,
            int qStride,
            Src key,
            long[] kvOff,
            int runStart,
            int nKeys,
            int headSize,
            float scale,
            float[] S,
            int sRow0,
            int BcRows) {
        var sp = Segments.F_SPECIES;
        int len = sp.length();
        if (len == 16 && !key.f16()) {
            if (headSize == 64) {
                qkTile64F32(
                        q, qBase, qStride, key.raw(), kvOff, runStart, nKeys, scale, S, sRow0,
                        BcRows);
                return;
            }
            if ((headSize & 63) == 0) {
                qkTileWideF32(
                        q, qBase, qStride, key.raw(), kvOff, runStart, nKeys, headSize, scale, S,
                        sRow0, BcRows);
                return;
            }
        }
        int bound = sp.loopBound(headSize);
        int qb0 = qBase,
                qb1 = qBase + qStride,
                qb2 = qBase + 2 * qStride,
                qb3 = qBase + 3 * qStride;
        boolean f16 = key.f16();
        Raw kRaw = key.raw();
        for (int k = 0; k < nKeys; k++) {
            long ko = kvOff[runStart + k];
            FloatVector a0 = FloatVector.zero(sp),
                    a1 = FloatVector.zero(sp),
                    a2 = FloatVector.zero(sp),
                    a3 = FloatVector.zero(sp);
            if (f16) {
                for (int d = 0; d < bound; d += len) {
                    FloatVector kv = loadF16(kRaw, ko + d);
                    a0 = loadF32(q, qb0 + d).fma(kv, a0);
                    a1 = loadF32(q, qb1 + d).fma(kv, a1);
                    a2 = loadF32(q, qb2 + d).fma(kv, a2);
                    a3 = loadF32(q, qb3 + d).fma(kv, a3);
                }
            } else {
                for (int d = 0; d < bound; d += len) {
                    FloatVector kv = loadF32(kRaw, ko + d);
                    a0 = loadF32(q, qb0 + d).fma(kv, a0);
                    a1 = loadF32(q, qb1 + d).fma(kv, a1);
                    a2 = loadF32(q, qb2 + d).fma(kv, a2);
                    a3 = loadF32(q, qb3 + d).fma(kv, a3);
                }
            }
            float s0 = a0.reduceLanes(VectorOperators.ADD),
                    s1 = a1.reduceLanes(VectorOperators.ADD);
            float s2 = a2.reduceLanes(VectorOperators.ADD),
                    s3 = a3.reduceLanes(VectorOperators.ADD);
            for (int d = bound; d < headSize; d++) {
                float kvf = srcFloat(key, ko + d);
                s0 += readFloat(q.vseg(), q.vbase() + (long) (qb0 + d) * Float.BYTES) * kvf;
                s1 += readFloat(q.vseg(), q.vbase() + (long) (qb1 + d) * Float.BYTES) * kvf;
                s2 += readFloat(q.vseg(), q.vbase() + (long) (qb2 + d) * Float.BYTES) * kvf;
                s3 += readFloat(q.vseg(), q.vbase() + (long) (qb3 + d) * Float.BYTES) * kvf;
            }
            int col = runStart + k;
            S[sRow0 + col] = s0 * scale;
            S[sRow0 + BcRows + col] = s1 * scale;
            S[sRow0 + 2 * BcRows + col] = s2 * scale;
            S[sRow0 + 3 * BcRows + col] = s3 * scale;
        }
    }

    /**
     * Register-tiled PV for QT consecutive query rows over a run of {@code nKeys} values from a
     * single source (F32 batch or F16 cache). Each value vector is loaded once per chunk and reused
     * across the QT rows; each row's output is read+written once per chunk. Adds {@code sum_k
     * P[t][k]*V_k} into {@code out} for query row {@code t}; probabilities come from {@code
     * P[(t)*BcRows + runStart+k]}.
     */
    @AlwaysInline(
            "hot Vector API helper: escaping FloatVector boxes per call (see"
                    + " hotspot_compile_commands)")
    static void pvTile(
            Raw out,
            int oBase,
            int oStride,
            Src value,
            long[] kvOff,
            int runStart,
            int nKeys,
            int headSize,
            float[] P,
            int pRow0,
            int BcRows) {
        var sp = Segments.F_SPECIES;
        int bound = sp.loopBound(headSize);
        int ob0 = oBase,
                ob1 = oBase + oStride,
                ob2 = oBase + 2 * oStride,
                ob3 = oBase + 3 * oStride;
        int p0 = pRow0, p1 = pRow0 + BcRows, p2 = pRow0 + 2 * BcRows, p3 = pRow0 + 3 * BcRows;
        // The vectorized body is specialized per element type in SEPARATE methods: a per-iteration
        // f16/f32 select feeding the loop-carried o0..o3 phis defeats native-image Vector API
        // expansion, and even as two loops in one body the method exceeds what the AOT expansion
        // phase converts (one loop stayed boxed; measured). One method per element type keeps each
        // compilation unit small enough to expand fully. HotSpot JIT is indifferent to the split.
        if (value.f16()) {
            pvTileF16(
                    out,
                    value.raw(),
                    kvOff,
                    runStart,
                    nKeys,
                    P,
                    bound,
                    ob0,
                    ob1,
                    ob2,
                    ob3,
                    p0,
                    p1,
                    p2,
                    p3);
        } else {
            pvTileF32(
                    out,
                    value.raw(),
                    kvOff,
                    runStart,
                    nKeys,
                    P,
                    bound,
                    ob0,
                    ob1,
                    ob2,
                    ob3,
                    p0,
                    p1,
                    p2,
                    p3);
        }
        for (int d = bound; d < headSize; d++) {
            float r0 = readFloat(out.vseg(), out.vbase() + (long) (ob0 + d) * Float.BYTES),
                    r1 = readFloat(out.vseg(), out.vbase() + (long) (ob1 + d) * Float.BYTES),
                    r2 = readFloat(out.vseg(), out.vbase() + (long) (ob2 + d) * Float.BYTES),
                    r3 = readFloat(out.vseg(), out.vbase() + (long) (ob3 + d) * Float.BYTES);
            for (int k = 0; k < nKeys; k++) {
                int col = runStart + k;
                float vf = srcFloat(value, kvOff[col] + d);
                r0 += P[p0 + col] * vf;
                r1 += P[p1 + col] * vf;
                r2 += P[p2 + col] * vf;
                r3 += P[p3 + col] * vf;
            }
            writeFloat(out.vseg(), out.vbase() + (long) (ob0 + d) * Float.BYTES, r0);
            writeFloat(out.vseg(), out.vbase() + (long) (ob1 + d) * Float.BYTES, r1);
            writeFloat(out.vseg(), out.vbase() + (long) (ob2 + d) * Float.BYTES, r2);
            writeFloat(out.vseg(), out.vbase() + (long) (ob3 + d) * Float.BYTES, r3);
        }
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
        boolean vec = Segments.USE_VECTOR_API; // qkTile/pvTile handle both F32 and F16 caches
        int nQBlocks = (seqLen + Br - 1) / Br;

        try {
            Parallel.shared()
                    .run( // one (head, query block) tile per job: big and uneven, balanced one by
                            // one
                            nHeads * nQBlocks,
                            (idx, slot) -> {
                                int h = idx / nQBlocks;
                                int qStart = (idx % nQBlocks) * Br;
                                Buffers buf = buffers(slot);
                                float[] S = buf.s;
                                float[] M = buf.m;
                                double[] L = buf.l;
                                long[] kvOff = buf.kvOff;
                                int hHead = h * headSize;
                                int kvHeadOffset = (h / kvMul) * headSize;

                                int qEnd = Math.min(seqLen, qStart + Br);
                                int BrRows = qEnd - qStart;
                                for (int i = 0; i < BrRows; i++) {
                                    M[i] = Float.NEGATIVE_INFINITY;
                                    L[i] = 0.0;
                                    fillF32(
                                            outRaw,
                                            (long) (qStart + i) * queryDim + hHead,
                                            headSize,
                                            0f);
                                }

                                int blockMaxQ = startPos + qEnd - 1;
                                for (int kvStart = 0; kvStart <= blockMaxQ; kvStart += Bc) {
                                    int kvEnd = Math.min(seqLen + startPos, kvStart + Bc);
                                    int BcRows = kvEnd - kvStart;
                                    if (BcRows <= 0) continue;
                                    for (int j = 0; j < BcRows; j++) {
                                        kvOff[j] = (long) (kvStart + j) * kvDim + kvHeadOffset;
                                    }
                                    // an F16 cache decodes to F32 scratch ONCE per block, exactly
                                    // like
                                    // the
                                    // split prefill: 16x fewer conversions than the direct-F16
                                    // tiles
                                    // (once
                                    // per block instead of once per QT-group), and the F32 tiles
                                    // unlock
                                    // the
                                    // unrolled qkTile64/Wide specializations. Bit-identical either
                                    // way
                                    // - the
                                    // decoder is the same converter the direct tiles use.
                                    Src blockK = ck;
                                    Src blockV = cv;
                                    if (ck.f16()) {
                                        Raw kd = buf.kDec(Bc * headSize);
                                        Raw vd = buf.vDec(Bc * headSize);
                                        decodeF16Run(ck, kvOff, BcRows, headSize, kd);
                                        decodeF16Run(cv, kvOff, BcRows, headSize, vd);
                                        for (int j = 0; j < BcRows; j++) kvOff[j] = j * headSize;
                                        blockK = new Src(kd, false);
                                        blockV = new Src(vd, false);
                                    }

                                    for (int i0 = 0; i0 < BrRows; i0 += QT) {
                                        int qr = Math.min(QT, BrRows - i0);
                                        int qBase = (qStart + i0) * queryDim + hHead;
                                        if (vec && qr == QT) {
                                            qkTile(
                                                    qRaw,
                                                    qBase,
                                                    queryDim,
                                                    blockK,
                                                    kvOff,
                                                    0,
                                                    BcRows,
                                                    headSize,
                                                    scale,
                                                    S,
                                                    i0 * BcRows,
                                                    BcRows);
                                        } else {
                                            for (int t = 0; t < qr; t++) {
                                                int qOffset = (qStart + i0 + t) * queryDim + hHead;
                                                if (vec && !blockK.f16()) {
                                                    // tile-order math: chunk shape must not leak
                                                    // into
                                                    // scores
                                                    qkRowF32(
                                                            qRaw,
                                                            qOffset,
                                                            blockK.raw(),
                                                            kvOff,
                                                            0,
                                                            BcRows,
                                                            headSize,
                                                            scale,
                                                            S,
                                                            (i0 + t) * BcRows);
                                                    continue;
                                                }
                                                for (int j = 0; j < BcRows; j++) {
                                                    S[(i0 + t) * BcRows + j] =
                                                            dotQK(
                                                                            qRaw, qOffset, blockK,
                                                                            kvOff[j], headSize)
                                                                    * scale;
                                                }
                                            }
                                        }
                                    }

                                    for (int i = 0; i < BrRows; i++) {
                                        int globalQ = qStart + i + startPos;
                                        int rowBase = i * BcRows;
                                        // causal masking is a SUFFIX of the row (columns past
                                        // globalQ):
                                        // zeroing it directly replaces the -inf pass, and every
                                        // live
                                        // score
                                        // stays finite - which is what lets the exp pass vectorize
                                        int live = Math.min(BcRows, globalQ - kvStart + 1);
                                        if (live <= 0) {
                                            Arrays.fill(S, rowBase, rowBase + BcRows, 0f);
                                            continue;
                                        }
                                        Arrays.fill(S, rowBase + live, rowBase + BcRows, 0f);
                                        float blockMax = rowMax(S, rowBase, live);
                                        float rowM = M[i];
                                        double rowL = L[i];
                                        float newMax = Math.max(rowM, blockMax);
                                        if (newMax > rowM) {
                                            float rst = FastMath.expNeg(rowM - newMax);
                                            normalize(
                                                    outRaw,
                                                    (qStart + i) * queryDim + hHead,
                                                    headSize,
                                                    rst);
                                            rowL *= rst;
                                            rowM = newMax;
                                        }
                                        M[i] = rowM;
                                        L[i] = rowL + expRowInPlace(S, rowBase, live, rowM);
                                    }

                                    for (int i0 = 0; i0 < BrRows; i0 += QT) {
                                        int qr = Math.min(QT, BrRows - i0);
                                        int oBase = (qStart + i0) * queryDim + hHead;
                                        if (vec && qr == QT) {
                                            pvTile(
                                                    outRaw,
                                                    oBase,
                                                    queryDim,
                                                    blockV,
                                                    kvOff,
                                                    0,
                                                    BcRows,
                                                    headSize,
                                                    S,
                                                    i0 * BcRows,
                                                    BcRows);
                                        } else {
                                            for (int t = 0; t < qr; t++) {
                                                int oOffset = (qStart + i0 + t) * queryDim + hHead;
                                                int rowBase = (i0 + t) * BcRows;
                                                for (int j = 0; j < BcRows; j++) {
                                                    float p = S[rowBase + j];
                                                    if (p != 0f)
                                                        accumulate(
                                                                outRaw, oOffset, blockV, kvOff[j],
                                                                headSize, p);
                                                }
                                            }
                                        }
                                    }
                                }

                                for (int i = 0; i < BrRows; i++) {
                                    normalize(
                                            outRaw,
                                            (qStart + i) * queryDim + hHead,
                                            headSize,
                                            (float) (1.0 / L[i]));
                                }
                            });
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
        boolean vec = Segments.USE_VECTOR_API;
        int attStart = window > 0 ? Math.max(0, startPos - window + 1) : 0;
        int nQBlocks = (seqLen + Br - 1) / Br;

        try {
            Parallel.shared()
                    .run( // one (head, query block) tile per job: big and uneven, balanced one by
                            // one
                            nHeads * nQBlocks,
                            (idx, slot) -> {
                                int h = idx / nQBlocks;
                                int qStart = (idx % nQBlocks) * Br;
                                Buffers buffers = buffers(slot);
                                float[] S = buffers.s;
                                float[] M = buffers.m;
                                double[] L = buffers.l;
                                long[] kvOff = buffers.kvOff;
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

                                int blockMaxQ =
                                        bidir
                                                ? startPos + seqLen - 1
                                                : startPos + qEnd
                                                        - 1; // bidir: every query sees all keys
                                // a window leaves the key blocks wholly before this query block's
                                // first
                                // row unseen: skipped, on the same block boundaries, they add
                                // exactly
                                // the zeros they scored (a batch far longer than the window is
                                // otherwise quadratic in its length)
                                int firstKv = attStart;
                                if (window > 0) {
                                    int lowest = Math.max(attStart, startPos + qStart - window + 1);
                                    firstKv = attStart + (lowest - attStart) / Bc * Bc;
                                }
                                for (int kvStart = firstKv; kvStart <= blockMaxQ; kvStart += Bc) {
                                    int kvEnd = Math.min(seqLen + startPos, kvStart + Bc);
                                    int BcRows = kvEnd - kvStart;
                                    if (BcRows <= 0) continue;

                                    // cache keys (stride kvDim, ring-addressed) come first, then
                                    // this
                                    // chunk's
                                    // batch keys (stride batchKvStride)
                                    int cacheCount =
                                            Math.max(0, Math.min(BcRows, startPos - kvStart));
                                    for (int j = 0; j < BcRows; j++) {
                                        int kvPos = kvStart + j;
                                        kvOff[j] =
                                                kvPos < startPos
                                                        ? (long)
                                                                                (ringMask != 0
                                                                                        ? (kvPos
                                                                                                & ringMask)
                                                                                        : kvPos)
                                                                        * kvDim
                                                                + kvHeadOffset
                                                        : (long) (kvPos - startPos) * batchKvStride
                                                                + kvHeadOffset;
                                    }
                                    Src cacheK = ck;
                                    Src cacheV = cv;
                                    if (cacheCount > 0 && ck.f16()) {
                                        Raw kd = buffers.kDec(Bc * headSize);
                                        Raw vd = buffers.vDec(Bc * headSize);
                                        decodeF16Run(ck, kvOff, cacheCount, headSize, kd);
                                        decodeF16Run(cv, kvOff, cacheCount, headSize, vd);
                                        for (int j = 0; j < cacheCount; j++)
                                            kvOff[j] = j * headSize;
                                        cacheK = new Src(kd, false);
                                        cacheV = new Src(vd, false);
                                    }

                                    for (int i0 = 0; i0 < BrRows; i0 += QT) {
                                        int qr = Math.min(QT, BrRows - i0);
                                        int qBase = (qStart + i0) * queryStride + hHead;
                                        if (vec && qr == QT) {
                                            if (cacheCount > 0)
                                                qkTile(
                                                        qRaw,
                                                        qBase,
                                                        queryStride,
                                                        cacheK,
                                                        kvOff,
                                                        0,
                                                        cacheCount,
                                                        headSize,
                                                        scale,
                                                        S,
                                                        i0 * BcRows,
                                                        BcRows);
                                            if (cacheCount < BcRows)
                                                qkTile(
                                                        qRaw,
                                                        qBase,
                                                        queryStride,
                                                        bk,
                                                        kvOff,
                                                        cacheCount,
                                                        BcRows - cacheCount,
                                                        headSize,
                                                        scale,
                                                        S,
                                                        i0 * BcRows,
                                                        BcRows);
                                        } else {
                                            for (int t = 0; t < qr; t++) {
                                                int qOffset =
                                                        (qStart + i0 + t) * queryStride + hHead;
                                                // deliberately NOT qkRowF32: this path's models
                                                // (lfm2,
                                                // gptoss, llama chunked) hold their behavior gates
                                                // against
                                                // the historical dot fallback - swapping it flipped
                                                // LFM2.5's
                                                // borderline multi-turn tool loop. The causal path
                                                // DOES
                                                // use
                                                // qkRowF32 (its byte gate demands tile-consistent
                                                // rows);
                                                // aligning this one belongs to the chunk-shape
                                                // golden
                                                // item.
                                                for (int j = 0; j < BcRows; j++) {
                                                    S[(i0 + t) * BcRows + j] =
                                                            dotQK(
                                                                            qRaw,
                                                                            qOffset,
                                                                            j < cacheCount
                                                                                    ? cacheK
                                                                                    : bk,
                                                                            kvOff[j],
                                                                            headSize)
                                                                    * scale;
                                                }
                                            }
                                        }
                                    }

                                    for (int i = 0; i < BrRows; i++) {
                                        int globalQ = qStart + i + startPos;
                                        int qAttStart =
                                                window > 0 ? Math.max(0, globalQ - window + 1) : 0;
                                        int rowBase = i * BcRows;
                                        // masking is a PREFIX (window) plus a SUFFIX (causal) of
                                        // the
                                        // row:
                                        // zeroing them directly keeps every live score finite,
                                        // which is
                                        // what
                                        // lets the exp pass vectorize (see expRowInPlace)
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
                                            // the live keys within extent, nearest last
                                            int nearest = globalQ - kvStart;
                                            long row = ((long) (qStart + i) * nHeads + h) * extent;
                                            for (int j = Math.max(lo, nearest - extent + 1);
                                                    j < hi;
                                                    j++)
                                                S[rowBase + j] +=
                                                        readFloat(
                                                                biasRaw.vseg(),
                                                                biasRaw.vbase()
                                                                        + (row + nearest - j)
                                                                                * Float.BYTES);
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

                                    for (int i0 = 0; i0 < BrRows; i0 += QT) {
                                        int qr = Math.min(QT, BrRows - i0);
                                        int oBase = (qStart + i0) * queryStride + hHead;
                                        if (vec && qr == QT) {
                                            if (cacheCount > 0)
                                                pvTile(
                                                        outRaw,
                                                        oBase,
                                                        queryStride,
                                                        cacheV,
                                                        kvOff,
                                                        0,
                                                        cacheCount,
                                                        headSize,
                                                        S,
                                                        i0 * BcRows,
                                                        BcRows);
                                            if (cacheCount < BcRows)
                                                pvTile(
                                                        outRaw,
                                                        oBase,
                                                        queryStride,
                                                        bv,
                                                        kvOff,
                                                        cacheCount,
                                                        BcRows - cacheCount,
                                                        headSize,
                                                        S,
                                                        i0 * BcRows,
                                                        BcRows);
                                        } else {
                                            for (int t = 0; t < qr; t++) {
                                                int oOffset =
                                                        (qStart + i0 + t) * queryStride + hHead;
                                                int rowBase = (i0 + t) * BcRows;
                                                for (int j = 0; j < BcRows; j++) {
                                                    float p = S[rowBase + j];
                                                    if (p != 0f)
                                                        accumulate(
                                                                outRaw,
                                                                oOffset,
                                                                j < cacheCount ? cacheV : bv,
                                                                kvOff[j],
                                                                headSize,
                                                                p);
                                                }
                                            }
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
                                    // Fold the per-head sink: a virtual key (score=sink, value=0)
                                    // adds exp(sink-newM) to the denominator only; out_i, currently
                                    // scaled to running max M[i], rescales by exp(M[i]-newM).
                                    for (int i = 0; i < BrRows; i++) {
                                        // with a bias the sinks are per query row
                                        long sinkRow =
                                                biasRaw != null ? (long) (qStart + i) * nHeads : 0;
                                        float sink =
                                                readFloat(
                                                        sinksRaw.vseg(),
                                                        sinksRaw.vbase()
                                                                + (sinkRow + h) * Float.BYTES);
                                        float newM = Math.max(M[i], sink);
                                        float factor =
                                                M[i] == Float.NEGATIVE_INFINITY
                                                        ? 0f
                                                        : (float) Math.exp(M[i] - newM);
                                        double Lf = L[i] * factor + Math.exp(sink - newM);
                                        float inv = Lf == 0.0 ? 0f : (float) (factor / Lf);
                                        normalize(
                                                outRaw,
                                                (qStart + i) * queryStride + hHead,
                                                headSize,
                                                inv);
                                    }
                                }
                            });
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
                        float sink = readFloat(sinks.vseg(), sinks.vbase() + h * Float.BYTES);
                        float newM = Math.max(m, sink);
                        float factor =
                                m == Float.NEGATIVE_INFINITY ? 0f : (float) Math.exp(m - newM);
                        double denom = l * factor + Math.exp(sink - newM);
                        normalize(
                                out, qOff, headSize, denom == 0.0 ? 0f : (float) (factor / denom));
                    }
                });
    }

    /** Head {@code h}'s bias for a key {@code distance} behind the one decode query. */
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
        int nParts =
                Math.max(
                        1,
                        Math.min(RuntimeFlags.THREADS, range / RuntimeFlags.DECODE_BLOCK_SIZE + 1));
        try {
            if (nParts == 1) {
                rollingDecode(
                        qRaw, outRaw, ck, cv, bk, bv, nHeads, position, attStart, headSize, kvDim,
                        kvMul, scale, ringMask, sinksRaw, biasRaw, extent);
                return;
            }
            int blockSize = range / nParts;
            int totalPartials = nParts * nHeads;
            scratch.ensure(totalPartials, headSize);
            Raw pO = scratch.oRaw();
            float[] pM = scratch.m;
            double[] pL = scratch.l;

            // Each (partition, head) does an independent online softmax over its key slice into a
            // partial.
            Parallel.shared()
                    .run( // one (partition, head) per job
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
                                                    : ((long) (ringMask != 0 ? (t & ringMask) : t)
                                                                    * kvDim
                                                            + kvHeadOffset);
                                    float score =
                                            dotQK(qRaw, qOff, cur ? bk : ck, off, headSize) * scale;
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

            // Merge the partitions' partials per head (two-pass online softmax), folding an
            // optional
            // sink.
            Src pOSrc = new Src(pO, false);
            Parallel.forLoop(
                    0,
                    nHeads,
                    h -> {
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
                            accumulate(outRaw, qOff, pOSrc, task * headSize, headSize, w);
                            gL += pL[task] * w;
                        }
                        if (sinksRaw == null) {
                            normalize(outRaw, qOff, headSize, gL == 0.0 ? 0f : (float) (1.0 / gL));
                        } else {
                            float sink =
                                    readFloat(sinksRaw.vseg(), sinksRaw.vbase() + h * Float.BYTES);
                            float newM = Math.max(gM, sink);
                            float factor =
                                    gM == Float.NEGATIVE_INFINITY
                                            ? 0f
                                            : (float) Math.exp(gM - newM);
                            double denom = gL * factor + Math.exp(sink - newM);
                            normalize(
                                    outRaw,
                                    qOff,
                                    headSize,
                                    denom == 0.0 ? 0f : (float) (factor / denom));
                        }
                    });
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

    private FlashAttention() {}
}
