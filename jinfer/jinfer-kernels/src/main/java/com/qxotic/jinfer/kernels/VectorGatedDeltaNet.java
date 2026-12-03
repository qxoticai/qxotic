package com.qxotic.jinfer.kernels;

import static com.qxotic.jinfer.Segments.F_SPECIES;
import static com.qxotic.jinfer.Segments.readFloat;
import static com.qxotic.jinfer.Segments.writeFloat;

import com.oracle.svm.core.NeverInline;
import com.oracle.svm.shared.AlwaysInline;
import com.qxotic.jinfer.Parallel;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;

/** Vector API implementation of the stateful Gated Delta Net recurrence. */
final class VectorGatedDeltaNet {
    private static final ValueLayout.OfFloat FLOAT_LE = ValueLayout.JAVA_FLOAT_UNALIGNED;
    private static final boolean ENABLED =
            Boolean.parseBoolean(System.getProperty("jinfer.vector.gdn", "true"));

    private VectorGatedDeltaNet() {}

    /**
     * Whether {@code -Djinfer.vector.gdn} left the vector recurrence on. For the selection tests.
     */
    static boolean enabled() {
        return ENABLED;
    }

    /** Whether the vector recurrence runs here at all: switched on with Vector API active. */
    static boolean available() {
        return ENABLED && F_SPECIES != null;
    }

    static boolean applies(int headDim) {
        return available() && headDim >= F_SPECIES.length() && headDim % F_SPECIES.length() == 0;
    }

    /** State rows per unit of parallel work. */
    private static final int BLOCK = 16;

    static final class Scratch {
        float[] state = new float[0];
        float[] k = new float[0];
        float[] q = new float[0];
        float[] kn = new float[0];
        final float[] dots = new float[BLOCK];
        final float[] outQuad = new float[4];

        float[] ensureState(int cap) {
            if (state.length < cap) state = new float[cap];
            return state;
        }

        float[] ensureK(int cap) {
            if (k.length < cap) k = new float[cap];
            return k;
        }

        float[] ensureQ(int cap) {
            if (q.length < cap) q = new float[cap];
            return q;
        }

        float[] ensureKn(int cap) {
            if (kn.length < cap) kn = new float[cap];
            return kn;
        }
    }

    private static final Scratch[] SCRATCH = new Scratch[Parallel.threads()];

    @AlwaysInline("hot scalar helper in GDN inner loops")
    private static Scratch scratch(int slot) {
        Scratch s = SCRATCH[slot];
        if (s == null) SCRATCH[slot] = s = new Scratch(); // one writer per slot
        return s;
    }

    /**
     * Runs the recurrence sequentially over tokens. Each state row is its own recurrence (row j
     * needs only {@code S[j]}, the shared k and q, {@code v[j]}, beta and the decay), so the work
     * is split by (head, block of rows) staged on {@code float[]} scratch for C2 and Graal, and
     * rows go four at a time. The scratch {@code sk} and {@code delta} receive the last token's
     * values, as the scalar oracle leaves them.
     */
    static void scan(
            Raw qr,
            Raw kr,
            Raw vr,
            Raw gr,
            Raw br,
            Raw sr,
            Raw or,
            Raw skr,
            Raw dr,
            int rows,
            int heads,
            int headDim) {
        if (rows <= 0) return;
        int blocks = (headDim + BLOCK - 1) / BLOCK;
        if (rows == 1) {
            Parallel.forLoop(
                    heads * blocks,
                    (unit, slot) -> {
                        int head = unit / blocks, r0 = (unit % blocks) * BLOCK;
                        scanDecodeRows(
                                qr,
                                kr,
                                vr,
                                gr,
                                br,
                                sr,
                                or,
                                skr,
                                dr,
                                headDim,
                                head,
                                r0,
                                Math.min(headDim, r0 + BLOCK),
                                scratch(slot));
                    });
            return;
        }
        Parallel.forLoop(
                heads * blocks,
                (unit, slot) -> {
                    int head = unit / blocks, r0 = (unit % blocks) * BLOCK;
                    scanRows(
                            qr,
                            kr,
                            vr,
                            gr,
                            br,
                            sr,
                            or,
                            skr,
                            dr,
                            rows,
                            heads,
                            headDim,
                            head,
                            r0,
                            Math.min(headDim, r0 + BLOCK),
                            scratch(slot));
                });
    }

    /**
     * Single-token decode fast path: stages the 4..16 state rows and {@code k}/{@code q} on {@code
     * float[]} scratch once so C2/Graal expand every {@code FloatVector} op without native segment
     * boxing.
     */
    private static void scanDecodeRows(
            Raw qr,
            Raw kr,
            Raw vr,
            Raw gr,
            Raw br,
            Raw sr,
            Raw or,
            Raw skr,
            Raw dr,
            int headDim,
            int head,
            int r0,
            int r1,
            Scratch s) {
        int nRows = r1 - r0;
        long rowBytes = (long) headDim * Float.BYTES;
        long stateOff = sr.vbase() + ((long) head * headDim + r0) * rowBytes;
        long vecBytes = (long) head * rowBytes;
        float[] st = s.ensureState(nRows * headDim);
        float[] kBuf = s.ensureK(headDim);
        float[] qBuf = s.ensureQ(headDim);
        MemorySegment.copy(sr.vseg(), FLOAT_LE, stateOff, st, 0, nRows * headDim);
        MemorySegment.copy(kr.vseg(), FLOAT_LE, kr.vbase() + vecBytes, kBuf, 0, headDim);
        MemorySegment.copy(qr.vseg(), FLOAT_LE, qr.vbase() + vecBytes, qBuf, 0, headDim);

        float decay = decay(gr, head);
        float beta = readFloat(br.vseg(), br.vbase() + (long) head * Float.BYTES);
        float[] dots = s.dots;
        float[] outQuad = s.outQuad;
        for (int j = r0; j < r1; j += 4) {
            int rowOff = (j - r0) * headDim;
            dot4Rows(st, rowOff, headDim, kBuf, dots, 0);
            float sk0 = decay * dots[0], sk1 = decay * dots[1];
            float sk2 = decay * dots[2], sk3 = decay * dots[3];
            long vj = vr.vbase() + vecBytes + (long) j * Float.BYTES;
            float d0 = (readFloat(vr.vseg(), vj) - sk0) * beta;
            float d1 = (readFloat(vr.vseg(), vj + 4) - sk1) * beta;
            float d2 = (readFloat(vr.vseg(), vj + 8) - sk2) * beta;
            float d3 = (readFloat(vr.vseg(), vj + 12) - sk3) * beta;
            long at = vecBytes + (long) j * Float.BYTES;
            writeQuad(skr, skr.vbase() + at, sk0, sk1, sk2, sk3);
            writeQuad(dr, dr.vbase() + at, d0, d1, d2, d3);
            updateDecode4Rows(st, rowOff, headDim, kBuf, qBuf, decay, d0, d1, d2, d3, outQuad);
            writeQuad(or, or.vbase() + at, outQuad[0], outQuad[1], outQuad[2], outQuad[3]);
        }
        MemorySegment.copy(st, 0, sr.vseg(), FLOAT_LE, stateOff, nRows * headDim);
    }

    /**
     * Rows {@code [r0, r1)} of one head's state over every token; {@code (r1 - r0) % 4 == 0}.
     * Stages the state block in {@code s.state} for the entire token loop and copies per-token
     * {@code q}/ {@code k} into scratch arrays so inner vector kernels stay array-only and unboxed
     * on C2/Graal.
     */
    private static void scanRows(
            Raw qr,
            Raw kr,
            Raw vr,
            Raw gr,
            Raw br,
            Raw sr,
            Raw or,
            Raw skr,
            Raw dr,
            int rows,
            int heads,
            int headDim,
            int head,
            int r0,
            int r1,
            Scratch s) {
        int nRows = r1 - r0;
        long rowBytes = (long) headDim * Float.BYTES;
        long stateOff = sr.vbase() + ((long) head * headDim + r0) * rowBytes;
        long scratch = (long) head * headDim * Float.BYTES;
        long tokenBytes = (long) heads * rowBytes;
        float[] st = s.ensureState(nRows * headDim);
        float[] kBuf = s.ensureK(headDim);
        float[] qBuf = s.ensureQ(headDim);
        float[] knBuf = s.ensureKn(headDim);
        MemorySegment.copy(sr.vseg(), FLOAT_LE, stateOff, st, 0, nRows * headDim);
        MemorySegment.copy(
                kr.vseg(), FLOAT_LE, kr.vbase() + (long) head * rowBytes, kBuf, 0, headDim);

        float[] dots = s.dots;
        float[] outQuad = s.outQuad;
        for (int j = r0; j < r1; j += 4) {
            dot4Rows(st, (j - r0) * headDim, headDim, kBuf, dots, j - r0);
        }
        for (int t = 0; t < rows; t++) {
            int gateIndex = t * heads + head;
            long vecBytes = (long) gateIndex * rowBytes;
            long qBase = qr.vbase() + vecBytes, kBase = kr.vbase() + vecBytes;
            long next = t + 1 < rows ? kBase + tokenBytes : kBase;
            MemorySegment.copy(qr.vseg(), FLOAT_LE, qBase, qBuf, 0, headDim);
            MemorySegment.copy(kr.vseg(), FLOAT_LE, next, knBuf, 0, headDim);
            float decay = decay(gr, gateIndex);
            float beta = readFloat(br.vseg(), br.vbase() + (long) gateIndex * Float.BYTES);
            for (int j = r0; j < r1; j += 4) {
                int local = j - r0;
                long vj = vr.vbase() + vecBytes + (long) j * Float.BYTES;
                float sk0 = decay * dots[local], sk1 = decay * dots[local + 1];
                float sk2 = decay * dots[local + 2], sk3 = decay * dots[local + 3];
                float d0 = (readFloat(vr.vseg(), vj) - sk0) * beta;
                float d1 = (readFloat(vr.vseg(), vj + 4) - sk1) * beta;
                float d2 = (readFloat(vr.vseg(), vj + 8) - sk2) * beta;
                float d3 = (readFloat(vr.vseg(), vj + 12) - sk3) * beta;
                if (t == rows - 1) {
                    long at = scratch + (long) j * Float.BYTES;
                    writeQuad(skr, skr.vbase() + at, sk0, sk1, sk2, sk3);
                    writeQuad(dr, dr.vbase() + at, d0, d1, d2, d3);
                }
                update4Rows(
                        st,
                        local * headDim,
                        headDim,
                        kBuf,
                        qBuf,
                        knBuf,
                        decay,
                        d0,
                        d1,
                        d2,
                        d3,
                        dots,
                        local,
                        outQuad);
                writeQuad(
                        or,
                        or.vbase() + vecBytes + (long) j * Float.BYTES,
                        outQuad[0],
                        outQuad[1],
                        outQuad[2],
                        outQuad[3]);
            }
            float[] tmp = kBuf;
            kBuf = knBuf;
            knBuf = tmp;
        }
        MemorySegment.copy(st, 0, sr.vseg(), FLOAT_LE, stateOff, nRows * headDim);
    }

    @NeverInline("array-in, array-out tile: its own Vector API expansion unit for C2 and Graal")
    private static void dot4Rows(
            float[] st, int rowOff, int headDim, float[] kBuf, float[] dots, int dotsOff) {
        int r1 = rowOff + headDim, r2 = r1 + headDim, r3 = r2 + headDim;
        FloatVector a0 = FloatVector.zero(F_SPECIES), a1 = a0, a2 = a0, a3 = a0;
        int len = F_SPECIES.length();
        for (int d = 0; d < headDim; d += len) {
            FloatVector k = FloatVector.fromArray(F_SPECIES, kBuf, d);
            a0 = FloatVector.fromArray(F_SPECIES, st, rowOff + d).fma(k, a0);
            a1 = FloatVector.fromArray(F_SPECIES, st, r1 + d).fma(k, a1);
            a2 = FloatVector.fromArray(F_SPECIES, st, r2 + d).fma(k, a2);
            a3 = FloatVector.fromArray(F_SPECIES, st, r3 + d).fma(k, a3);
        }
        dots[dotsOff] = a0.reduceLanes(VectorOperators.ADD);
        dots[dotsOff + 1] = a1.reduceLanes(VectorOperators.ADD);
        dots[dotsOff + 2] = a2.reduceLanes(VectorOperators.ADD);
        dots[dotsOff + 3] = a3.reduceLanes(VectorOperators.ADD);
    }

    @NeverInline("array-in, array-out tile: its own Vector API expansion unit for C2 and Graal")
    private static void update4Rows(
            float[] st,
            int rowOff,
            int headDim,
            float[] kBuf,
            float[] qBuf,
            float[] knBuf,
            float decay,
            float d0,
            float d1,
            float d2,
            float d3,
            float[] dots,
            int dotsOff,
            float[] outQuad) {
        int r1 = rowOff + headDim, r2 = r1 + headDim, r3 = r2 + headDim;
        FloatVector dv = FloatVector.broadcast(F_SPECIES, decay);
        FloatVector e0 = FloatVector.broadcast(F_SPECIES, d0);
        FloatVector e1 = FloatVector.broadcast(F_SPECIES, d1);
        FloatVector e2 = FloatVector.broadcast(F_SPECIES, d2);
        FloatVector e3 = FloatVector.broadcast(F_SPECIES, d3);
        FloatVector o0 = FloatVector.zero(F_SPECIES), o1 = o0, o2 = o0, o3 = o0;
        FloatVector a0 = o0, a1 = o0, a2 = o0, a3 = o0;
        int len = F_SPECIES.length();
        for (int d = 0; d < headDim; d += len) {
            FloatVector k = FloatVector.fromArray(F_SPECIES, kBuf, d);
            FloatVector q = FloatVector.fromArray(F_SPECIES, qBuf, d);
            FloatVector kn = FloatVector.fromArray(F_SPECIES, knBuf, d);
            FloatVector u0 = k.fma(e0, FloatVector.fromArray(F_SPECIES, st, rowOff + d).mul(dv));
            FloatVector u1 = k.fma(e1, FloatVector.fromArray(F_SPECIES, st, r1 + d).mul(dv));
            FloatVector u2 = k.fma(e2, FloatVector.fromArray(F_SPECIES, st, r2 + d).mul(dv));
            FloatVector u3 = k.fma(e3, FloatVector.fromArray(F_SPECIES, st, r3 + d).mul(dv));
            u0.intoArray(st, rowOff + d);
            u1.intoArray(st, r1 + d);
            u2.intoArray(st, r2 + d);
            u3.intoArray(st, r3 + d);
            o0 = u0.fma(q, o0);
            o1 = u1.fma(q, o1);
            o2 = u2.fma(q, o2);
            o3 = u3.fma(q, o3);
            a0 = u0.fma(kn, a0);
            a1 = u1.fma(kn, a1);
            a2 = u2.fma(kn, a2);
            a3 = u3.fma(kn, a3);
        }
        dots[dotsOff] = a0.reduceLanes(VectorOperators.ADD);
        dots[dotsOff + 1] = a1.reduceLanes(VectorOperators.ADD);
        dots[dotsOff + 2] = a2.reduceLanes(VectorOperators.ADD);
        dots[dotsOff + 3] = a3.reduceLanes(VectorOperators.ADD);
        outQuad[0] = o0.reduceLanes(VectorOperators.ADD);
        outQuad[1] = o1.reduceLanes(VectorOperators.ADD);
        outQuad[2] = o2.reduceLanes(VectorOperators.ADD);
        outQuad[3] = o3.reduceLanes(VectorOperators.ADD);
    }

    @NeverInline("array-in, array-out tile: its own Vector API expansion unit for C2 and Graal")
    private static void updateDecode4Rows(
            float[] st,
            int rowOff,
            int headDim,
            float[] kBuf,
            float[] qBuf,
            float decay,
            float d0,
            float d1,
            float d2,
            float d3,
            float[] outQuad) {
        int r1 = rowOff + headDim, r2 = r1 + headDim, r3 = r2 + headDim;
        FloatVector dv = FloatVector.broadcast(F_SPECIES, decay);
        FloatVector e0 = FloatVector.broadcast(F_SPECIES, d0);
        FloatVector e1 = FloatVector.broadcast(F_SPECIES, d1);
        FloatVector e2 = FloatVector.broadcast(F_SPECIES, d2);
        FloatVector e3 = FloatVector.broadcast(F_SPECIES, d3);
        FloatVector o0 = FloatVector.zero(F_SPECIES), o1 = o0, o2 = o0, o3 = o0;
        int len = F_SPECIES.length();
        for (int d = 0; d < headDim; d += len) {
            FloatVector k = FloatVector.fromArray(F_SPECIES, kBuf, d);
            FloatVector q = FloatVector.fromArray(F_SPECIES, qBuf, d);
            FloatVector u0 = k.fma(e0, FloatVector.fromArray(F_SPECIES, st, rowOff + d).mul(dv));
            FloatVector u1 = k.fma(e1, FloatVector.fromArray(F_SPECIES, st, r1 + d).mul(dv));
            FloatVector u2 = k.fma(e2, FloatVector.fromArray(F_SPECIES, st, r2 + d).mul(dv));
            FloatVector u3 = k.fma(e3, FloatVector.fromArray(F_SPECIES, st, r3 + d).mul(dv));
            u0.intoArray(st, rowOff + d);
            u1.intoArray(st, r1 + d);
            u2.intoArray(st, r2 + d);
            u3.intoArray(st, r3 + d);
            o0 = u0.fma(q, o0);
            o1 = u1.fma(q, o1);
            o2 = u2.fma(q, o2);
            o3 = u3.fma(q, o3);
        }
        outQuad[0] = o0.reduceLanes(VectorOperators.ADD);
        outQuad[1] = o1.reduceLanes(VectorOperators.ADD);
        outQuad[2] = o2.reduceLanes(VectorOperators.ADD);
        outQuad[3] = o3.reduceLanes(VectorOperators.ADD);
    }

    /** Four consecutive floats from {@code byteOffset}. */
    @AlwaysInline("hot scalar helper in GDN inner loops")
    private static void writeQuad(Raw raw, long byteOffset, float a, float b, float c, float d) {
        writeFloat(raw.vseg(), byteOffset, a);
        writeFloat(raw.vseg(), byteOffset + Float.BYTES, b);
        writeFloat(raw.vseg(), byteOffset + 2L * Float.BYTES, c);
        writeFloat(raw.vseg(), byteOffset + 3L * Float.BYTES, d);
    }

    @AlwaysInline("hot scalar helper in GDN inner loops")
    private static float decay(Raw gr, int gateIndex) {
        return (float) Math.exp(readFloat(gr.vseg(), gr.vbase() + (long) gateIndex * Float.BYTES));
    }
}
