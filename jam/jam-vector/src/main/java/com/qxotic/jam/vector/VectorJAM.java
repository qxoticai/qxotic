package com.qxotic.jam.vector;

import com.qxotic.jam.JAM;
import com.qxotic.jam.internal.GGMLType;
import com.qxotic.jam.internal.MemoryChecks;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Java Vector API {@link JAM} backend - jam-vector's self-contained matmul, peer to the scalar and
 * native backends. Each tileable weight dtype is dispatched straight to its kernel on the raw
 * operand segments - no tensor reconstruction: the dequant-to-scratch band gemm, every dtype's
 * route (Q8_0's register tiles stay behind {@code -Djam.vector.q8=tile}).
 *
 * <p>PREFILL only ({@code n > 1}) with F32 activations + result. Decode ({@code n == 1},
 * bandwidth-bound), non-tileable dtypes, strided weights, and the absence of a usable SIMD width
 * all return {@link #EUNSUPPORTED} for the caller's scalar floor. Activation/output are addressed
 * through {@link VectorSupport#GLOBAL} at absolute addresses (one segment type, so the access
 * folds), exactly as the kernels' own tests drive them.
 *
 * <p>The register-tile shape and vector width are resolved once in {@link VectorSupport} - auto by
 * default, overridable with {@code -Djam.vector.tile} / {@code -Djam.vector.width}; the k-quant/FP4
 * decoders run at 128/256/512-bit, so this backend is no longer pinned to AVX-512.
 */
public final class VectorJAM implements JAM {

    /**
     * Context-owned dequant scratch for the band kernels - reused across every {@code mm}, GC'd
     * with this instance (no static/ThreadLocal retention). Because the scratch is reused,
     * concurrent {@code mm} calls on one instance serialize through a fair (FIFO) lock ({@link
     * #mmLock}); the pool is concurrency-safe across band workers within one call.
     */
    private final Scratch scratch;

    /** Serializes {@link #mm} so the reused {@link #scratch} stays single-threaded per call. */
    private final ReentrantLock mmLock = new ReentrantLock(true);

    /**
     * Create the Vector API backend. Throws {@link IllegalStateException} if the {@code
     * jdk.incubator.vector} module is not on the module path - every kernel needs it. The check
     * runs before any Vector API type is referenced, so the message is actually reached; a bare
     * kernel reference would instead fail class init with a cryptic {@code NoClassDefFoundError}.
     * Callers that want a silent fallback probe {@link #isAvailable()} first (e.g. to select {@code
     * ScalarJAM} instead).
     */
    public VectorJAM(JAM.Parallel parallel) {
        if (!isAvailable()) {
            throw new IllegalStateException(
                    "VectorJAM needs the incubator Vector API module 'jdk.incubator.vector' and"
                        + " native access. Enable them on the java launch (and the module on javac"
                        + " when compiling): --add-modules jdk.incubator.vector"
                        + " --enable-native-access=ALL-UNNAMED");
        }
        this.scratch = new Scratch(parallel);
    }

    /**
     * Whether {@code jdk.incubator.vector} is resolved in the boot module layer - i.e. whether
     * {@code --add-modules jdk.incubator.vector} was in effect. Touches no Vector API type, so it
     * is safe to call even when the module is absent (unlike constructing the backend or any
     * kernel).
     */
    public static boolean isAvailable() {
        // GLOBAL is null when native access is denied (--illegal-native-access=deny): every kernel
        // addresses through it, so the backend is unavailable then. Checked second: touching
        // VectorSupport loads the Vector API.
        return ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent()
                && VectorSupport.GLOBAL != null;
    }

    @Override
    public int mm(
            MemorySegment w,
            long wOff,
            int wt,
            int ldw,
            MemorySegment a,
            long aOff,
            int at,
            int lda,
            MemorySegment r,
            long rOff,
            int rt,
            int ldr,
            int m,
            int n,
            int k) {
        MemoryChecks.requireNative(w, "weight W");
        MemoryChecks.requireNative(a, "activation A");
        MemoryChecks.requireNative(r, "result R");
        MemoryChecks.requireWritable(r, "result R");
        if (m <= 0 || n <= 0 || k <= 0 || ldw < k || lda < k || ldr < m)
            return EINVAL; // a shape no call can have, refused first as native does
        if (n == 1 || at != F32 || rt != F32 || VectorSupport.F_SPECIES.vectorBitSize() < 128)
            return EUNSUPPORTED;
        GGMLType t = GGMLType.byCode(wt);
        if (t == null) return EUNSUPPORTED; // unknown tag; untiled dtypes hit the switch default
        if (k % t.elementsPerBlock() != 0 || ldw % t.elementsPerBlock() != 0)
            return EINVAL; // a shape the type cannot have
        if (ldw != k) return EUNSUPPORTED; // only contiguous weight rows

        MemoryChecks.checkSegment("weight W", w, wOff, wt, ldw, m, k);
        MemoryChecks.checkSegment("activation A", a, aOff, at, lda, n, k);
        MemoryChecks.checkSegment("result R", r, rOff, rt, ldr, n, m);

        // Weight read relative to its slice (kernel wOff = 0); activation/output via GLOBAL at
        // absolute base.
        MemorySegment ws = w.asSlice(wOff);
        MemorySegment g = VectorSupport.GLOBAL;
        long ab = a.address() + aOff;
        long ob = r.address() + rOff;
        mmLock.lock();
        try {
            switch (wt) {
                case Q8_0 -> Q8Kernel.gemm(ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case Q4_0 -> Q4Kernel.gemm(ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case Q5_0 -> Q5Kernel.gemm(ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case Q4_K -> Q4KKernel.gemm(ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case Q5_K -> Q5KKernel.gemm(ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case Q6_K -> Q6KKernel.gemm(ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case MXFP4 -> Mxfp4Kernel.gemm(ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case NVFP4 -> Nvfp4Kernel.gemm(ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case Q1_0 -> Q1Kernel.gemm(ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case Q2_0 -> Q2Kernel.gemm(64, ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case PQ2_0 -> Q2Kernel.gemm(128, ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                case PTQ1_0 -> Ptq1Kernel.gemm(ws, g, ab, g, ob, lda, ldr, n, m, k, 0L, scratch);
                default -> {
                    return EUNSUPPORTED;
                }
            }
            return OK;
        } finally {
            mmLock.unlock();
            // The kernels read every operand through GLOBAL at raw absolute addresses, which the
            // GC cannot see: these fences keep the operands' (auto-)arenas alive across the whole
            // gemm - without them the JIT may drop the last reference after the address() hoist
            // above and the Cleaner could unmap mid-kernel. `this` pins the context scratch.
            Reference.reachabilityFence(w);
            Reference.reachabilityFence(a);
            Reference.reachabilityFence(r);
            Reference.reachabilityFence(this);
        }
    }
}
