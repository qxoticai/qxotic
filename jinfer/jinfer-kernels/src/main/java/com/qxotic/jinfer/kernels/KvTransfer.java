package com.qxotic.jinfer.kernels;

import com.qxotic.jinfer.Views;
import com.qxotic.jota.DataType;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.util.function.IntPredicate;
import java.util.function.IntUnaryOperator;

/**
 * Direction-flagged bulk copies between resume-state storage and a cache blob. State-side access is
 * a raw {@code MemorySegment.copy} at the view's native encoding (FP16 KV = 2 bytes/element).
 * Codecs with a branching layout walk (windowed/recurrent layers) drive save AND restore through
 * one walk built on these, so the blob layout is single-sourced - layout drift between the two
 * mirrored directions is the structural risk in a codec.
 */
public final class KvTransfer {

    private KvTransfer() {}

    /** View elements ↔ blob bytes at the view's native encoding; returns the bytes moved. */
    public static long transfer(
            MemoryView<MemorySegment> t,
            long elemOff,
            MemorySegment blob,
            long byteOff,
            long elems,
            boolean out) {
        return transfer(t, DataType.FP16, elemOff, blob, byteOff, elems, out);
    }

    /** Dense view elements ↔ blob bytes at the view's native encoding. */
    public static long transfer(
            MemoryView<MemorySegment> t,
            DataType dtype,
            long elemOff,
            MemorySegment blob,
            long byteOff,
            long elems,
            boolean out) {
        Views.requireDense(t, dtype, "state");
        Views.checkAlive(t, "state");
        if (elemOff < 0 || elems < 0 || elemOff > t.shape().size() - elems)
            throw new IndexOutOfBoundsException(
                    "state elements ["
                            + elemOff
                            + ","
                            + Math.addExact(elemOff, elems)
                            + ") out of "
                            + t.shape().size());
        long elemBytes = dtype.byteSize();
        long srcByte = Math.addExact(t.byteOffset(), Math.multiplyExact(elemOff, elemBytes));
        long bytes = Math.multiplyExact(elems, elemBytes);
        if (byteOff < 0 || byteOff > blob.byteSize() - bytes)
            throw new IndexOutOfBoundsException(
                    "blob bytes ["
                            + byteOff
                            + ","
                            + Math.addExact(byteOff, bytes)
                            + ") out of "
                            + blob.byteSize());
        if (out) {
            MemorySegment.copy(t.memory().base(), srcByte, blob, byteOff, bytes);
        } else {
            MemorySegment.copy(blob, byteOff, t.memory().base(), srcByte, bytes);
        }
        return bytes;
    }

    /**
     * Per-position rows of a sliding-window layer, stored through their ring slots {@code pos &
     * (w-1)}: one blob row per position of {@code [from,to)}, walked as contiguous slot runs.
     *
     * <p>Aliasing is safe by construction. A span longer than {@code w} reads a NEWER aliased row
     * for its dead positions, but every row a resume can ever need - the last {@code w} before any
     * block end - was live when its block was saved; and restore replays chains in ascending
     * position order, so aliased slot writes end with the newest (correct) row. Returns the bytes
     * covered: {@code (to-from) * rowElems * 2} (F16).
     */
    public static long ringSpan(
            MemoryView<MemorySegment> ring,
            int from,
            int to,
            int w,
            long rowElems,
            MemorySegment blob,
            long byteOff,
            boolean out) {
        long off = byteOff;
        int done = 0, n = to - from;
        while (done < n) {
            int slot = (from + done) & (w - 1);
            int run = Math.min(n - done, w - slot); // stop at the ring edge
            off += transfer(ring, slot * rowElems, blob, off, run * rowElems, out);
            done += run;
        }
        return off - byteOff;
    }

    /**
     * Heap {@code float[]} ↔ blob bytes (raw byte copy, native order) - for recurrent state
     * matrices that live as plain arrays; returns the bytes moved.
     */
    public static long transfer(float[] a, MemorySegment blob, long byteOff, boolean out) {
        MemorySegment heap = MemorySegment.ofArray(a);
        long bytes = a.length * 4L;
        if (out) {
            MemorySegment.copy(heap, 0, blob, byteOff, bytes);
        } else {
            MemorySegment.copy(blob, byteOff, heap, 0, bytes);
        }
        return bytes;
    }

    /** Bytes per position across {@code layers} FP16 K/V caches with per-layer width. */
    public static long kvRowBytes(int layers, IntUnaryOperator kvDimOfLayer) {
        long rowBytes = 0;
        for (int layer = 0; layer < layers; layer++) {
            rowBytes =
                    Math.addExact(
                            rowBytes,
                            Math.multiplyExact(2L * Short.BYTES, kvDimOfLayer.applyAsInt(layer)));
        }
        return rowBytes;
    }

    /** Bytes per position across {@code layers} uniform-width FP16 K/V caches. */
    public static long kvRowBytes(int layers, int kvDim) {
        return Math.multiplyExact(2L * Short.BYTES * layers, (long) kvDim);
    }

    /**
     * Transfers {@code [from, to)} across {@code layers} full-attention FP16 K/V caches in exact
     * {@code [layer 0 K, layer 0 V, layer 1 K, layer 1 V, ...]} order; returns the updated blob
     * byte offset.
     */
    public static long transferFullLayers(
            MemoryView<MemorySegment>[] keyCache,
            MemoryView<MemorySegment>[] valueCache,
            int layers,
            int from,
            int to,
            int kvDim,
            MemorySegment blob,
            long offset,
            boolean capture) {
        long elements = Math.multiplyExact((long) (to - from), kvDim);
        long elementOffset = Math.multiplyExact((long) from, kvDim);
        for (int layer = 0; layer < layers; layer++) {
            offset += transfer(keyCache[layer], elementOffset, blob, offset, elements, capture);
            offset += transfer(valueCache[layer], elementOffset, blob, offset, elements, capture);
        }
        return offset;
    }

    /**
     * Transfers {@code [from, to)} across {@code layers} mixed full-attention / sliding-window ring
     * FP16 K/V caches with per-layer {@code kvDim}; preserves exact {@code [layer 0 K, layer 0 V,
     * ...]} layout and returns the updated blob byte offset.
     */
    public static long transferSwaLayers(
            MemoryView<MemorySegment>[] keyCache,
            MemoryView<MemorySegment>[] valueCache,
            int layers,
            IntPredicate isSwa,
            int slidingWindow,
            int from,
            int to,
            IntUnaryOperator kvDimOfLayer,
            MemorySegment blob,
            long offset,
            boolean capture) {
        for (int layer = 0; layer < layers; layer++) {
            int kvDim = kvDimOfLayer.applyAsInt(layer);
            if (isSwa.test(layer)) {
                offset +=
                        ringSpan(
                                keyCache[layer],
                                from,
                                to,
                                slidingWindow,
                                kvDim,
                                blob,
                                offset,
                                capture);
                offset +=
                        ringSpan(
                                valueCache[layer],
                                from,
                                to,
                                slidingWindow,
                                kvDim,
                                blob,
                                offset,
                                capture);
            } else {
                long elements = Math.multiplyExact((long) (to - from), kvDim);
                long elementOffset = Math.multiplyExact((long) from, kvDim);
                offset += transfer(keyCache[layer], elementOffset, blob, offset, elements, capture);
                offset +=
                        transfer(valueCache[layer], elementOffset, blob, offset, elements, capture);
            }
        }
        return offset;
    }

    /** Uniform-{@code kvDim} overload of {@link #transferSwaLayers}. */
    public static long transferSwaLayers(
            MemoryView<MemorySegment>[] keyCache,
            MemoryView<MemorySegment>[] valueCache,
            int layers,
            IntPredicate isSwa,
            int slidingWindow,
            int from,
            int to,
            int kvDim,
            MemorySegment blob,
            long offset,
            boolean capture) {
        return transferSwaLayers(
                keyCache,
                valueCache,
                layers,
                isSwa,
                slidingWindow,
                from,
                to,
                ignored -> kvDim,
                blob,
                offset,
                capture);
    }
}
