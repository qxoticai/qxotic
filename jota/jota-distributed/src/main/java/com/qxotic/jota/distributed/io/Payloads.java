package com.qxotic.jota.distributed.io;

import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.MemorySegment;
import java.nio.ByteOrder;

/** Byte-level access to dense row-major views, for the transports. */
public final class Payloads {

    private Payloads() {}

    /** Bytes of a dense view. */
    public static long byteSize(MemoryView<?> view) {
        if (view.dataType().elementsPerBlock() != 1) {
            throw new IllegalArgumentException("block types cannot be sent: " + view.dataType());
        }
        return Math.multiplyExact(view.shape().size(), view.dataType().byteSize());
    }

    /**
     * The bytes of {@code view} as a segment: a slice of its memory for a dense row-major view
     * backed by a {@link MemorySegment} or a primitive array.
     */
    public static MemorySegment segment(MemoryView<?> view) {
        if (view.shape().size() > 1 && !view.isRowMajorContiguous()) {
            throw new IllegalArgumentException(
                    "payload must be dense row-major, got layout " + view.layout());
        }
        Object base = view.memory().base();
        MemorySegment whole =
                switch (base) {
                    case MemorySegment s -> s;
                    case byte[] a -> MemorySegment.ofArray(a);
                    case short[] a -> MemorySegment.ofArray(a);
                    case int[] a -> MemorySegment.ofArray(a);
                    case long[] a -> MemorySegment.ofArray(a);
                    case float[] a -> MemorySegment.ofArray(a);
                    case double[] a -> MemorySegment.ofArray(a);
                    default ->
                            throw new IllegalArgumentException(
                                    "unsupported memory for a payload: "
                                            + base.getClass().getSimpleName());
                };
        return whole.asSlice(view.byteOffset(), byteSize(view));
    }

    /** Copies {@code bytes} into {@code destination}, which must have exactly that size. */
    public static void copyInto(MemorySegment bytes, MemoryView<?> destination) {
        MemorySegment dst = segment(destination);
        if (dst.byteSize() != bytes.byteSize()) {
            throw new IllegalArgumentException(
                    "payload is "
                            + bytes.byteSize()
                            + " bytes, destination "
                            + destination.dataType()
                            + destination.shape()
                            + " is "
                            + dst.byteSize());
        }
        MemorySegment.copy(bytes, 0, dst, 0, bytes.byteSize());
    }

    /** Wire payloads are raw native-order bytes; every rank must agree on the order. */
    public static void requireLittleEndian() {
        if (ByteOrder.nativeOrder() != ByteOrder.LITTLE_ENDIAN) {
            throw new UnsupportedOperationException(
                    "jota-distributed sends raw little-endian payloads; this platform is "
                            + ByteOrder.nativeOrder());
        }
    }
}
