package com.qxotic.jota.runtime.xla.pjrt;

import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

/**
 * A {@code PJRT_Buffer}: an array on a device, dense, in the layout the plugin chose ({@link
 * #deviceMinorToMajor()}; row-major on the XLA CPU plugin).
 *
 * <p>Thread-safe: every call (and {@link PjrtLoadedExecutable#execute} for its arguments) holds a
 * reference to the native buffer for its duration, so a concurrent {@link #close()} (e.g. from a
 * {@code Cleaner}) destroys it only when that call returns; a call on a destroyed buffer throws
 * {@link IllegalStateException}.
 */
public final class PjrtBuffer implements AutoCloseable {

    private final PjrtApi api;
    private final NativeHandle handle;

    PjrtBuffer(PjrtApi api, MemorySegment handle) {
        this.api = api;
        this.handle = new NativeHandle(api, "PJRT_Buffer_Destroy", "buffer", handle);
    }

    /** The live native handle, referenced until the matching {@link #release()}. */
    MemorySegment acquire() {
        return handle.acquire();
    }

    void release() {
        handle.release();
    }

    /** True once closed (the native buffer may still live while a call uses it). */
    public boolean isClosed() {
        return handle.isClosed();
    }

    /** The element type. */
    public PjrtBufferType type() {
        MemorySegment self = acquire();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment args = Structs.allocEndingInInt(arena, 4);
            Structs.ptr(args, 2, self);
            api.check("PJRT_Buffer_ElementType", args);
            return PjrtBufferType.of(Structs.i32(args, 3));
        } finally {
            release();
        }
    }

    /** The dimensions (empty for a scalar). */
    public long[] dimensions() {
        MemorySegment self = acquire();
        try {
            return dimensions(self);
        } finally {
            release();
        }
    }

    private long[] dimensions(MemorySegment self) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment args = Structs.alloc(arena, 5);
            Structs.ptr(args, 2, self);
            api.check("PJRT_Buffer_Dimensions", args);
            long n = Structs.u64(args, 4);
            return n == 0
                    ? new long[0]
                    : Structs.ptr(args, 3).reinterpret(n * 8).toArray(JAVA_LONG);
        }
    }

    /**
     * The buffer's layout on the device as {@code minor_to_major} (row-major is {@code [rank-1,
     * ..., 0]}), or null when the plugin does not report a plain one: no {@code
     * PJRT_Buffer_GetMemoryLayout}, a strides layout, or a tiled layout with tiles.
     *
     * <p>Reads are always row-major whatever this says ({@link #copyToHost} asks for a row-major
     * host layout); a different device layout only makes each read transpose.
     */
    public long[] deviceMinorToMajor() {
        if (!api.supports("PJRT_Buffer_GetMemoryLayout")) {
            return null;
        }
        MemorySegment self = acquire();
        try (Arena arena = Arena.ofConfined()) {
            // PJRT_Buffer_GetMemoryLayout_Args: size, ext, buffer, layout (out, 10 slots:
            // size, ext, union { tiled: size, ext, minor_to_major, its size, tile_dims,
            // tile_dim_sizes, num_tiles }, type)
            // the layout ends in an int but is padded to 8 bytes: struct_size is 13 full slots
            MemorySegment args = Structs.alloc(arena, 13);
            Structs.ptr(args, 2, self);
            api.check("PJRT_Buffer_GetMemoryLayout", args);
            if (Structs.i32(args, 12) != TILED || Structs.u64(args, 11) != 0) {
                return null;
            }
            long n = Structs.u64(args, 8);
            return n == 0
                    ? new long[0]
                    : Structs.ptr(args, 7).reinterpret(n * 8).toArray(JAVA_LONG);
        } finally {
            release();
        }
    }

    /** True when {@link #deviceMinorToMajor()} is the row-major order. */
    public static boolean isRowMajor(long[] minorToMajor) {
        int r = minorToMajor.length;
        for (int i = 0; i < r; i++) {
            if (minorToMajor[i] != r - 1 - i) {
                return false;
            }
        }
        return true;
    }

    /**
     * Waits until the buffer's contents are defined (e.g. the execution that produces it has
     * completed); throws the error of a failed producer.
     */
    public void awaitReady() {
        MemorySegment self = acquire();
        try (Arena arena = Arena.ofConfined()) {
            // PJRT_Buffer_ReadyEvent_Args: size, ext, buffer, event (out)
            MemorySegment args = Structs.alloc(arena, 4);
            Structs.ptr(args, 2, self);
            api.check("PJRT_Buffer_ReadyEvent", args);
            api.awaitAndDestroy("PJRT_Buffer_ReadyEvent", Structs.ptr(args, 3));
        } finally {
            release();
        }
    }

    /** The size in bytes of the host copy {@link #copyToHost} writes. */
    public long hostSize() {
        MemorySegment self = acquire();
        try {
            return hostSize(self);
        } finally {
            release();
        }
    }

    /** Copies the buffer into {@code dst} (row-major, dense) and waits for the copy. */
    public void copyToHost(MemorySegment dst) {
        MemorySegment self = acquire();
        try {
            copyToHost(self, dst, hostSize(self));
        } finally {
            release();
        }
    }

    /** The buffer's contents in a new segment of {@code arena}. */
    public MemorySegment toHost(Arena arena) {
        MemorySegment self = acquire();
        try {
            long size = hostSize(self);
            MemorySegment dst = arena.allocate(Math.max(1, size), 64).asSlice(0, size);
            copyToHost(self, dst, size);
            return dst;
        } finally {
            release();
        }
    }

    private long hostSize(MemorySegment self) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment args =
                    toHostArgs(arena, self, dimensions(self).length, MemorySegment.NULL, 0);
            api.check("PJRT_Buffer_ToHostBuffer", args);
            return Structs.u64(args, 5);
        }
    }

    private void copyToHost(MemorySegment self, MemorySegment dst, long size) {
        if (dst.byteSize() < size) {
            throw new IllegalArgumentException(
                    "destination has " + dst.byteSize() + " bytes, buffer needs " + size);
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment args = toHostArgs(arena, self, dimensions(self).length, dst, size);
            api.check("PJRT_Buffer_ToHostBuffer", args);
            api.awaitAndDestroy("PJRT_Buffer_ToHostBuffer", Structs.ptr(args, 6));
        }
    }

    // PJRT_Buffer_ToHostBuffer_Args: size, ext, src, host_layout, dst, dst_size, event
    private static MemorySegment toHostArgs(
            Arena arena, MemorySegment self, int rank, MemorySegment dst, long size) {
        MemorySegment args = Structs.alloc(arena, 7);
        Structs.ptr(args, 2, self);
        Structs.ptr(args, 3, rowMajorLayout(arena, rank));
        Structs.ptr(args, 4, dst);
        Structs.u64(args, 5, size);
        return args;
    }

    /**
     * A dense row-major {@code PJRT_Buffer_MemoryLayout} for the host copy: without one (a null
     * {@code host_layout}) PJRT copies in the buffer's device layout, which a plugin may choose
     * otherwise (a GPU's preferred layout), and jota would read the elements in the wrong order.
     * Tiled type with {@code minor_to_major = [rank-1, ..., 0]} and no tiles: the only host layout
     * the C API accepts.
     */
    static MemorySegment rowMajorLayout(Arena arena, int rank) {
        // PJRT_Buffer_MemoryLayout: size, ext, union { tiled (7 slots), strides (4) }, type (int)
        MemorySegment layout = Structs.allocEndingInInt(arena, 10);
        // PJRT_Buffer_MemoryLayout_Tiled: size, ext, minor_to_major, its size, tile_dims,
        // tile_dim_sizes, num_tiles
        MemorySegment tiled = layout.asSlice(2 * Structs.SLOT, 7 * Structs.SLOT);
        tiled.set(JAVA_LONG, 0, 7 * Structs.SLOT);
        MemorySegment minorToMajor = arena.allocate(JAVA_LONG, Math.max(1, rank));
        for (int i = 0; i < rank; i++) {
            minorToMajor.setAtIndex(JAVA_LONG, i, rank - 1 - i);
        }
        Structs.ptr(tiled, 2, minorToMajor);
        Structs.u64(tiled, 3, rank);
        Structs.i32(layout, 9, TILED);
        return layout;
    }

    /** {@code PJRT_Buffer_MemoryLayout_Type_Tiled}. */
    private static final int TILED = 0;

    /**
     * Closes (idempotent, thread-safe); the native buffer is destroyed now, or when the calls using
     * it return.
     */
    @Override
    public void close() {
        handle.close();
    }
}
