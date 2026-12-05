package com.qxotic.jota.runtime.xla.pjrt;

import java.lang.foreign.MemorySegment;

/**
 * A reference-counted native PJRT handle, thread-safe: {@link #close()} only marks it closed, and
 * the native object is destroyed (by {@code destroyFunction}) when the last reference is released.
 * So a thread may close an object that another thread is using without freeing native memory under
 * it; a call on a destroyed handle throws {@link IllegalStateException} instead.
 */
final class NativeHandle {

    private final PjrtApi api;
    private final String destroyFunction;
    private final String what;
    private MemorySegment handle;
    private int users;
    private boolean closed;

    NativeHandle(PjrtApi api, String destroyFunction, String what, MemorySegment handle) {
        this.api = api;
        this.destroyFunction = destroyFunction;
        this.what = what;
        this.handle = handle;
    }

    /**
     * A reference for the duration of one call, returning the live handle: succeeds while the
     * native object lives, also after {@link #close()} when another holder keeps it alive. Each
     * call must be matched by one {@link #release()}.
     */
    synchronized MemorySegment acquire() {
        if (handle == null) {
            throw new IllegalStateException(what + " is closed");
        }
        users++;
        return handle;
    }

    /**
     * A reference that keeps the native object alive across a {@link #close()}; false when already
     * closed. Each successful call must be matched by one {@link #release()}.
     */
    synchronized boolean retain() {
        if (closed) {
            return false;
        }
        users++;
        return true;
    }

    /** Gives back a reference; destroys a closed, unused object. */
    synchronized void release() {
        if (users <= 0) {
            throw new IllegalStateException("release without acquire on " + what);
        }
        users--;
        destroyIfUnused();
    }

    synchronized boolean isClosed() {
        return closed;
    }

    /** Closes (idempotent); the native object is destroyed now, or by the last release. */
    synchronized void close() {
        closed = true;
        destroyIfUnused();
    }

    private void destroyIfUnused() {
        if (closed && users == 0 && handle != null) {
            MemorySegment h = handle;
            handle = null;
            api.destroy(destroyFunction, h);
        }
    }
}
