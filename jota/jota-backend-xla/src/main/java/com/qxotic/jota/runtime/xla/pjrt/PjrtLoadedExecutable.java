package com.qxotic.jota.runtime.xla.pjrt;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.List;

/**
 * A {@code PJRT_LoadedExecutable}: a program compiled for, and loaded on, one device.
 *
 * <p>Reference-counted so that a cache can evict (close) an executable that another thread is
 * running: {@link #close()} only marks it closed, and the native executable is destroyed when the
 * last holder of {@link #retain()} calls {@link #release()}. {@link #execute} and {@link
 * #serialize} hold a reference for their own duration (they still work on a closed executable that
 * someone retains); on a destroyed executable they throw {@link IllegalStateException} instead of
 * touching freed native memory.
 */
public final class PjrtLoadedExecutable implements AutoCloseable {

    /** PJRT_ExecuteOptions of header 0.81 (14 fields), all defaults. */
    private static final int EXECUTE_OPTIONS_SLOTS = 14;

    private final PjrtApi api;
    private final NativeHandle handle;
    private final int numOutputs;

    PjrtLoadedExecutable(PjrtApi api, MemorySegment handle) {
        this.api = api;
        this.handle = new NativeHandle(api, "PJRT_LoadedExecutable_Destroy", "executable", handle);
        this.numOutputs = queryNumOutputs();
    }

    /** The number of results of {@code @main} (tuples are untupled by XLA). */
    public int numOutputs() {
        return numOutputs;
    }

    /**
     * Runs the executable on its device with {@code arguments} (in {@code @main} parameter order)
     * and waits for completion; an execution error is thrown here. The caller owns, and must close,
     * the returned buffers.
     */
    public List<PjrtBuffer> execute(List<PjrtBuffer> arguments) {
        return execute(arguments, true);
    }

    /**
     * Starts the executable on its device with {@code arguments} and returns its output buffers
     * without waiting for the execution to complete (PJRT's asynchronous dispatch). The outputs can
     * be passed to further executions at once (PJRT orders them after this one) and are ready when
     * a download ({@link PjrtBuffer#copyToHost}) or {@link PjrtBuffer#awaitReady()} returns; an
     * execution error is set on the outputs and thrown by those calls, and by later executions'
     * downloads that depend on them.
     *
     * <p>Closing the arguments, the outputs or this executable while the execution runs is safe:
     * PJRT frees device memory and executables only after the executions that use them complete
     * ({@code PJRT_Buffer_Delete}, {@code PjRtLoadedExecutable::Delete}). The caller owns, and must
     * close, the returned buffers.
     */
    public List<PjrtBuffer> dispatch(List<PjrtBuffer> arguments) {
        return execute(arguments, false);
    }

    private List<PjrtBuffer> execute(List<PjrtBuffer> arguments, boolean await) {
        MemorySegment self = handle.acquire();
        int acquired = 0;
        try {
            MemorySegment[] argHandles = new MemorySegment[arguments.size()];
            for (; acquired < argHandles.length; acquired++) {
                argHandles[acquired] = arguments.get(acquired).acquire();
            }
            return execute(self, argHandles, await);
        } finally {
            for (int i = 0; i < acquired; i++) {
                arguments.get(i).release();
            }
            handle.release();
        }
    }

    private List<PjrtBuffer> execute(MemorySegment self, MemorySegment[] arguments, boolean await) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment options = Structs.alloc(arena, EXECUTE_OPTIONS_SLOTS);

            MemorySegment argList = arena.allocate(ADDRESS, Math.max(1, arguments.length));
            for (int i = 0; i < arguments.length; i++) {
                argList.setAtIndex(ADDRESS, i, arguments[i]);
            }
            MemorySegment argLists = arena.allocate(ADDRESS, 1);
            argLists.setAtIndex(ADDRESS, 0, argList);

            MemorySegment outList = arena.allocate(ADDRESS, Math.max(1, numOutputs));
            MemorySegment outLists = arena.allocate(ADDRESS, 1);
            outLists.setAtIndex(ADDRESS, 0, outList);
            // no completion event when not awaited: PJRT then creates none
            MemorySegment events = await ? arena.allocate(ADDRESS, 1) : MemorySegment.NULL;

            // PJRT_LoadedExecutable_Execute_Args: size, ext, executable, options, argument_lists,
            // num_devices, num_args, output_lists, device_complete_events, execute_device
            MemorySegment args = Structs.alloc(arena, 10);
            Structs.ptr(args, 2, self);
            Structs.ptr(args, 3, options);
            Structs.ptr(args, 4, argLists);
            Structs.u64(args, 5, 1);
            Structs.u64(args, 6, arguments.length);
            Structs.ptr(args, 7, outLists);
            Structs.ptr(args, 8, events);
            api.check("PJRT_LoadedExecutable_Execute", args);

            List<PjrtBuffer> outputs = new ArrayList<>(numOutputs);
            for (int i = 0; i < numOutputs; i++) {
                outputs.add(new PjrtBuffer(api, outList.getAtIndex(ADDRESS, i)));
            }
            if (await) {
                try {
                    api.awaitAndDestroy(
                            "PJRT_LoadedExecutable_Execute", events.getAtIndex(ADDRESS, 0));
                } catch (RuntimeException e) {
                    outputs.forEach(PjrtBuffer::close);
                    throw e;
                }
            }
            return outputs;
        }
    }

    private int queryNumOutputs() {
        MemorySegment self = handle.acquire();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment get = Structs.alloc(arena, 4);
            Structs.ptr(get, 2, self);
            api.check("PJRT_LoadedExecutable_GetExecutable", get);
            MemorySegment executable = Structs.ptr(get, 3);
            try {
                MemorySegment num = Structs.alloc(arena, 4);
                Structs.ptr(num, 2, executable);
                api.check("PJRT_Executable_NumOutputs", num);
                return Math.toIntExact(Structs.u64(num, 3));
            } finally {
                api.destroy("PJRT_Executable_Destroy", executable);
            }
        } finally {
            handle.release();
        }
    }

    /**
     * {@code PJRT_Executable_Serialize}: bytes that {@link PjrtClient#deserialize} turns back into
     * an executable, with the same plugin build (the format is plugin-specific).
     */
    public byte[] serialize() {
        MemorySegment self = handle.acquire();
        try {
            return serialize(self);
        } finally {
            handle.release();
        }
    }

    private byte[] serialize(MemorySegment self) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment get = Structs.alloc(arena, 4);
            Structs.ptr(get, 2, self);
            api.check("PJRT_LoadedExecutable_GetExecutable", get);
            MemorySegment executable = Structs.ptr(get, 3);
            try {
                // PJRT_Executable_Serialize_Args: size, ext, executable, serialized_bytes,
                // serialized_bytes_size, serialized_executable, serialized_executable_deleter
                MemorySegment args = Structs.alloc(arena, 7);
                Structs.ptr(args, 2, executable);
                api.check("PJRT_Executable_Serialize", args);
                MemorySegment backing = Structs.ptr(args, 5);
                try {
                    long size = Structs.u64(args, 4);
                    return Structs.ptr(args, 3).reinterpret(size).toArray(JAVA_BYTE);
                } finally {
                    api.callPointer(Structs.ptr(args, 6), backing);
                }
            } finally {
                api.destroy("PJRT_Executable_Destroy", executable);
            }
        }
    }

    /**
     * Takes a reference that keeps the native executable alive across a {@link #close()}; false
     * when already closed. Each successful call must be matched by one {@link #release()}.
     */
    public boolean retain() {
        return handle.retain();
    }

    /** Gives back a reference from {@link #retain()}; destroys a closed, unused executable. */
    public void release() {
        handle.release();
    }

    /** True once closed (the native executable may still live while retained). */
    public boolean isClosed() {
        return handle.isClosed();
    }

    /** Closes; the native executable is destroyed now, or by the last {@link #release()}. */
    @Override
    public void close() {
        handle.close();
    }
}
