package com.qxotic.jota.runtime.xla.pjrt;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;

/**
 * A {@code PJRT_Client}: the devices of one plugin, compilation and host transfers.
 *
 * <p>Thread-safe: each call holds a reference to the native client for its duration, so {@link
 * #close()} destroys it only once running calls return; later calls throw {@link
 * IllegalStateException}. Buffers and executables made by a client must be closed before it.
 */
public final class PjrtClient implements AutoCloseable {

    /** {@code PJRT_HostBufferSemantics_kImmutableOnlyDuringCall}. */
    private static final int IMMUTABLE_ONLY_DURING_CALL = 0;

    private final PjrtApi api;
    private final NativeHandle handle;
    private final List<PjrtDevice> devices;

    private PjrtClient(PjrtApi api, MemorySegment handle) {
        this.api = api;
        this.handle = new NativeHandle(api, "PJRT_Client_Destroy", "client", handle);
        this.devices = withHandle(this::queryDevices);
    }

    /** Initializes the plugin if needed and creates a client with default options. */
    public static PjrtClient create(PjrtApi api) {
        return create(api, Map.of());
    }

    /**
     * Initializes the plugin if needed and creates a client with {@code options}, passed as {@code
     * PJRT_NamedValue}s: each value is a {@link String}, a {@link Long} (int64), a {@code long[]}
     * (int64 list), a {@link Float} or a {@link Boolean}. Option names and types are the plugin's
     * (e.g. {@code cpu_device_count}: int64 on the XLA CPU plugin; {@code visible_devices}: int64
     * list, {@code memory_fraction}: float, {@code preallocate}: bool on the GPU plugins); a plugin
     * refuses an unknown name or a wrong type.
     */
    public static PjrtClient create(PjrtApi api, Map<String, ?> options) {
        api.initialize();
        try (Arena arena = Arena.ofConfined()) {
            // PJRT_Client_Create_Args: size, ext, create_options, num_options, kv_get, kv_get_arg,
            // kv_put, kv_put_arg, client (out), kv_try_get, kv_try_get_arg
            MemorySegment args = Structs.alloc(arena, 11);
            if (!options.isEmpty()) {
                Structs.ptr(args, 2, namedValues(arena, options));
                Structs.u64(args, 3, options.size());
            }
            api.check("PJRT_Client_Create", args);
            return new PjrtClient(api, Structs.ptr(args, 8));
        }
    }

    /** {@code PJRT_NamedValue_Type} values. */
    private static final int NV_STRING = 0;

    private static final int NV_INT64 = 1;
    private static final int NV_INT64_LIST = 2;
    private static final int NV_FLOAT = 3;
    private static final int NV_BOOL = 4;

    /**
     * A contiguous {@code PJRT_NamedValue} array. Each element: size, ext, name, name_size, type
     * (int, padded), union { string / int64 / int64 array / float / bool }, value_size: 7 slots.
     */
    static MemorySegment namedValues(Arena arena, Map<String, ?> options) {
        int slots = 7;
        long stride = slots * Structs.SLOT;
        MemorySegment array = arena.allocate(stride * options.size(), Structs.SLOT);
        int i = 0;
        for (Map.Entry<String, ?> e : options.entrySet()) {
            MemorySegment nv = array.asSlice(i++ * stride, stride);
            nv.set(JAVA_LONG, 0, stride);
            byte[] name = e.getKey().getBytes(StandardCharsets.UTF_8);
            Structs.ptr(nv, 2, Structs.bytes(arena, name));
            Structs.u64(nv, 3, name.length);
            long union = 5 * Structs.SLOT;
            switch (e.getValue()) {
                case String v -> {
                    byte[] bytes = v.getBytes(StandardCharsets.UTF_8);
                    Structs.i32(nv, 4, NV_STRING);
                    Structs.ptr(nv, 5, Structs.bytes(arena, bytes));
                    Structs.u64(nv, 6, bytes.length);
                }
                case Long v -> {
                    Structs.i32(nv, 4, NV_INT64);
                    nv.set(JAVA_LONG, union, v);
                    Structs.u64(nv, 6, 1);
                }
                case long[] v -> {
                    MemorySegment values = arena.allocate(JAVA_LONG, Math.max(1, v.length));
                    MemorySegment.copy(v, 0, values, JAVA_LONG, 0, v.length);
                    Structs.i32(nv, 4, NV_INT64_LIST);
                    Structs.ptr(nv, 5, values);
                    Structs.u64(nv, 6, v.length);
                }
                case Float v -> {
                    Structs.i32(nv, 4, NV_FLOAT);
                    nv.set(JAVA_FLOAT, union, v);
                    Structs.u64(nv, 6, 1);
                }
                case Boolean v -> {
                    Structs.i32(nv, 4, NV_BOOL);
                    nv.set(JAVA_BYTE, union, (byte) (v ? 1 : 0));
                    Structs.u64(nv, 6, 1);
                }
                default ->
                        throw new IllegalArgumentException(
                                "client option "
                                        + e.getKey()
                                        + ": unsupported value type "
                                        + e.getValue().getClass().getName()
                                        + " (String, Long, long[], Float or Boolean)");
            }
        }
        return array;
    }

    public PjrtApi api() {
        return api;
    }

    /** {@code PJRT_Client_PlatformName}, e.g. {@code "cpu"}, {@code "cuda"}. */
    public String platformName() {
        return stringQuery("PJRT_Client_PlatformName");
    }

    /** {@code PJRT_Client_PlatformVersion}. */
    public String platformVersion() {
        return stringQuery("PJRT_Client_PlatformVersion");
    }

    /** The addressable devices. */
    public List<PjrtDevice> devices() {
        return devices;
    }

    /**
     * {@code PJRT_Executable_DeserializeAndLoad}: loads bytes from {@link
     * PjrtLoadedExecutable#serialize}. {@code compileOptions} overrides the options recorded in the
     * executable (null keeps them).
     */
    public PjrtLoadedExecutable deserialize(byte[] serialized, byte[] compileOptions) {
        return withHandle(self -> deserialize(self, serialized, compileOptions));
    }

    private PjrtLoadedExecutable deserialize(
            MemorySegment self, byte[] serialized, byte[] compileOptions) {
        try (Arena arena = Arena.ofConfined()) {
            // PJRT_Executable_DeserializeAndLoad_Args: size, ext, client, serialized_executable,
            // serialized_executable_size, loaded_executable (out),
            // overridden_serialized_compile_options, overridden_serialized_compile_options_size
            MemorySegment args = Structs.alloc(arena, 8);
            Structs.ptr(args, 2, self);
            Structs.ptr(args, 3, Structs.bytes(arena, serialized));
            Structs.u64(args, 4, serialized.length);
            if (compileOptions != null) {
                Structs.ptr(args, 6, Structs.bytes(arena, compileOptions));
                Structs.u64(args, 7, compileOptions.length);
            }
            api.check("PJRT_Executable_DeserializeAndLoad", args);
            return new PjrtLoadedExecutable(api, Structs.ptr(args, 5));
        }
    }

    /**
     * Compiles {@code code}. {@code format} is {@code "mlir"} (StableHLO text, plain bytecode or
     * portable artifact) or {@code "hlo"}; {@code compileOptions} is a serialized {@code
     * CompileOptionsProto} (see {@code CompileOptions}), which also picks the device.
     */
    public PjrtLoadedExecutable compile(byte[] code, String format, byte[] compileOptions) {
        return withHandle(self -> compile(self, code, format, compileOptions));
    }

    private PjrtLoadedExecutable compile(
            MemorySegment self, byte[] code, String format, byte[] compileOptions) {
        try (Arena arena = Arena.ofConfined()) {
            byte[] fmt = format.getBytes(StandardCharsets.UTF_8);
            // PJRT_Program: size, ext, code, code_size, format, format_size
            MemorySegment program = Structs.alloc(arena, 6);
            Structs.ptr(program, 2, Structs.bytes(arena, code));
            Structs.u64(program, 3, code.length);
            Structs.ptr(program, 4, Structs.bytes(arena, fmt));
            Structs.u64(program, 5, fmt.length);
            // PJRT_Client_Compile_Args: size, ext, client, program, compile_options,
            // compile_options_size, executable (out)
            MemorySegment args = Structs.alloc(arena, 7);
            Structs.ptr(args, 2, self);
            Structs.ptr(args, 3, program);
            Structs.ptr(args, 4, Structs.bytes(arena, compileOptions));
            Structs.u64(args, 5, compileOptions.length);
            api.check("PJRT_Client_Compile", args);
            return new PjrtLoadedExecutable(api, Structs.ptr(args, 6));
        }
    }

    /**
     * Copies a dense row-major host array to {@code device}; {@code data} may be released when this
     * returns.
     */
    public PjrtBuffer bufferFromHost(
            MemorySegment data, PjrtBufferType type, long[] dims, PjrtDevice device) {
        return bufferFromHost(data, type, dims, null, device);
    }

    /**
     * Copies a strided host array to {@code device}: element {@code (i_0, ..., i_n-1)} is at byte
     * {@code sum(i_k * byteStrides[k])} of {@code data}, which must cover every element; null
     * strides mean dense row-major. The plugin makes the device copy dense (on the host, while
     * copying). {@code data} may be released when this returns.
     */
    public PjrtBuffer bufferFromHost(
            MemorySegment data,
            PjrtBufferType type,
            long[] dims,
            long[] byteStrides,
            PjrtDevice device) {
        if (byteStrides != null && byteStrides.length != dims.length) {
            throw new IllegalArgumentException(
                    byteStrides.length + " byte strides for " + dims.length + " dimensions");
        }
        return withHandle(self -> bufferFromHost(self, data, type, dims, byteStrides, device));
    }

    private PjrtBuffer bufferFromHost(
            MemorySegment self,
            MemorySegment data,
            PjrtBufferType type,
            long[] dims,
            long[] byteStrides,
            PjrtDevice device) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dimSeg = arena.allocate(JAVA_LONG, Math.max(1, dims.length));
            for (int i = 0; i < dims.length; i++) {
                dimSeg.setAtIndex(JAVA_LONG, i, dims[i]);
            }
            // PJRT_Client_BufferFromHostBuffer_Args: size, ext, client, data, type, dims,
            // num_dims, byte_strides, num_byte_strides, host_buffer_semantics, device, memory,
            // device_layout, done_with_host_buffer (out), buffer (out)
            MemorySegment args = Structs.alloc(arena, 15);
            Structs.ptr(args, 2, self);
            Structs.ptr(args, 3, data);
            Structs.i32(args, 4, type.value());
            Structs.ptr(args, 5, dimSeg);
            Structs.u64(args, 6, dims.length);
            if (byteStrides != null) {
                MemorySegment strideSeg = arena.allocate(JAVA_LONG, Math.max(1, dims.length));
                MemorySegment.copy(byteStrides, 0, strideSeg, JAVA_LONG, 0, dims.length);
                Structs.ptr(args, 7, strideSeg);
                Structs.u64(args, 8, dims.length);
            }
            Structs.i32(args, 9, IMMUTABLE_ONLY_DURING_CALL);
            Structs.ptr(args, 10, device.handle());
            api.check("PJRT_Client_BufferFromHostBuffer", args);
            PjrtBuffer buffer = new PjrtBuffer(api, Structs.ptr(args, 14));
            try {
                api.awaitAndDestroy("PJRT_Client_BufferFromHostBuffer", Structs.ptr(args, 13));
            } catch (RuntimeException e) {
                buffer.close();
                throw e;
            }
            return buffer;
        }
    }

    private List<PjrtDevice> queryDevices(MemorySegment self) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment args = Structs.alloc(arena, 5);
            Structs.ptr(args, 2, self);
            api.check("PJRT_Client_AddressableDevices", args);
            long n = Structs.u64(args, 4);
            MemorySegment array = Structs.ptr(args, 3).reinterpret(n * ADDRESS.byteSize());
            List<PjrtDevice> list = new ArrayList<>();
            for (int i = 0; i < n; i++) {
                MemorySegment device = array.getAtIndex(ADDRESS, i);
                MemorySegment description = deviceDescription(arena, device);
                list.add(
                        new PjrtDevice(
                                device,
                                i,
                                deviceId(arena, description),
                                deviceKind(arena, description)));
            }
            return List.copyOf(list);
        }
    }

    private MemorySegment deviceDescription(Arena arena, MemorySegment device) {
        MemorySegment get = Structs.alloc(arena, 4);
        Structs.ptr(get, 2, device);
        api.check("PJRT_Device_GetDescription", get);
        return Structs.ptr(get, 3);
    }

    private int deviceId(Arena arena, MemorySegment description) {
        // PJRT_DeviceDescription_Id_Args: size, ext, device_description, id (int, last)
        MemorySegment id = Structs.allocEndingInInt(arena, 4);
        Structs.ptr(id, 2, description);
        api.check("PJRT_DeviceDescription_Id", id);
        return Structs.i32(id, 3);
    }

    private String deviceKind(Arena arena, MemorySegment description) {
        MemorySegment kind = Structs.alloc(arena, 5);
        Structs.ptr(kind, 2, description);
        api.check("PJRT_DeviceDescription_Kind", kind);
        return Structs.string(Structs.ptr(kind, 3), Structs.u64(kind, 4));
    }

    private String stringQuery(String function) {
        return withHandle(
                self -> {
                    try (Arena arena = Arena.ofConfined()) {
                        MemorySegment args = Structs.alloc(arena, 5);
                        Structs.ptr(args, 2, self);
                        api.check(function, args);
                        return Structs.string(Structs.ptr(args, 3), Structs.u64(args, 4));
                    }
                });
    }

    private <T> T withHandle(Function<MemorySegment, T> call) {
        MemorySegment self = handle.acquire();
        try {
            return call.apply(self);
        } finally {
            handle.release();
        }
    }

    /** Closes (idempotent); the native client is destroyed once running calls return. */
    @Override
    public void close() {
        handle.close();
    }
}
