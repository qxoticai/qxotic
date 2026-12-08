package com.qxotic.jota.runtime.xla;

import com.qxotic.jota.DataType;
import com.qxotic.jota.Device;
import com.qxotic.jota.Environment;
import com.qxotic.jota.Layout;
import com.qxotic.jota.Shape;
import com.qxotic.jota.ir.tir.BinaryOp;
import com.qxotic.jota.ir.tir.BinaryOperator;
import com.qxotic.jota.ir.tir.GatherOp;
import com.qxotic.jota.ir.tir.IotaConstant;
import com.qxotic.jota.ir.tir.ScalarConstant;
import com.qxotic.jota.ir.tir.ScalarInput;
import com.qxotic.jota.ir.tir.TIRGraph;
import com.qxotic.jota.ir.tir.TIRNode;
import com.qxotic.jota.ir.tir.TensorInput;
import com.qxotic.jota.ir.tir.ViewOperation;
import com.qxotic.jota.ir.tir.ViewTransform;
import com.qxotic.jota.memory.Memory;
import com.qxotic.jota.memory.MemoryDomain;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.ComputeEngine;
import com.qxotic.jota.runtime.xla.pjrt.CompileOptions;
import com.qxotic.jota.runtime.xla.pjrt.PjrtBuffer;
import com.qxotic.jota.runtime.xla.pjrt.PjrtDevice;
import com.qxotic.jota.runtime.xla.pjrt.PjrtLoadedExecutable;
import com.qxotic.jota.stablehlo.ir.Program;
import com.qxotic.jota.stablehlo.text.MlirPrinter;
import com.qxotic.jota.stablehlo.tir.TirGraphKey;
import com.qxotic.jota.stablehlo.tir.TirToStableHlo;
import com.qxotic.jota.stablehlo.verify.Diagnostic;
import com.qxotic.jota.stablehlo.verify.Verifier;
import com.qxotic.jota.tensor.Tensor;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Executes TIR graphs on one PJRT device: export to StableHLO, compile (cached by the hash of the
 * encoded program), copy the inputs to the device, dispatch the execution without waiting for it,
 * and keep the result on the device until the host reads it (see {@link XlaMemory}).
 */
final class XlaComputeEngine implements ComputeEngine {

    private final XlaBackend backend;
    private final XlaMemoryDomain memoryDomain;
    private final PjrtDevice pjrtDevice;
    private final byte[] compileOptions;
    private final Map<String, PjrtLoadedExecutable> executables;

    /** Graph → program key: a hit skips the StableHLO export and encoding (same lock). */
    private final Map<TirGraphKey, String> graphKeys;

    /** Inputs derived on the device from a mirror (reshape, part, strided view), for tests. */
    static final java.util.concurrent.atomic.AtomicLong DEVICE_VIEWS =
            new java.util.concurrent.atomic.AtomicLong();

    /** Number of exported programs checked by the verifier ({@code jota.xla.verify}). */
    static final java.util.concurrent.atomic.AtomicLong VERIFIED =
            new java.util.concurrent.atomic.AtomicLong();

    /** Number of StableHLO exports (graph-key misses), for tests and diagnostics. */
    static final java.util.concurrent.atomic.AtomicLong EXPORTS =
            new java.util.concurrent.atomic.AtomicLong();

    XlaComputeEngine(XlaBackend backend, XlaMemoryDomain memoryDomain, PjrtDevice pjrtDevice) {
        this.backend = Objects.requireNonNull(backend, "backend");
        this.memoryDomain = Objects.requireNonNull(memoryDomain, "memoryDomain");
        this.pjrtDevice = Objects.requireNonNull(pjrtDevice, "pjrtDevice");
        this.compileOptions = CompileOptions.singleDevice(pjrtDevice.id());
        int capacity = backend.cacheSize();
        this.graphKeys =
                new LinkedHashMap<>(16, 0.75f, true) {
                    @Override
                    protected boolean removeEldestEntry(Map.Entry<TirGraphKey, String> eldest) {
                        return size() > 4 * capacity;
                    }
                };
        this.executables =
                new LinkedHashMap<>(16, 0.75f, true) {
                    @Override
                    protected boolean removeEldestEntry(
                            Map.Entry<String, PjrtLoadedExecutable> eldest) {
                        if (size() > capacity) {
                            eldest.getValue().close();
                            return true;
                        }
                        return false;
                    }
                };
    }

    @Override
    public Device device() {
        return memoryDomain.device();
    }

    @Override
    public boolean supportsParallelPrecompile() {
        return true;
    }

    @Override
    public void precompile(TIRGraph graph) {
        executable(graph).release();
    }

    @Override
    public MemoryView<?> execute(TIRGraph graph, List<Tensor> inputs) {
        if (graph.inputs().size() != inputs.size()) {
            throw new IllegalArgumentException(
                    "Expected " + graph.inputs().size() + " inputs but got " + inputs.size());
        }
        TIRNode output = graph.outputs().getFirst();
        XlaDataTypes.of(output.dataType());
        PjrtLoadedExecutable exe = executable(graph);

        List<PjrtBuffer> arguments = new ArrayList<>(inputs.size());
        List<PjrtBuffer> owned = new ArrayList<>(inputs.size());
        List<PjrtBuffer> results = new ArrayList<>();
        XlaMemory.LOCK.lock();
        try {
            for (int i = 0; i < inputs.size(); i++) {
                arguments.add(argument(graph.inputs().get(i), inputs.get(i), owned));
            }
            results.addAll(run(exe, arguments));
            PjrtBuffer result = results.removeFirst();
            return keepOnDevice(result, output.dataType(), output.shape());
        } finally {
            XlaMemory.LOCK.unlock();
            exe.release();
            owned.forEach(PjrtBuffer::close);
            results.forEach(PjrtBuffer::close);
        }
    }

    /**
     * Dispatches {@code exe} without waiting (or waits with {@link XlaConfig#SYNC}). Nothing here
     * needs the execution to be complete: its outputs are kept on the device, and every host read
     * of one waits for it (the download awaits the buffer's definition); the argument buffers and
     * the executable may be released at once, PJRT keeps them until the execution completes.
     */
    private List<PjrtBuffer> run(PjrtLoadedExecutable exe, List<PjrtBuffer> arguments) {
        return backend.sync() ? exe.execute(arguments) : exe.dispatch(arguments);
    }

    // ------------------------------------------------------------- compilation

    /**
     * The executable for {@code graph}, retained: the caller must {@link
     * PjrtLoadedExecutable#release() release} it. Retaining happens under the cache lock, where
     * eviction closes executables, so a cache eviction by another thread never destroys an
     * executable while it runs.
     */
    private PjrtLoadedExecutable executable(TIRGraph graph) {
        TirGraphKey graphKey = TirGraphKey.of(graph);
        synchronized (executables) {
            String known = graphKeys.get(graphKey);
            PjrtLoadedExecutable exe = known == null ? null : executables.get(known);
            if (exe != null) {
                return retained(exe);
            }
        }
        EXPORTS.incrementAndGet();
        Program program = TirToStableHlo.export(graph);
        if (backend.verify()) {
            verify(graph, program);
        }
        byte[] code = XlaPrograms.encode(program, backend.format(), backend.target());
        String key = backend.format() + "-" + sha256(code);
        synchronized (executables) {
            PjrtLoadedExecutable exe = executables.get(key);
            if (exe != null) {
                graphKeys.put(graphKey, key);
                return retained(exe);
            }
        }
        backend.dumpDir().ifPresent(dir -> dump(dir, key, program, code));
        PjrtLoadedExecutable loaded =
                loadOrCompile(XlaExecutableStore.deviceKey(key, pjrtDevice), code);
        synchronized (executables) {
            graphKeys.put(graphKey, key);
            PjrtLoadedExecutable raced = executables.putIfAbsent(key, loaded);
            if (raced != null) {
                loaded.close();
                return retained(raced);
            }
            return retained(loaded);
        }
    }

    /** Cached executables are never closed while in the cache, so the retain cannot fail. */
    private static PjrtLoadedExecutable retained(PjrtLoadedExecutable exe) {
        if (!exe.retain()) {
            throw new IllegalStateException("closed executable found in the cache");
        }
        return exe;
    }

    /** From the disk cache when it has a loadable entry, otherwise compiled (and stored). */
    private PjrtLoadedExecutable loadOrCompile(String diskKey, byte[] code) {
        XlaExecutableStore store = backend.store();
        var serialized = store.load(diskKey);
        if (serialized.isPresent()) {
            try {
                return backend.client().deserialize(serialized.get(), compileOptions);
            } catch (RuntimeException e) {
                store.delete(diskKey);
            }
        }
        PjrtLoadedExecutable compiled =
                backend.client().compile(code, XlaPrograms.PJRT_FORMAT, compileOptions);
        if (store.isEnabled()) {
            try {
                store.store(diskKey, compiled.serialize());
            } catch (RuntimeException e) {
                store.disable("the plugin cannot serialize executables", e);
            }
        }
        return compiled;
    }

    /** Fails when the exported program violates a StableHLO constraint (an export bug). */
    static void verify(Object graph, Program program) {
        VERIFIED.incrementAndGet();
        List<Diagnostic> diagnostics = Verifier.verify(program);
        if (!diagnostics.isEmpty()) {
            StringBuilder message =
                    new StringBuilder("invalid StableHLO exported from TIR graph ")
                            .append(graph)
                            .append(':');
            diagnostics.forEach(d -> message.append("\n  ").append(d));
            message.append("\n").append(MlirPrinter.print(program));
            throw new IllegalStateException(message.toString());
        }
    }

    private static void dump(Path dir, String key, Program program, byte[] code) {
        try {
            Files.createDirectories(dir);
            Files.writeString(dir.resolve(key + ".mlir"), MlirPrinter.print(program));
            Files.write(dir.resolve(key + ".bin"), code);
        } catch (IOException e) {
            throw new UncheckedIOException("Cannot dump XLA program to " + dir, e);
        }
    }

    private static String sha256(byte[] bytes) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }

    // ---------------------------------------------------------------- transfers

    /**
     * The device buffer for one graph input: the device mirror of an {@code xla} memory the view
     * covers exactly, else a fresh upload (added to {@code owned}, closed after the execution); a
     * scalar input becomes a 0-d array.
     */
    private PjrtBuffer argument(TIRNode input, Tensor tensor, List<PjrtBuffer> owned) {
        MemoryView<?> view = tensor.materialize();
        DataType dt = input.dataType();
        if (view.dataType() != dt) {
            throw new IllegalArgumentException(
                    "input " + input + " expects " + dt + " but got " + view.dataType());
        }
        long[] dims =
                input instanceof ScalarInput ? new long[0] : input.shape().flattenModes().toArray();
        PjrtBuffer mirror = mirrorOf(view, dims);
        if (mirror != null) {
            XlaMemory.REUSES.incrementAndGet();
            return mirror;
        }
        PjrtBuffer derived = viewOfMirror(view, dims);
        if (derived != null) {
            owned.add(derived);
            DEVICE_VIEWS.incrementAndGet();
            return derived;
        }
        PjrtBuffer strided = stridedUpload(view, dims);
        if (strided != null) {
            owned.add(strided);
            XlaMemory.UPLOADS.incrementAndGet();
            STRIDED_UPLOADS.incrementAndGet();
            return strided;
        }
        MemorySegment host = hostRowMajor(view);
        if (input instanceof ScalarInput) {
            host = host.asSlice(0, dt.byteSize());
        }
        PjrtBuffer uploaded =
                backend.client().bufferFromHost(host, XlaDataTypes.of(dt), dims, pjrtDevice);
        XlaMemory.UPLOADS.incrementAndGet();
        if (coversWholeMemory(view) && view.memory() instanceof XlaMemory xla) {
            // later executions reading this memory reuse the upload (see mirrorOf)
            xla.adoptUpload(uploaded, dims, pjrtDevice.id());
        } else {
            owned.add(uploaded);
        }
        return uploaded;
    }

    /** Uploads that passed the host view's strides to the plugin (for tests). */
    static final AtomicLong STRIDED_UPLOADS = new AtomicLong();

    /**
     * A strided host view uploaded as is, with {@code byte_strides}: the plugin makes it dense
     * while copying, instead of a row-major copy on the host first and then the upload. Null when
     * the view is row-major contiguous (the plain upload), its memory is not native host memory, a
     * stride is zero (a broadcast: uploading the small source and broadcasting on the device would
     * be the better fix) or negative, or its dims differ from the input's.
     */
    private PjrtBuffer stridedUpload(MemoryView<?> view, long[] dims) {
        if (view.isRowMajorContiguous() || dims.length == 0) {
            return null;
        }
        long[] viewDims = view.shape().flattenModes().toArray();
        long[] strides = view.stride().toArray();
        if (!Arrays.equals(viewDims, dims) || strides.length != dims.length) {
            return null;
        }
        long elementBytes = view.dataType().byteSize();
        long[] byteStrides = new long[dims.length];
        long last = 0; // byte offset of the last element, from the first
        for (int k = 0; k < dims.length; k++) {
            if (strides[k] <= 0 || dims[k] == 0) {
                return null;
            }
            byteStrides[k] = strides[k] * elementBytes;
            last += (dims[k] - 1) * byteStrides[k];
        }
        MemorySegment base;
        if (view.memory() instanceof XlaMemory xla) {
            base = xla.hostForRead(); // read only: an XLA memory keeps its device mirror
        } else if (view.memory().base() instanceof MemorySegment segment && segment.isNative()) {
            base = segment;
        } else {
            return null;
        }
        long end = view.byteOffset() + last + elementBytes;
        if (view.byteOffset() < 0 || end > base.byteSize()) {
            return null;
        }
        MemorySegment data = base.asSlice(view.byteOffset(), last + elementBytes);
        return backend.client()
                .bufferFromHost(
                        data, XlaDataTypes.of(view.dataType()), dims, byteStrides, pjrtDevice);
    }

    /** The device mirror holding exactly the view's elements as {@code dims}, or null. */
    private PjrtBuffer mirrorOf(MemoryView<?> view, long[] dims) {
        if (!coversWholeMemory(view) || !(view.memory() instanceof XlaMemory memory)) {
            return null;
        }
        return memory.deviceBuffer(dims, pjrtDevice.id());
    }

    /** True when the view is its whole memory, row-major from offset 0. */
    private static boolean coversWholeMemory(MemoryView<?> view) {
        return view.byteOffset() == 0
                && view.isRowMajorContiguous()
                && view.dataType().byteSizeFor(view.shape().size()) == view.memory().byteSize();
    }

    /**
     * The view's elements computed on the device from the mirror of its memory, by a small cached
     * program instead of a download and an upload: a reshape, or flatten + slice + reshape, when
     * the view is a row-major contiguous range of the memory (the whole memory with other dims, one
     * row); otherwise a gather of the flat memory at {@code first + sum(i_k * stride_k)} (strided
     * views: transposes, stepped slices, broadcasts, overlapping windows). Null when the memory has
     * no device mirror or the view does not fit in it. The result is owned by the caller.
     */
    private PjrtBuffer viewOfMirror(MemoryView<?> view, long[] dims) {
        if (!(view.memory() instanceof XlaMemory memory)) {
            return null;
        }
        DataType dt = view.dataType();
        long elementBytes = dt.byteSize();
        long count = view.shape().size();
        if (elementBytes <= 0 || count == 0 || view.byteOffset() % elementBytes != 0) {
            return null;
        }
        long[] mirrorDims = memory.mirrorDims(pjrtDevice.id());
        if (mirrorDims == null) {
            return null;
        }
        long total = 1;
        for (long d : mirrorDims) {
            total = Math.multiplyExact(total, d);
        }
        long first = view.byteOffset() / elementBytes;
        long[] viewDims = view.shape().flattenModes().toArray();
        long[] strides = view.stride().toArray();
        if (!view.isRowMajorContiguous() && !withinMirror(first, viewDims, strides, total)) {
            return null;
        }
        if (view.isRowMajorContiguous() && first + count > total) {
            return null;
        }
        TIRNode input = new TensorInput(0, dt, Layout.rowMajor(shapeOf(mirrorDims)));
        TIRNode x = input;
        if (view.isRowMajorContiguous()) {
            if (first != 0 || count != total) {
                x = new ViewTransform(x, new ViewOperation.Reshape(Shape.flat(total)));
                x = new ViewTransform(x, new ViewOperation.Slice(0, first, first + count, 1));
            }
        } else {
            x = new ViewTransform(x, new ViewOperation.Reshape(Shape.flat(total)));
            x =
                    new GatherOp(
                            x,
                            stridedIndices(first, viewDims, strides, total),
                            0,
                            Shape.flat(viewDims));
        }
        x = new ViewTransform(x, new ViewOperation.Reshape(shapeOf(dims)));
        PjrtBuffer source = memory.deviceBuffer(mirrorDims, pjrtDevice.id());
        PjrtLoadedExecutable exe = executable(new TIRGraph(input, x));
        List<PjrtBuffer> results;
        try {
            results = new ArrayList<>(run(exe, List.of(source)));
        } finally {
            exe.release();
        }
        PjrtBuffer result = results.removeFirst();
        results.forEach(PjrtBuffer::close);
        return result;
    }

    /** True when every element {@code first + sum(i_k * strides[k])} lies in {@code [0, total)}. */
    private static boolean withinMirror(long first, long[] dims, long[] strides, long total) {
        if (dims.length != strides.length) {
            return false;
        }
        long min = first;
        long max = first;
        for (int k = 0; k < dims.length; k++) {
            long reach = Math.multiplyExact(dims[k] - 1, strides[k]);
            if (reach < 0) {
                min += reach;
            } else {
                max += reach;
            }
        }
        return min >= 0 && max < total;
    }

    /**
     * The flat element index of every view element, {@code first + sum(iota_k * strides[k])}, as a
     * TIR expression of {@code dims} (i32 when the mirror allows it, i64 otherwise).
     */
    private static TIRNode stridedIndices(long first, long[] dims, long[] strides, long total) {
        DataType it = total <= Integer.MAX_VALUE ? DataType.I32 : DataType.I64;
        TIRNode index = ScalarConstant.broadcast(first, it, Shape.flat(dims));
        for (int k = 0; k < dims.length; k++) {
            if (dims[k] == 1 || strides[k] == 0) {
                continue;
            }
            long[] axisDims = new long[dims.length];
            java.util.Arrays.fill(axisDims, 1);
            axisDims[k] = dims[k];
            TIRNode iota =
                    new ViewTransform(
                            IotaConstant.of(dims[k], it),
                            new ViewOperation.Reshape(Shape.flat(axisDims)));
            if (strides[k] != 1) {
                iota =
                        new BinaryOp(
                                BinaryOperator.MULTIPLY, iota, ScalarConstant.of(strides[k], it));
            }
            index = new BinaryOp(BinaryOperator.ADD, index, iota);
        }
        return index;
    }

    private static Shape shapeOf(long[] dims) {
        return dims.length == 0 ? Shape.scalar() : Shape.flat(dims);
    }

    /**
     * The view's elements as a dense row-major host segment: the view's own memory when it is
     * already host-addressable and row-major contiguous, otherwise a copy into this domain.
     */
    private MemorySegment hostRowMajor(MemoryView<?> view) {
        long bytes = view.dataType().byteSizeFor(view.shape().size());
        if (view.isRowMajorContiguous()) {
            if (view.memory() instanceof XlaMemory xla) {
                // read only: an XLA memory keeps its device mirror
                return xla.hostForRead().asSlice(view.byteOffset(), bytes);
            }
            if (view.memory().base() instanceof MemorySegment segment) {
                return segment.asSlice(view.byteOffset(), bytes);
            }
        }
        Memory<MemorySegment> memory =
                memoryDomain.memoryAllocator().allocateMemory(Math.max(bytes, 1));
        MemoryView<MemorySegment> dst =
                MemoryView.of(memory, 0, view.dataType(), Layout.rowMajor(view.shape()));
        copy(view, dst);
        return memory.base().asSlice(0, bytes);
    }

    @SuppressWarnings("unchecked")
    private void copy(MemoryView<?> src, MemoryView<MemorySegment> dst) {
        MemoryDomain<Object> srcDomain =
                (MemoryDomain<Object>) Environment.runtimeFor(src.memory().device()).memoryDomain();
        MemoryDomain.copy(srcDomain, (MemoryView<Object>) src, memoryDomain, dst);
    }

    /**
     * A new row-major view of this device's memory whose contents are {@code buffer}: the elements
     * stay on the device until something reads the host memory. Takes ownership of the buffer.
     */
    private MemoryView<MemorySegment> keepOnDevice(PjrtBuffer buffer, DataType dt, Shape shape) {
        if (buffer.type() != XlaDataTypes.of(dt)) {
            buffer.close();
            throw new IllegalStateException(
                    "XLA returned " + buffer.type() + " where " + dt + " was expected");
        }
        long bytes = dt.byteSizeFor(shape.size());
        XlaMemory memory =
                (XlaMemory) memoryDomain.memoryAllocator().allocateMemory(Math.max(bytes, 1));
        if (bytes > 0) {
            memory.setDeviceContents(buffer, buffer.dimensions(), pjrtDevice.id());
        } else {
            buffer.close();
        }
        return MemoryView.of(memory, 0, dt, Layout.rowMajor(shape));
    }
}
