package com.qxotic.jinfer.kernels;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.GGUFFormatException;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Views;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Layout;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.Memories;
import com.qxotic.jota.memory.Memory;
import com.qxotic.jota.memory.MemoryView;
import java.io.BufferedInputStream;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;

/**
 * Shared GGUF loading support: parses metadata, memory-maps tensor data read-only, and exposes each
 * tensor as a {@code MemoryView<MemorySegment>}. Unsupported data types fail during loading.
 *
 * <p><b>A confined arena is refused at load, even with one worker thread.</b> Even one worker may
 * execute on a custom pool's thread or native pthread other than the arena's owner, and raw-address
 * kernels bypass JDK confinement checks. See {@link Arenas}.
 */
public final class ModelLoader {

    private ModelLoader() {}

    /**
     * The model's metadata: the header of {@code path}, or of the first part when {@code path} is
     * any part of a split.
     */
    public static GGUF readModelHeader(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        Path first = GGUF.splitPaths(path).getFirst();
        try (FileChannel channel = FileChannel.open(first, StandardOpenOption.READ)) {
            return readGguf(channel, first.toString());
        }
    }

    /**
     * Parses the GGUF metadata (com.qxotic:gguf) from the channel, leaving its position past the
     * header.
     */
    public static GGUF readGguf(FileChannel fileChannel, String modelLabel) throws IOException {
        try (var ignored = Timer.log("Parse " + modelLabel)) {
            fileChannel.position(0L);
            return GGUF.read(
                    Channels.newChannel(
                            new BufferedInputStream(
                                    Channels.newInputStream(fileChannel), 1 << 20)));
        }
    }

    /**
     * The one-line remedy for a JVM started without the incubating Vector API, which every kernel
     * needs: a library user otherwise meets a NoClassDefFoundError deep in the packer. Every loader
     * passes through here; a native image has the module compiled in.
     */
    public static void requireVectorApi() {
        if (System.getProperty("org.graalvm.nativeimage.imagecode") == null
                && ModuleLayer.boot().findModule("jdk.incubator.vector").isEmpty()) {
            throw new IllegalStateException(
                    "jinfer needs the Vector API: start the JVM with --add-modules"
                            + " jdk.incubator.vector (and --enable-native-access=ALL-UNNAMED)");
        }
    }

    /**
     * Memory-maps tensor data read-only into the caller's cross-thread-accessible arena. Confined
     * arenas are unsupported, even with one worker thread. {@code ofShared} permits deterministic
     * unmapping, {@code ofAuto} is GC-managed and {@code global} lasts for the process. The arena
     * must outlive every model and operation borrowing these weights: raw-address kernels bypass
     * the JDK's access checks.
     *
     * @throws IllegalArgumentException for a confined arena
     */
    public static Map<String, MemoryView<MemorySegment>> loadTensors(
            FileChannel fileChannel, GGUF gguf, Arena arena) throws IOException {
        // one part alone would load as a model missing most of its weights
        if (splitLong(gguf, "split.count") > 1)
            throw new IllegalArgumentException(
                    "a split GGUF's tensors are in "
                            + splitLong(gguf, "split.count")
                            + " files: load them with loadTensors(Path, GGUF, Arena)");
        return loadTensors(fileChannel, gguf.getTensorDataOffset(), gguf.getTensors(), arena);
    }

    /**
     * Memory-maps every tensor of the model {@code path} belongs to: the file's, or those of every
     * part when it is any part of a split. {@code gguf} is the model's header, as {@link
     * #readModelHeader(Path)} returns it, and is not read again.
     *
     * @throws IllegalArgumentException for a confined arena, or for the header of a later part
     */
    public static Map<String, MemoryView<MemorySegment>> loadTensors(
            Path path, GGUF gguf, Arena arena) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(gguf, "gguf");
        requireVectorApi();
        Arenas.requireCrossThread(arena);
        List<Path> partPaths = GGUF.splitPaths(path);
        int count = partPaths.size();
        int given = partPaths.indexOf(path);
        long statedCount = splitLong(gguf, "split.count");
        if (given > 0 && splitLong(gguf, "split.no") == given)
            throw new IllegalArgumentException(
                    "gguf is the header of "
                            + path.getFileName()
                            + ", not the model's: pass what readModelHeader(path) returns");
        if (count == 1 && statedCount > 1)
            throw new GGUFFormatException(
                    path
                            + " is part "
                            + (splitLong(gguf, "split.no") + 1)
                            + " of "
                            + statedCount
                            + " but its name does not say so: a split's files are named"
                            + " <name>-00001-of-0000N.gguf");
        List<GGUF> partGgufs = readSplitHeaders(path, partPaths, gguf);
        // a file alone that states no split has nothing to agree with
        if (count > 1 || statedCount == 1) validateSplit(partPaths, partGgufs);
        Map<String, MemoryView<MemorySegment>> tensors = new HashMap<>();
        for (int i = 0; i < count; i++) {
            Path partPath = partPaths.get(i);
            GGUF partGguf = partGgufs.get(i);
            try (FileChannel channel = FileChannel.open(partPath, StandardOpenOption.READ)) {
                requireComplete(partGguf, channel.size(), partPath.toString());
                tensors.putAll(
                        loadTensors(
                                channel,
                                partGguf.getTensorDataOffset(),
                                partGguf.getTensors(),
                                arena));
            }
        }
        return tensors;
    }

    private static List<GGUF> readSplitHeaders(Path path, List<Path> partPaths, GGUF firstGguf)
            throws IOException {
        int count = partPaths.size();
        List<GGUF> partGgufs = new ArrayList<>(count);
        for (int i = 0; i < count; i++) {
            Path partPath = partPaths.get(i);
            if (count > 1 && !Files.exists(partPath))
                throw new NoSuchFileException(
                        partPath.toString(),
                        null,
                        "a part of " + path.getFileName() + "'s split is missing");
            partGgufs.add(i == 0 ? firstGguf : GGUF.read(partPath));
        }
        return partGgufs;
    }

    private static void validateSplit(List<Path> partPaths, List<GGUF> partGgufs)
            throws GGUFFormatException {
        int count = partPaths.size();
        Set<String> seen = new HashSet<>();
        for (int i = 0; i < count; i++) {
            Path partPath = partPaths.get(i);
            GGUF partGguf = partGgufs.get(i);
            if (splitLong(partGguf, "split.no") != i || splitLong(partGguf, "split.count") != count)
                throw new GGUFFormatException(
                        partPath
                                + " says it is part "
                                + (splitLong(partGguf, "split.no") + 1)
                                + " of "
                                + splitLong(partGguf, "split.count"));
            for (TensorEntry tensor : partGguf.getTensors())
                if (!seen.add(tensor.name()))
                    throw new GGUFFormatException(
                            partPath
                                    + " holds tensor "
                                    + tensor.name()
                                    + ", as an earlier part does");
        }
        long stated = splitLong(partGgufs.getFirst(), "split.tensors.count");
        if (stated != seen.size())
            throw new GGUFFormatException(
                    partPaths.getFirst()
                            + " states "
                            + stated
                            + " tensors, its "
                            + count
                            + " parts hold "
                            + seen.size());
    }

    private static long splitLong(GGUF gguf, String key) {
        Object value = gguf.getValueOrDefault(Object.class, key, null);
        if (value instanceof Short s) return Short.toUnsignedLong(s);
        if (value instanceof Byte b) return Byte.toUnsignedLong(b);
        return value instanceof Number n ? n.longValue() : 0;
    }

    /**
     * Maps the tensors described by {@code tensors}, whose data starts at {@code tensorDataOffset}
     * in the channel. The mappings remain valid for the lifetime of {@code arena}, which must
     * support cross-thread access as in {@link #loadTensors(FileChannel, GGUF, Arena)}.
     */
    public static Map<String, MemoryView<MemorySegment>> loadTensors(
            FileChannel fileChannel,
            long tensorDataOffset,
            Collection<TensorEntry> tensors,
            Arena arena)
            throws IOException {
        requireVectorApi();
        Arenas.requireCrossThread(arena);
        if ((tensorDataOffset & (Float.BYTES - 1)) != 0)
            throw new IllegalArgumentException(
                    "GGUF tensor data offset must be 4-byte aligned, got " + tensorDataOffset);
        long fileSize = fileChannel.size();
        if (tensorDataOffset < 0 || tensorDataOffset > fileSize)
            throw new IllegalArgumentException(
                    "GGUF tensor data offset "
                            + tensorDataOffset
                            + " is outside a "
                            + fileSize
                            + "-byte file");
        long available = fileSize - tensorDataOffset;
        long required = requiredTensorBytes(tensors, available, "GGUF");
        MemorySegment tensorData =
                fileChannel.map(FileChannel.MapMode.READ_ONLY, tensorDataOffset, required, arena);
        // ONE jota Memory over the whole mapping; each tensor is a byte-offset view into it
        // (replaces FloatTensor.create over per-tensor asSlice segments).
        Memory<MemorySegment> memory = Memories.of(tensorData);
        Map<String, MemoryView<MemorySegment>> tensorViews = HashMap.newHashMap(tensors.size());
        for (TensorEntry tensor : tensors) {
            DataType dtype =
                    GGMLDataTypes.toDataType(
                            tensor.ggmlType()); // scope guard: throws on unsupported
            // GGUF dims are FASTEST-first (shape[0] is the contiguous dim); a jota row-major
            // layout wants slowest-first, so reverse, then let the block dtype fold the last
            // (contiguous) dim into blocks (physicalShape).
            long[] ggufShape = tensor.shape();
            long[] dims = new long[ggufShape.length];
            for (int i = 0; i < ggufShape.length; i++) {
                dims[i] = ggufShape[ggufShape.length - 1 - i];
            }
            Shape physical = dtype.physicalShape(Shape.flat(dims));
            long elements = Shape.flat(dims).size();
            if (dtype.byteSizeFor(physical) != tensor.ggmlType().byteSizeFor(elements))
                throw new IllegalStateException(
                        tensor.name()
                                + ": "
                                + dtype
                                + " view is "
                                + dtype.byteSizeFor(physical)
                                + " bytes, the GGUF tensor "
                                + tensor.ggmlType().byteSizeFor(elements));
            tensorViews.put(
                    tensor.name(),
                    MemoryView.of(memory, tensor.offset(), dtype, Layout.rowMajor(physical)));
        }
        // Load-time weight packing (jam's in-memory layouts; opt-in with -Djinfer.pack=true):
        // packed tensors move into a page-aligned slab in the SAME arena and their canonical mmap
        // pages are dropped - one copy total, shared as-is with Metal via unified memory.
        Map<String, MemoryView<MemorySegment>> views = JamPack.apply(tensorViews, arena);
        // one jam share per tensor: a GPU maps each once, and a discrete one can fill its memory
        // tensor by tensor
        for (MemoryView<MemorySegment> view : views.values()) MatMul.shareWeight(view);
        return views;
    }

    /** Rejects a parsed GGUF whose declared tensors do not fit within {@code byteSize}. */
    public static void requireComplete(GGUF gguf, long byteSize, String source) {
        long dataOffset = gguf.getTensorDataOffset();
        if (byteSize < 0 || dataOffset < 0 || dataOffset > byteSize)
            throw new IllegalArgumentException(
                    source
                            + " is truncated: tensor data starts at "
                            + dataOffset
                            + " of "
                            + byteSize);
        requiredTensorBytes(gguf.getTensors(), byteSize - dataOffset, source);
    }

    private static long requiredTensorBytes(
            Collection<TensorEntry> tensors, long available, String source) {
        long required = 0;
        for (TensorEntry tensor : tensors) {
            if (tensor.offset() < 0)
                throw new IllegalArgumentException(
                        source + " tensor " + tensor.name() + " has a negative offset");
            long end =
                    checkedAdd(
                            tensor.offset(),
                            tensor.ggmlType().byteSizeFor(Shape.flat(tensor.shape()).size()),
                            "tensor " + tensor.name() + " end");
            if (end > available) {
                throw new IllegalArgumentException(
                        source
                                + " is truncated, or holds metadata only: tensor "
                                + tensor.name()
                                + " needs bytes up to "
                                + end
                                + " of the tensor data, the file has "
                                + Math.max(available, 0)
                                + ". Re-download it, or convert the model again.");
            }
            required = Math.max(required, end);
        }
        return required;
    }

    private static long checkedAdd(long left, long right, String name) {
        try {
            return Math.addExact(left, right);
        } catch (ArithmeticException overflow) {
            throw new IllegalArgumentException("GGUF " + name + " overflows", overflow);
        }
    }

    /**
     * The optional "llama3" RoPE frequency-scaling factors ({@code rope_freqs.weight}), empty if
     * the model uses plain RoPE. These are per-frequency divisors (1.0 for high frequencies, up to
     * the long-context factor for low frequencies); see {@code RoPE.withFreqFactors}.
     */
    public static Optional<float[]> ropeFreqFactors(
            Map<String, MemoryView<MemorySegment>> tensorViews) {
        return findF32(tensorViews, "rope_freqs.weight")
                .map(
                        e ->
                                e.memory()
                                        .base()
                                        .asSlice(e.byteOffset(), e.logicalSize() * Float.BYTES)
                                        .toArray(ValueLayout.JAVA_FLOAT));
    }

    /** View by name; throws {@link IllegalArgumentException} if absent. */
    public static MemoryView<MemorySegment> require(
            Map<String, MemoryView<MemorySegment>> views, String name) {
        MemoryView<MemorySegment> view = views.get(name);
        if (view == null) throw new IllegalArgumentException("missing tensor: " + name);
        return view;
    }

    /** FP32 view by name (dtype checked AT LOAD), or throw if absent. */
    public static MemoryView<MemorySegment> requireF32(
            Map<String, MemoryView<MemorySegment>> views, String name) {
        MemoryView<MemorySegment> view = require(views, name);
        Views.requireDatatype(view, DataType.FP32, name);
        return view;
    }

    /** View by name if present - any dtype (it rides on the view; kernels check at entry). */
    public static Optional<MemoryView<MemorySegment>> find(
            Map<String, MemoryView<MemorySegment>> views, String name) {
        return Optional.ofNullable(views.get(name));
    }

    /** FP32 view by name if present; when present the dtype is checked AT LOAD. */
    public static Optional<MemoryView<MemorySegment>> findF32(
            Map<String, MemoryView<MemorySegment>> views, String name) {
        MemoryView<MemorySegment> view = views.get(name);
        if (view != null) Views.requireDatatype(view, DataType.FP32, name);
        return Optional.ofNullable(view);
    }

    /** First present view among alternate tensor names (GGUF converter naming drift). */
    public static Optional<MemoryView<MemorySegment>> findFirst(
            Map<String, MemoryView<MemorySegment>> views, String... names) {
        for (String name : names) {
            MemoryView<MemorySegment> view = views.get(name);
            if (view != null) return Optional.of(view);
        }
        return Optional.empty();
    }
}
