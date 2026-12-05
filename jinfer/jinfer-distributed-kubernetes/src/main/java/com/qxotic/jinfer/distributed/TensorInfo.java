package com.qxotic.jinfer.distributed;

import com.qxotic.format.gguf.GGMLType;
import com.qxotic.format.gguf.TensorEntry;
import com.qxotic.jota.DataType;
import com.qxotic.jota.memory.MemoryView;
import java.util.Arrays;
import java.util.Objects;

/**
 * What a rank knows about a weight before loading it: name, type, logical shape (slowest dimension
 * first) and size in bytes. Taken from the GGUF tensor table, or from a view already in memory.
 */
public record TensorInfo(String name, DataType dataType, long[] dims, long byteSize) {

    public TensorInfo {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(dataType, "dataType");
        dims = dims.clone();
        if (byteSize < 0) {
            throw new IllegalArgumentException(name + ": negative byte size");
        }
    }

    /** From a GGUF tensor entry (GGUF lists dimensions fastest first: they are reversed). */
    public static TensorInfo of(TensorEntry entry) {
        long[] gguf = entry.shape();
        long[] dims = new long[gguf.length];
        for (int i = 0; i < gguf.length; i++) {
            dims[i] = gguf[gguf.length - 1 - i];
        }
        return new TensorInfo(
                entry.name(),
                dataType(entry.ggmlType()),
                dims,
                entry.ggmlType().byteSizeFor(entry.totalNumberOfElements()));
    }

    /** The jota type of a GGUF storage type (the types jinfer's loader accepts). */
    static DataType dataType(GGMLType type) {
        return switch (type.name()) {
            case "F32" -> DataType.FP32;
            case "F16" -> DataType.FP16;
            case "BF16" -> DataType.BF16;
            case "Q4_0" -> DataType.Q4_0;
            case "Q4_1" -> DataType.Q4_1;
            case "Q5_0" -> DataType.Q5_0;
            case "Q5_1" -> DataType.Q5_1;
            case "Q8_0" -> DataType.Q8_0;
            case "Q4_K" -> DataType.Q4_K;
            case "Q5_K" -> DataType.Q5_K;
            case "Q6_K" -> DataType.Q6_K;
            case "MXFP4" -> DataType.MXFP4;
            case "NVFP4" -> DataType.NVFP4;
            case "Q1_0" -> DataType.Q1_0;
            case "Q2_0" -> DataType.Q2_0;
            case "PQ2_0" -> DataType.PQ2_0;
            case "PTQ1_0" -> DataType.PTQ1_0;
            case "TQ1_0" -> DataType.TQ1_0;
            case "TQ2_0" -> DataType.TQ2_0;
            default -> throw new UnsupportedOperationException("unsupported GGUF type " + type);
        };
    }

    /** From a view in memory (its logical shape; block types count whole blocks). */
    public static TensorInfo of(String name, MemoryView<?> view) {
        long[] dims = view.shape().toArray();
        return new TensorInfo(
                name, view.dataType(), dims, view.dataType().byteSizeFor(view.shape()));
    }

    @Override
    public long[] dims() {
        return dims.clone();
    }

    /** Number of logical elements. */
    public long elements() {
        long n = 1;
        for (long d : dims) {
            n = Math.multiplyExact(n, d);
        }
        return n;
    }

    @Override
    public boolean equals(Object o) {
        return o instanceof TensorInfo t
                && name.equals(t.name)
                && dataType.equals(t.dataType)
                && Arrays.equals(dims, t.dims)
                && byteSize == t.byteSize;
    }

    @Override
    public int hashCode() {
        return Objects.hash(name, dataType, Arrays.hashCode(dims), byteSize);
    }

    @Override
    public String toString() {
        return name + dataType + Arrays.toString(dims);
    }
}
