package com.qxotic.jinfer.stablehlo.runtime;

import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static java.lang.foreign.ValueLayout.JAVA_SHORT_UNALIGNED;

import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.kernels.Raw;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Shape;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.stablehlo.type.ElementType;
import com.qxotic.jota.stablehlo.type.FloatType;
import com.qxotic.jota.stablehlo.type.IntegerType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * GGUF tensors as the weights of an exported program (plan §4):
 *
 * <ul>
 *   <li>a slot of element type {@code i8} ({@code RAW} mode, {@link Quant#storage}) receives the
 *       tensor's GGUF block bytes unchanged;
 *   <li>a float slot ({@code F32 / BF16 / F16} mode) receives the tensor dequantized on the host
 *       with {@code Convert.gatherToF32} (any type jinfer reads, rows in parallel, bit-identical to
 *       what the Java kernels see), then encoded in the slot's element type.
 * </ul>
 */
public final class GgufWeights {

    private GgufWeights() {}

    /** The tied {@code output.weight} → {@code token_embd.weight} fallback of most checkpoints. */
    public static final Map<String, String> TIED_OUTPUT =
            Map.of("output.weight", "token_embd.weight");

    /**
     * Weights by slot name from {@code tensors}; a slot missing from {@code tensors} is looked up
     * again under {@code fallbacks.get(name)}.
     */
    public static HloRunner.WeightSource of(
            Map<String, MemoryView<MemorySegment>> tensors, Map<String, String> fallbacks) {
        return (slot, arena) -> load(tensor(tensors, fallbacks, slot.name()), slot, arena);
    }

    /**
     * The {@code RAW} formats for an exporter ({@code Options.withFormats}): every tensor whose
     * GGUF type is one of {@code keep} (e.g. the block formats) and that a slot reads as a matrix
     * (rank ≥ 2); fallback names take their target's format.
     */
    public static Map<String, Quant.Format> formats(
            Map<String, MemoryView<MemorySegment>> tensors,
            Map<String, String> fallbacks,
            Set<Quant.Format> keep) {
        Map<String, Quant.Format> out = new LinkedHashMap<>();
        tensors.forEach(
                (name, v) ->
                        Quant.Format.of(v.dataType())
                                .filter(keep::contains)
                                .filter(f -> v.shape().rank() >= 2 || !f.isBlock())
                                .ifPresent(f -> out.put(name, f)));
        fallbacks.forEach(
                (name, target) -> {
                    if (!tensors.containsKey(name) && out.containsKey(target)) {
                        out.put(name, out.get(target));
                    }
                });
        return out;
    }

    private static MemoryView<MemorySegment> tensor(
            Map<String, MemoryView<MemorySegment>> tensors,
            Map<String, String> fallbacks,
            String name) {
        MemoryView<MemorySegment> v = tensors.get(name);
        if (v == null && fallbacks.containsKey(name)) {
            v = tensors.get(fallbacks.get(name));
        }
        if (v == null) {
            throw new IllegalArgumentException("no tensor for " + name);
        }
        return v;
    }

    static MemorySegment load(MemoryView<MemorySegment> v, Slot slot, Arena arena) {
        if (slot.type().elementType().equals(IntegerType.I8)) {
            return raw(v, slot);
        }
        return dequantize(v, slot, arena);
    }

    /** The GGUF bytes of {@code v} (no copy). */
    static MemorySegment raw(MemoryView<MemorySegment> v, Slot slot) {
        long bytes = v.shape().size() * v.dataType().byteSize();
        if (bytes != slot.type().numElements()) {
            throw new IllegalArgumentException(
                    slot.name()
                            + ": "
                            + bytes
                            + " bytes of "
                            + v.dataType()
                            + " for "
                            + slot.type().mlir());
        }
        Raw r = Raw.of(v, v.dataType(), slot.name());
        return r.vseg().asSlice(r.vbase(), bytes);
    }

    static MemorySegment dequantize(MemoryView<MemorySegment> v, Slot slot, Arena arena) {
        long n = slot.type().numElements();
        // a block-quantized view's shape counts blocks along the last axis
        long elements = v.shape().size() * Math.max(1, v.dataType().elementsPerBlock());
        if (elements != n) {
            throw new IllegalArgumentException(
                    slot.name() + ": " + v.shape() + " for " + slot.type().mlir());
        }
        long[] dims = slot.type().dims();
        int rowLen = dims.length == 0 ? 1 : Math.toIntExact(dims[dims.length - 1]);
        int rows = Math.toIntExact(n / rowLen);
        MemorySegment f32 = arena.allocate(Math.max(4, 4 * n), 64).asSlice(0, 4 * n);
        int[] index = new int[rows];
        for (int i = 0; i < rows; i++) {
            index[i] = i;
        }
        Convert.gatherToF32(
                v, index, 0, rows, Views.wrap(f32, DataType.FP32, Shape.flat(n)), 0, rowLen);
        ElementType t = slot.type().elementType();
        if (t.equals(FloatType.F32)) {
            return f32;
        }
        MemorySegment out = arena.allocate(Math.max(2, 2 * n), 64).asSlice(0, 2 * n);
        boolean half = t.equals(FloatType.F16);
        if (!half && !t.equals(FloatType.BF16)) {
            throw new UnsupportedOperationException("weights as " + t.mlir());
        }
        for (long i = 0; i < n; i++) {
            float f = f32.getAtIndex(JAVA_FLOAT_UNALIGNED, i);
            out.setAtIndex(
                    JAVA_SHORT_UNALIGNED, i, half ? Float.floatToFloat16(f) : HostData.toBf16(f));
        }
        return out;
    }
}
