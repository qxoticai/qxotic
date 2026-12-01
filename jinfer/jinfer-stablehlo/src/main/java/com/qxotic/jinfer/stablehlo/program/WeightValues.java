package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jinfer.stablehlo.build.HloBuilder;
import com.qxotic.jinfer.stablehlo.nn.Linear;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jota.stablehlo.ir.Value;
import java.util.HashMap;
import java.util.Map;
import java.util.function.Function;

/**
 * The weights of one entry function: argument values by slot name, each in its storage format
 * ({@link Quant.Format}), dequantized to f32 once, at its first use ({@link #get}). {@link #rows}
 * gathers rows of a stored table before dequantizing them (an embedding reads {@code T} rows, not
 * the whole table).
 */
public final class WeightValues {

    private final HloBuilder b;
    private final Map<String, Value> stored;
    private final Function<String, Quant.Format> format;
    private final Map<String, Value> dense = new HashMap<>();

    public WeightValues(
            HloBuilder b, Map<String, Value> stored, Function<String, Quant.Format> format) {
        this.b = b;
        this.stored = stored;
        this.format = format;
    }

    /** Weight {@code name} as f32 of its logical dims. */
    public Value get(String name) {
        Value v = dense.get(name);
        if (v == null) {
            v = Quant.dequant(b, format.apply(name), stored(name));
            dense.put(name, v);
        }
        return v;
    }

    /**
     * {@code x · Wᵀ} for weight {@code name}: a {@code dot_general} on the dequantized weight.
     * (Measured on XLA CPU, {@code QuantXlaBench}: contracting the block form directly, {@link
     * Linear#applyBlocks}, or a fused multiply + reduce are both slower.)
     */
    public Value linear(String name, Value x) {
        return Linear.apply(b, x, get(name));
    }

    /** Rows {@code indices} of table {@code name}, as f32. */
    public Value rows(String name, Value indices) {
        return Quant.dequant(b, format.apply(name), b.take(stored(name), indices));
    }

    private Value stored(String name) {
        Value v = stored.get(name);
        if (v == null) {
            throw new IllegalArgumentException("no weight " + name);
        }
        return v;
    }
}
