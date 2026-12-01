package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jota.stablehlo.type.TensorType;
import java.util.List;

/**
 * What a runtime needs to call an exported model, besides the program: the weight arguments (in
 * order, named after their GGUF tensors), the state arguments (in order; returned updated in the
 * same order after the logits), and the entry functions.
 *
 * <p>Entry functions have the signature {@code (weights..., state..., tokens: tensor<Txi32>, pos:
 * tensor<i32>[, count: tensor<i32>]) -> (logits: tensor<1xVxf32>, state'...)}: they read tokens at
 * positions {@code pos ..} and return the logits of the last one read. Without {@code count} all
 * {@code T} rows are read; a {@link EntryPoint#padded() padded} entry reads only the first {@code
 * count} rows ({@code 1 ≤ count ≤ T}), the others are padding: they change no state and their token
 * ids only need to be valid. Callers keep {@code pos + T ≤ contextCapacity}, also when padded.
 */
public record ProgramManifest(
        String architecture,
        int contextCapacity,
        List<Slot> weights,
        List<Slot> state,
        List<EntryPoint> entryPoints) {

    public ProgramManifest {
        weights = List.copyOf(weights);
        state = List.copyOf(state);
        entryPoints = List.copyOf(entryPoints);
    }

    /** One argument: its name and type. */
    public record Slot(String name, TensorType type) {}

    /**
     * An entry function reading {@code rows} tokens per call, or up to {@code rows} when {@code
     * padded} (it then takes the {@code count} argument).
     */
    public record EntryPoint(String function, int rows, boolean padded) {}
}
