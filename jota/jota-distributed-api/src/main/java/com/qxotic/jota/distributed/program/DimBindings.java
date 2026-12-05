package com.qxotic.jota.distributed.program;

/**
 * Values of the run-time dimensions for one micro-batch.
 *
 * @param tokens rows ingested by this micro-batch
 * @param outputs rows that must come out of the last layer
 * @param startPos position of the first row in its sequence
 * @param contextCapacity rows of the per-sequence state (KV cache)
 */
public record DimBindings(long tokens, long outputs, long startPos, long contextCapacity) {

    public DimBindings {
        if (tokens < 0 || outputs < 0 || startPos < 0 || contextCapacity < 0) {
            throw new IllegalArgumentException("dimensions must be >= 0");
        }
        if (outputs > tokens) {
            throw new IllegalArgumentException("outputs " + outputs + " > tokens " + tokens);
        }
    }

    /** Bindings used to size buffers: every row dimension at its maximum. */
    public static DimBindings capacity(long maxTokens, long contextCapacity) {
        return new DimBindings(maxTokens, maxTokens, 0, contextCapacity);
    }
}
