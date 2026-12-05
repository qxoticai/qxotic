package com.qxotic.jota.distributed.program;

/** What a named buffer of a segment holds, which decides who allocates it and how long it lives. */
public enum BufferKind {
    /** Immutable model weights, loaded by the stage that owns the segment. */
    WEIGHT,
    /** Mutable per-sequence state (KV cache, recurrent state); never leaves its stage. */
    STATE,
    /** Rows flowing between segments; the boundary activation is what crosses the network. */
    ACTIVATION,
    /** Scratch, reused by every micro-batch. */
    WORKSPACE
}
