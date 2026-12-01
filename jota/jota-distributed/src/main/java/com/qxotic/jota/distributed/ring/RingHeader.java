package com.qxotic.jota.distributed.ring;

import com.qxotic.jota.distributed.program.DimBindings;
import java.util.Objects;

/**
 * The ring's header of a message, carried as the transport frame's opaque header ({@link
 * RingHeaderCodec}); the payload (activation rows, or encoded control data) follows it.
 *
 * @param sequenceId sequence the message belongs to (0 for start-up messages)
 * @param microBatch per-sequence counter, increasing in submission order
 * @param startPos position of the first row in the sequence
 * @param tokens rows ingested by the micro-batch
 * @param outputs rows that must leave the last layer
 */
public record RingHeader(
        RingMessage kind, long sequenceId, long microBatch, int startPos, int tokens, int outputs) {

    public RingHeader {
        Objects.requireNonNull(kind, "kind");
        if (startPos < 0 || tokens < 0 || outputs < 0) {
            throw new IllegalArgumentException("header fields must be >= 0");
        }
        if (outputs > tokens) {
            throw new IllegalArgumentException("outputs " + outputs + " > tokens " + tokens);
        }
    }

    public static RingHeader control(RingMessage kind, long sequenceId) {
        return new RingHeader(kind, sequenceId, 0, 0, 0, 0);
    }

    public DimBindings bindings(long contextCapacity) {
        return new DimBindings(tokens, outputs, startPos, contextCapacity);
    }
}
