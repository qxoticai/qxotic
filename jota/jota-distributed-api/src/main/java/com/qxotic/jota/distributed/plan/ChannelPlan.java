package com.qxotic.jota.distributed.plan;

import com.qxotic.jota.distributed.program.BufferSpec;
import java.util.Objects;

/**
 * The activation sent from one rank to the next in the ring.
 *
 * @param activation name, type and run-time shape of the payload
 * @param maxBytes payload size at {@link PlanOptions#maxTokens()} rows
 */
public record ChannelPlan(
        int fromRank, int toRank, BufferSpec activation, long maxBytes, ChannelKind kind) {

    public ChannelPlan {
        Objects.requireNonNull(activation, "activation");
        Objects.requireNonNull(kind, "kind");
        if (maxBytes < 0) {
            throw new IllegalArgumentException("maxBytes must be >= 0");
        }
    }
}
