package com.qxotic.jota.distributed.plan;

import java.util.Objects;

/**
 * Planning inputs that are not about the cluster.
 *
 * @param contextCapacity rows of per-sequence state (KV cache) on every stage
 * @param maxSequences sequences that may be open at once (state slots per stage)
 * @param maxTokens largest micro-batch, in rows (sizes activations, workspace and channel buffers)
 * @param safetyMargin fraction of usable memory kept free, in {@code [0, 1)}
 * @param queueDepth micro-batches in flight per channel (receive buffers per stage)
 */
public record PlanOptions(
        int contextCapacity,
        int maxSequences,
        int maxTokens,
        Objective objective,
        double safetyMargin,
        int queueDepth) {

    public PlanOptions {
        if (contextCapacity <= 0 || maxSequences <= 0 || maxTokens <= 0 || queueDepth <= 0) {
            throw new IllegalArgumentException(
                    "contextCapacity, maxSequences, maxTokens and queueDepth must be > 0");
        }
        Objects.requireNonNull(objective, "objective");
        if (!(safetyMargin >= 0 && safetyMargin < 1)) {
            throw new IllegalArgumentException("safetyMargin outside [0, 1): " + safetyMargin);
        }
    }

    public static PlanOptions defaults(int contextCapacity, int maxTokens) {
        return new PlanOptions(contextCapacity, 1, maxTokens, Objective.MIN_BOTTLENECK, 0.10, 2);
    }

    public PlanOptions withObjective(Objective o) {
        return new PlanOptions(
                contextCapacity, maxSequences, maxTokens, o, safetyMargin, queueDepth);
    }

    public PlanOptions withMaxSequences(int n) {
        return new PlanOptions(contextCapacity, n, maxTokens, objective, safetyMargin, queueDepth);
    }
}
