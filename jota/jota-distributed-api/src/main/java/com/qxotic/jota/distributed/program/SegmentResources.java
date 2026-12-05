package com.qxotic.jota.distributed.program;

/**
 * What one segment costs, used by the planner.
 *
 * @param weightBytes exact bytes of the weights (from the model file's tensor table)
 * @param stateBytesPerToken per-sequence state per context row (KV: 2 · kvDim · sizeof(type))
 * @param workspaceBytesPerToken scratch growing with the micro-batch rows
 * @param workspaceBytesFixed scratch independent of the rows
 * @param boundaryBytesPerToken bytes of one row of the output activation (what a cut after this
 *     segment sends)
 * @param flopsPerToken floating-point operations per row, for the time model
 */
public record SegmentResources(
        long weightBytes,
        long stateBytesPerToken,
        long workspaceBytesPerToken,
        long workspaceBytesFixed,
        long boundaryBytesPerToken,
        double flopsPerToken) {

    public SegmentResources {
        if (weightBytes < 0
                || stateBytesPerToken < 0
                || workspaceBytesPerToken < 0
                || workspaceBytesFixed < 0
                || boundaryBytesPerToken < 0
                || flopsPerToken < 0) {
            throw new IllegalArgumentException("resources must be >= 0");
        }
    }

    public long workspaceBytes(long maxTokens) {
        return Math.addExact(
                workspaceBytesFixed, Math.multiplyExact(workspaceBytesPerToken, maxTokens));
    }
}
