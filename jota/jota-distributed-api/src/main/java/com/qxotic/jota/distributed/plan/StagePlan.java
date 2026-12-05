package com.qxotic.jota.distributed.plan;

import java.util.List;
import java.util.Objects;

/**
 * What one rank runs. Rank 0 (driver) holds the input and output segments; a worker holds one
 * contiguous range of layers, possibly empty (it then passes activations through).
 *
 * @param ranges segment ranges in execution order (driver: input range, then output range)
 * @param ownedWeights names of the weights this rank loads
 * @param plannedBytes memory the planner counted for this rank
 * @param plannedSecondsPerToken time the cost model expects per row
 */
public record StagePlan(
        int rank,
        String device,
        List<SegmentRange> ranges,
        List<String> ownedWeights,
        long plannedBytes,
        double plannedSecondsPerToken) {

    public StagePlan {
        if (rank < 0) {
            throw new IllegalArgumentException("rank must be >= 0");
        }
        Objects.requireNonNull(device, "device");
        ranges = List.copyOf(ranges);
        ownedWeights = List.copyOf(ownedWeights);
    }

    /** True when this rank runs no segment. */
    public boolean isPassThrough() {
        return ranges.stream().allMatch(SegmentRange::isEmpty);
    }

    /** The worker's layer range (the single range of a worker). */
    public SegmentRange layers() {
        if (rank == 0 || ranges.size() != 1) {
            throw new IllegalStateException("rank " + rank + " has no single layer range");
        }
        return ranges.getFirst();
    }
}
