package com.qxotic.jota.distributed.cluster;

import java.util.Objects;

/**
 * One device of a node, as seen by the planner.
 *
 * @param device device id as jota spells it ({@code "panama:0"}, {@code "cuda:1"})
 * @param memoryBytes total memory of the device (for the host: the process or container limit)
 * @param reservedBytes memory the planner must leave free (runtime, JIT, other processes)
 * @param flopsPerSecond sustained compute throughput, 0 when unknown
 * @param memoryBandwidth sustained memory bandwidth in bytes per second, 0 when unknown
 */
public record DeviceSpec(
        String device,
        long memoryBytes,
        long reservedBytes,
        double flopsPerSecond,
        double memoryBandwidth) {

    public DeviceSpec {
        Objects.requireNonNull(device, "device");
        if (memoryBytes < 0 || reservedBytes < 0) {
            throw new IllegalArgumentException("memory sizes must be >= 0");
        }
        if (flopsPerSecond < 0 || memoryBandwidth < 0) {
            throw new IllegalArgumentException("throughputs must be >= 0");
        }
    }

    /** Memory left for the plan once the reserve is taken. */
    public long usableBytes() {
        return Math.max(0, memoryBytes - reservedBytes);
    }
}
