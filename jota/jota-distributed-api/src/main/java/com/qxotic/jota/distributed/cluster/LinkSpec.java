package com.qxotic.jota.distributed.cluster;

/**
 * The network link from one node to the next one in the ring.
 *
 * @param bytesPerSecond sustained bandwidth, 0 when unknown
 * @param latencySeconds one-way latency of a small message, 0 when unknown
 */
public record LinkSpec(int fromRank, int toRank, double bytesPerSecond, double latencySeconds) {

    public LinkSpec {
        if (fromRank < 0 || toRank < 0) {
            throw new IllegalArgumentException("ranks must be >= 0");
        }
        if (bytesPerSecond < 0 || latencySeconds < 0) {
            throw new IllegalArgumentException("link figures must be >= 0");
        }
    }
}
