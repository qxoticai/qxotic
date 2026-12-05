package com.qxotic.jota.distributed.cluster;

import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * One node (process, pod) of the cluster. A node runs at most one stage, on its first device.
 *
 * @param rank position in the ring; rank 0 is the driver
 * @param address where its peers reach it
 * @param devices its devices, the first one runs the stage
 * @param labels free-form facts reported by the node (versions, host name, model fingerprint)
 */
public record NodeSpec(
        int rank, PeerAddress address, List<DeviceSpec> devices, Map<String, String> labels) {

    public NodeSpec {
        if (rank < 0) {
            throw new IllegalArgumentException("rank must be >= 0, got " + rank);
        }
        Objects.requireNonNull(address, "address");
        devices = List.copyOf(devices);
        if (devices.isEmpty()) {
            throw new IllegalArgumentException("node " + rank + " has no device");
        }
        labels = Map.copyOf(labels);
    }

    /** The device that runs this node's stage. */
    public DeviceSpec stageDevice() {
        return devices.getFirst();
    }
}
