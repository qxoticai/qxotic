package com.qxotic.jota.distributed.cluster;

import java.util.List;

/**
 * What the planner may use: the nodes in ring order (rank 0 = driver) and the links between
 * consecutive ranks. Assembled at start-up from what every node reports about itself.
 */
public record ClusterSpec(List<NodeSpec> nodes, List<LinkSpec> links) {

    public ClusterSpec {
        nodes = List.copyOf(nodes);
        links = List.copyOf(links);
        if (nodes.isEmpty()) {
            throw new IllegalArgumentException("empty cluster");
        }
        for (int i = 0; i < nodes.size(); i++) {
            if (nodes.get(i).rank() != i) {
                throw new IllegalArgumentException(
                        "node at index " + i + " has rank " + nodes.get(i).rank());
            }
        }
    }

    public int worldSize() {
        return nodes.size();
    }

    /** Number of worker ranks (all but the driver). */
    public int workerCount() {
        return nodes.size() - 1;
    }

    /** The link from {@code fromRank} to the next rank, if it was described. */
    public java.util.Optional<LinkSpec> linkFrom(int fromRank) {
        return links.stream().filter(l -> l.fromRank() == fromRank).findFirst();
    }
}
