package com.qxotic.jota.distributed.cluster;

import java.util.List;
import java.util.Objects;

/**
 * Who this process is in the ring, and where every rank listens.
 *
 * @param rank this process; 0 = driver
 * @param peers one address per rank, index = rank (includes this process)
 */
public record LocalIdentity(int rank, List<PeerAddress> peers) {

    public LocalIdentity {
        peers = List.copyOf(peers);
        if (peers.size() < 2) {
            throw new IllegalArgumentException(
                    "a ring needs at least 2 ranks, got " + peers.size());
        }
        if (rank < 0 || rank >= peers.size()) {
            throw new IllegalArgumentException(
                    "rank " + rank + " outside [0, " + peers.size() + ")");
        }
        for (int i = 0; i < peers.size(); i++) {
            if (Objects.requireNonNull(peers.get(i), "peer").rank() != i) {
                throw new IllegalArgumentException(
                        "peer " + i + " has rank " + peers.get(i).rank());
            }
        }
    }

    public int worldSize() {
        return peers.size();
    }

    public PeerAddress self() {
        return peers.get(rank);
    }

    /** The rank this process sends to. */
    public int nextRank() {
        return (rank + 1) % peers.size();
    }

    /** The rank this process receives from. */
    public int previousRank() {
        return (rank + peers.size() - 1) % peers.size();
    }

    public boolean isDriver() {
        return rank == 0;
    }
}
