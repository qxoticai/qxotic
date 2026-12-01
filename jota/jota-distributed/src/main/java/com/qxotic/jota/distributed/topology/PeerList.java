package com.qxotic.jota.distributed.topology;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import java.util.ArrayList;
import java.util.List;

/** Parses {@code host:port,host:port,...} (index = rank). */
final class PeerList {

    private PeerList() {}

    static LocalIdentity identity(String rankText, String peersText, String source) {
        int rank;
        try {
            rank = Integer.parseInt(rankText.strip());
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(
                    source + ": rank '" + rankText + "' is not a number");
        }
        List<PeerAddress> peers = new ArrayList<>();
        for (String part : peersText.split(",")) {
            if (!part.isBlank()) {
                peers.add(PeerAddress.parse(peers.size(), part));
            }
        }
        return new LocalIdentity(rank, peers);
    }
}
