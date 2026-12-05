package com.qxotic.jota.distributed.topology;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.TopologyProvider;
import java.util.Optional;
import java.util.function.UnaryOperator;

/**
 * From system properties: {@code jota.distributed.rank} and {@code
 * jota.distributed.peers=host0:port,host1:port,...} (index = rank, rank 0 = driver).
 */
public final class StaticTopologyProvider implements TopologyProvider {

    public static final String RANK = "jota.distributed.rank";
    public static final String PEERS = "jota.distributed.peers";

    private final UnaryOperator<String> properties;

    public StaticTopologyProvider() {
        this(System::getProperty);
    }

    public StaticTopologyProvider(UnaryOperator<String> properties) {
        this.properties = properties;
    }

    @Override
    public String name() {
        return "static";
    }

    @Override
    public int priority() {
        return 30; // explicit configuration wins
    }

    @Override
    public Optional<LocalIdentity> resolve() {
        String rank = properties.apply(RANK);
        String peers = properties.apply(PEERS);
        if (rank == null || peers == null) {
            return Optional.empty();
        }
        return Optional.of(PeerList.identity(rank, peers, "system properties"));
    }
}
