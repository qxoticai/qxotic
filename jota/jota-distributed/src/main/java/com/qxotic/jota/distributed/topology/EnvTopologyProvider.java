package com.qxotic.jota.distributed.topology;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.TopologyProvider;
import java.util.Optional;
import java.util.function.UnaryOperator;

/** From environment variables {@code JOTA_DIST_RANK} and {@code JOTA_DIST_PEERS}. */
public final class EnvTopologyProvider implements TopologyProvider {

    public static final String RANK = "JOTA_DIST_RANK";
    public static final String PEERS = "JOTA_DIST_PEERS";

    private final UnaryOperator<String> env;

    public EnvTopologyProvider() {
        this(System::getenv);
    }

    public EnvTopologyProvider(UnaryOperator<String> env) {
        this.env = env;
    }

    @Override
    public String name() {
        return "env";
    }

    @Override
    public int priority() {
        return 20;
    }

    @Override
    public Optional<LocalIdentity> resolve() {
        String rank = env.apply(RANK);
        String peers = env.apply(PEERS);
        if (rank == null || peers == null) {
            return Optional.empty();
        }
        return Optional.of(PeerList.identity(rank, peers, "environment"));
    }
}
