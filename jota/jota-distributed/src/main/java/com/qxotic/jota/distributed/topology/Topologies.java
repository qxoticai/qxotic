package com.qxotic.jota.distributed.topology;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.TopologyProvider;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.ServiceLoader;

/** Resolves this process's identity with the available {@link TopologyProvider}s. */
public final class Topologies {

    private Topologies() {}

    /** Providers found by ServiceLoader, highest priority first. */
    public static List<TopologyProvider> providers() {
        List<TopologyProvider> list = new ArrayList<>();
        ServiceLoader.load(TopologyProvider.class).forEach(list::add);
        list.sort(
                Comparator.comparingInt(TopologyProvider::priority)
                        .reversed()
                        .thenComparing(TopologyProvider::name));
        return list;
    }

    /** The identity from the first provider that applies. */
    public static LocalIdentity resolve() {
        return resolve(providers());
    }

    public static LocalIdentity resolve(List<TopologyProvider> providers) {
        for (TopologyProvider p : providers) {
            var identity = p.resolve();
            if (identity.isPresent()) {
                return identity.get();
            }
        }
        throw new IllegalStateException(
                "no topology: set -D"
                        + StaticTopologyProvider.RANK
                        + " and -D"
                        + StaticTopologyProvider.PEERS
                        + ", or "
                        + EnvTopologyProvider.RANK
                        + " and "
                        + EnvTopologyProvider.PEERS
                        + ", or run in a StatefulSet with "
                        + KubernetesTopologyProvider.SERVICE
                        + " and "
                        + KubernetesTopologyProvider.WORLD_SIZE);
    }
}
