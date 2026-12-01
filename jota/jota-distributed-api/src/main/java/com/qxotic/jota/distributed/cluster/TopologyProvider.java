package com.qxotic.jota.distributed.cluster;

import java.util.Optional;

/**
 * Finds this process's rank and its peers' addresses: from system properties, environment
 * variables, or the Kubernetes StatefulSet it runs in. Implementations are found with {@link
 * java.util.ServiceLoader}; the first one with the highest {@link #priority()} that {@link
 * #resolve() resolves} wins.
 */
public interface TopologyProvider {

    /**
     * Short name used in logs and errors ({@code "static"}, {@code "env"}, {@code "kubernetes"}).
     */
    String name();

    default int priority() {
        return 0;
    }

    /** This process's identity, or empty when this provider does not apply here. */
    Optional<LocalIdentity> resolve();
}
