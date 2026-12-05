package com.qxotic.jota.distributed.topology;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import com.qxotic.jota.distributed.cluster.TopologyProvider;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.function.UnaryOperator;

/**
 * Inside a pod of a StatefulSet, without any Kubernetes client: the rank is the pod ordinal (the
 * suffix of {@code HOSTNAME}, e.g. {@code jinfer-pp-3} → 3), and every peer is reached through the
 * DNS name the headless Service gives each pod: {@code <statefulset>-<i>.<service>.<namespace>.svc
 * .<clusterDomain>}.
 *
 * <p>Environment: {@code JOTA_DIST_SERVICE} (headless Service name, required to apply), {@code
 * JOTA_DIST_WORLD_SIZE} (= replicas, required), {@code JOTA_DIST_PORT} (default 7070), {@code
 * POD_NAMESPACE} (default: the service-account namespace file, then {@code default}), {@code
 * JOTA_DIST_CLUSTER_DOMAIN} (default {@code cluster.local}), {@code HOSTNAME} (set by Kubernetes).
 * The Service should set {@code publishNotReadyAddresses: true} so peers resolve before they are
 * ready.
 */
public final class KubernetesTopologyProvider implements TopologyProvider {

    public static final String SERVICE = "JOTA_DIST_SERVICE";
    public static final String WORLD_SIZE = "JOTA_DIST_WORLD_SIZE";
    public static final String PORT = "JOTA_DIST_PORT";
    public static final String NAMESPACE = "POD_NAMESPACE";
    public static final String CLUSTER_DOMAIN = "JOTA_DIST_CLUSTER_DOMAIN";
    public static final int DEFAULT_PORT = 7070;

    private static final Path NAMESPACE_FILE =
            Path.of("/var/run/secrets/kubernetes.io/serviceaccount/namespace");

    private final UnaryOperator<String> env;

    public KubernetesTopologyProvider() {
        this(System::getenv);
    }

    public KubernetesTopologyProvider(UnaryOperator<String> env) {
        this.env = env;
    }

    @Override
    public String name() {
        return "kubernetes";
    }

    @Override
    public int priority() {
        return 10;
    }

    @Override
    public Optional<LocalIdentity> resolve() {
        String service = env.apply(SERVICE);
        if (service == null || service.isBlank()) {
            return Optional.empty();
        }
        String hostname = require(env.apply("HOSTNAME"), "HOSTNAME");
        int dash = hostname.lastIndexOf('-');
        if (dash <= 0 || dash == hostname.length() - 1) {
            throw new IllegalStateException(
                    "HOSTNAME '" + hostname + "' is not a StatefulSet pod name (<name>-<ordinal>)");
        }
        String statefulSet = hostname.substring(0, dash);
        int rank = parse(hostname.substring(dash + 1), "pod ordinal of " + hostname);
        int worldSize = parse(require(env.apply(WORLD_SIZE), WORLD_SIZE), WORLD_SIZE);
        int port = env.apply(PORT) == null ? DEFAULT_PORT : parse(env.apply(PORT), PORT);
        String namespace = namespace();
        String domain = Optional.ofNullable(env.apply(CLUSTER_DOMAIN)).orElse("cluster.local");
        List<PeerAddress> peers = new ArrayList<>(worldSize);
        for (int i = 0; i < worldSize; i++) {
            String host =
                    statefulSet + "-" + i + "." + service + "." + namespace + ".svc." + domain;
            peers.add(new PeerAddress(i, host, port));
        }
        if (rank >= worldSize) {
            throw new IllegalStateException(
                    "pod ordinal "
                            + rank
                            + " >= "
                            + WORLD_SIZE
                            + " "
                            + worldSize
                            + ": scale the StatefulSet and the world size together");
        }
        return Optional.of(new LocalIdentity(rank, peers));
    }

    private String namespace() {
        String ns = env.apply(NAMESPACE);
        if (ns != null && !ns.isBlank()) {
            return ns.strip();
        }
        try {
            if (Files.isReadable(NAMESPACE_FILE)) {
                return Files.readString(NAMESPACE_FILE).strip();
            }
        } catch (IOException ignored) {
            // fall through
        }
        return "default";
    }

    private static String require(String value, String name) {
        if (value == null || value.isBlank()) {
            throw new IllegalStateException(name + " is not set");
        }
        return value.strip();
    }

    private static int parse(String value, String what) {
        try {
            return Integer.parseInt(value.strip());
        } catch (NumberFormatException e) {
            throw new IllegalStateException(what + " is not a number: '" + value + "'");
        }
    }
}
