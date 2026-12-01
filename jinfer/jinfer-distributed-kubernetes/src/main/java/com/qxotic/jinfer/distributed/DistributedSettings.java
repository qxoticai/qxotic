package com.qxotic.jinfer.distributed;

import com.qxotic.jota.distributed.plan.Objective;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.transport.TransportOptions;
import java.time.Duration;
import java.util.Locale;
import java.util.Objects;
import java.util.function.UnaryOperator;

/**
 * Configuration of the distributed backend. Each value is a system property, else the environment
 * variable of the same name upper-cased with {@code _} for {@code .} (e.g. {@code
 * jinfer.distributed.context} or {@code JINFER_DISTRIBUTED_CONTEXT}).
 *
 * @param mode {@code off} (default: the bundled in-process Llama runs), {@code inproc} (driver and
 *     {@code workers} stages as threads of this JVM, for tests and demos), {@code tcp} or {@code
 *     kubernetes} (one rank per process; ranks and peers from the jota-distributed topology
 *     providers: static properties, environment, or the StatefulSet)
 * @param workers number of worker stages in {@code inproc} mode
 * @param contextCapacity tokens of K/V each sequence gets on every worker (fixed at plan time)
 * @param maxTokens rows of one micro-batch; longer batches are cut into micro-batches
 * @param maxSequences states that may be open at once (each holds K/V on every worker): at least
 *     jinfer's retained prompt-cache sessions ({@code jinfer.cache.sessions}, 4) plus the ones
 *     generating; 6 by default
 * @param sharedToken checked in the transport handshake; empty = none
 * @param reservedBytes memory each rank keeps for itself (JVM, tokenizer, buffers); a rank reserves
 *     at least its maximum heap plus JVM overhead, unless {@code nodeMemory} is set
 * @param nodeMemory memory a rank reports to the planner; 0 = cgroup limit or physical memory
 * @param heartbeat interval of the ring's liveness pings; a link silent for five intervals fails
 *     its ring (a vanished pod sends no reset); zero = off
 */
public record DistributedSettings(
        String mode,
        int workers,
        int contextCapacity,
        int maxTokens,
        int maxSequences,
        Objective objective,
        double safetyMargin,
        String sharedToken,
        Duration connectTimeout,
        long reservedBytes,
        long nodeMemory,
        Duration heartbeat) {

    public static final String MODE = "jinfer.distributed";
    public static final String WORKERS = "jinfer.distributed.workers";
    public static final String CONTEXT = "jinfer.distributed.context";
    public static final String MAX_TOKENS = "jinfer.distributed.maxTokens";
    public static final String MAX_SEQUENCES = "jinfer.distributed.maxSequences";
    public static final String OBJECTIVE = "jinfer.distributed.objective";
    public static final String SAFETY_MARGIN = "jinfer.distributed.safetyMargin";
    public static final String TOKEN = "jinfer.distributed.token";
    public static final String CONNECT_TIMEOUT = "jinfer.distributed.connectTimeoutSeconds";
    public static final String RESERVED = "jinfer.distributed.reservedBytes";
    public static final String NODE_MEMORY = "jinfer.distributed.nodeMemory";
    public static final String HEARTBEAT = "jinfer.distributed.heartbeatSeconds";

    public DistributedSettings {
        mode = Objects.requireNonNull(mode, "mode").strip().toLowerCase(Locale.ROOT);
        if (!(mode.equals("off")
                || mode.equals("inproc")
                || mode.equals("tcp")
                || mode.equals("kubernetes"))) {
            throw new IllegalArgumentException(
                    MODE + " must be off, inproc, tcp or kubernetes, got '" + mode + "'");
        }
        if (workers <= 0 || contextCapacity <= 0 || maxTokens <= 0 || maxSequences <= 0) {
            throw new IllegalArgumentException(
                    "workers, context, maxTokens and maxSequences must be > 0");
        }
        Objects.requireNonNull(objective, "objective");
        Objects.requireNonNull(sharedToken, "sharedToken");
        Objects.requireNonNull(connectTimeout, "connectTimeout");
        Objects.requireNonNull(heartbeat, "heartbeat");
        if (heartbeat.isNegative()) {
            throw new IllegalArgumentException(HEARTBEAT + " must be >= 0");
        }
        if (reservedBytes < 0 || nodeMemory < 0) {
            throw new IllegalArgumentException("memory sizes must be >= 0");
        }
    }

    /** Defaults: off, 2 in-process workers, 4096 tokens of context, 256-row micro-batches. */
    public static DistributedSettings defaults() {
        return new DistributedSettings(
                "off",
                2,
                4096,
                256,
                6,
                Objective.MIN_BOTTLENECK,
                0.10,
                "",
                Duration.ofMinutes(5),
                1L << 30,
                0,
                Duration.ofSeconds(2));
    }

    /** From system properties, then environment variables. */
    public static DistributedSettings fromSystem() {
        return from(
                name -> {
                    String v = System.getProperty(name);
                    if (v == null || v.isBlank()) {
                        v = System.getenv(name.toUpperCase(Locale.ROOT).replace('.', '_'));
                    }
                    return v == null || v.isBlank() ? null : v.strip();
                });
    }

    /** From a lookup of property names (null = unset). */
    public static DistributedSettings from(UnaryOperator<String> lookup) {
        DistributedSettings d = defaults();
        return new DistributedSettings(
                get(lookup, MODE, d.mode()),
                Integer.parseInt(get(lookup, WORKERS, Integer.toString(d.workers()))),
                Integer.parseInt(get(lookup, CONTEXT, Integer.toString(d.contextCapacity()))),
                Integer.parseInt(get(lookup, MAX_TOKENS, Integer.toString(d.maxTokens()))),
                Integer.parseInt(get(lookup, MAX_SEQUENCES, Integer.toString(d.maxSequences()))),
                Objective.valueOf(
                        get(lookup, OBJECTIVE, d.objective().name()).toUpperCase(Locale.ROOT)),
                Double.parseDouble(get(lookup, SAFETY_MARGIN, Double.toString(d.safetyMargin()))),
                get(lookup, TOKEN, d.sharedToken()),
                Duration.ofSeconds(
                        Long.parseLong(
                                get(
                                        lookup,
                                        CONNECT_TIMEOUT,
                                        Long.toString(d.connectTimeout().toSeconds())))),
                Long.parseLong(get(lookup, RESERVED, Long.toString(d.reservedBytes()))),
                Long.parseLong(get(lookup, NODE_MEMORY, Long.toString(d.nodeMemory()))),
                Duration.ofMillis(
                        Math.round(
                                1000
                                        * Double.parseDouble(
                                                get(
                                                        lookup,
                                                        HEARTBEAT,
                                                        Double.toString(
                                                                d.heartbeat().toMillis()
                                                                        / 1000.0))))));
    }

    private static String get(UnaryOperator<String> lookup, String name, String fallback) {
        String v = lookup.apply(name);
        return v == null ? fallback : v;
    }

    public boolean enabled() {
        return !mode.equals("off");
    }

    /** Plan options for a model whose context is at most {@code modelContext} tokens. */
    public PlanOptions planOptions(int modelContext) {
        return new PlanOptions(
                Math.min(contextCapacity, modelContext),
                maxSequences,
                maxTokens,
                objective,
                safetyMargin,
                2);
    }

    public TransportOptions transportOptions() {
        return TransportOptions.defaults()
                .withConnectTimeout(connectTimeout)
                .withSharedToken(sharedToken)
                .withHeartbeat(heartbeat, heartbeat.multipliedBy(5));
    }

    public DistributedSettings withSharedToken(String token) {
        return new DistributedSettings(
                mode,
                workers,
                contextCapacity,
                maxTokens,
                maxSequences,
                objective,
                safetyMargin,
                token,
                connectTimeout,
                reservedBytes,
                nodeMemory,
                heartbeat);
    }

    public DistributedSettings withConnectTimeout(Duration timeout) {
        return new DistributedSettings(
                mode,
                workers,
                contextCapacity,
                maxTokens,
                maxSequences,
                objective,
                safetyMargin,
                sharedToken,
                timeout,
                reservedBytes,
                nodeMemory,
                heartbeat);
    }

    /** The memory every rank reports to the planner, and what it keeps for itself. */
    public DistributedSettings withMemory(long newNodeMemory, long newReservedBytes) {
        return new DistributedSettings(
                mode,
                workers,
                contextCapacity,
                maxTokens,
                maxSequences,
                objective,
                safetyMargin,
                sharedToken,
                connectTimeout,
                newReservedBytes,
                newNodeMemory,
                heartbeat);
    }

    public DistributedSettings withMode(String newMode) {
        return new DistributedSettings(
                newMode,
                workers,
                contextCapacity,
                maxTokens,
                maxSequences,
                objective,
                safetyMargin,
                sharedToken,
                connectTimeout,
                reservedBytes,
                nodeMemory,
                heartbeat);
    }
}
