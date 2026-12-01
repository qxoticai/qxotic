package com.qxotic.jota.runtime.xla;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Parses {@link XlaConfig#CLIENT_OPTIONS} into the typed values {@code PjrtClient.create} passes to
 * the plugin as {@code PJRT_NamedValue}s.
 *
 * <p>Syntax: {@code name=value} entries separated by {@code ;}, e.g. {@code
 * preallocate=false;memory_fraction=0.5;visible_devices=0}. Each value's type is, in order:
 *
 * <ol>
 *   <li>explicit, as {@code name:type=value} with type {@code string}, {@code int64}, {@code
 *       int64list}, {@code float} or {@code bool};
 *   <li>the type XLA's CPU / GPU plugins expect for a known name ({@link #KNOWN}), so that {@code
 *       visible_devices=0} is a one-element list;
 *   <li>inferred: {@code true} / {@code false} a bool, an integer an int64, integers separated by
 *       {@code ,} an int64 list, a decimal number a float, anything else a string.
 * </ol>
 *
 * An explicit type that differs from a known name's is refused here: older plugins (the {@code
 * xla-cpu-pjrt} 0.0.1 wheel) do not check option types and abort the process on a mismatch; current
 * ones refuse an unknown name or a wrong type when the client is created.
 */
public final class XlaClientOptions {

    /** Option types of the XLA CPU and GPU (CUDA / ROCm) PJRT plugins. */
    static final Map<String, String> KNOWN =
            Map.ofEntries(
                    // CPU (pjrt_c_api_cpu_internal.cc)
                    Map.entry("cpu_device_count", "int64"),
                    Map.entry("asynchronous", "bool"),
                    Map.entry("process_id", "int64"),
                    // GPU (pjrt_c_api_gpu_internal.cc, openxla/xla 2026-11)
                    Map.entry("platform_name", "string"),
                    Map.entry("allocator", "string"),
                    Map.entry("memory_fraction", "float"),
                    Map.entry("preallocate", "bool"),
                    Map.entry("memory_fraction_policy", "string"),
                    Map.entry("collective_memory_size", "int64"),
                    Map.entry("visible_devices", "int64list"),
                    Map.entry("node_id", "int64"),
                    Map.entry("num_nodes", "int64"),
                    Map.entry("should_stage_host_to_device_transfers", "bool"),
                    Map.entry("abort_collectives_on_failure", "bool"),
                    Map.entry("abort_collectives_timeout", "string"),
                    Map.entry("use_tfrt_gpu_client", "bool"),
                    Map.entry("enable_mock_nccl", "bool"),
                    Map.entry("mock_gpu_topology", "string"),
                    Map.entry("partition_index", "int64"),
                    Map.entry("max_inflight_computations", "int64"));

    private XlaClientOptions() {}

    /** The options of {@code spec} in order (empty for null or blank). */
    public static Map<String, Object> parse(String spec) {
        Map<String, Object> options = new LinkedHashMap<>();
        if (spec == null || spec.isBlank()) {
            return options;
        }
        for (String entry : spec.split(";")) {
            if (entry.isBlank()) {
                continue;
            }
            int eq = entry.indexOf('=');
            if (eq <= 0) {
                throw new IllegalArgumentException(
                        "client option '" + entry.strip() + "': expected name=value");
            }
            String name = entry.substring(0, eq).strip();
            String value = entry.substring(eq + 1).strip();
            String type = null;
            int colon = name.indexOf(':');
            if (colon >= 0) {
                type = name.substring(colon + 1).strip().toLowerCase(Locale.ROOT);
                name = name.substring(0, colon).strip();
            }
            if (name.isEmpty()) {
                throw new IllegalArgumentException(
                        "client option '" + entry.strip() + "': empty name");
            }
            String known = KNOWN.get(name);
            if (type == null) {
                type = known != null ? known : infer(value);
            } else if (known != null && !known.equals(type)) {
                // older plugins (the xla-cpu-pjrt 0.0.1 wheel) do not check option types and
                // abort the process on a mismatch: refuse it here
                throw new IllegalArgumentException(
                        "client option "
                                + name
                                + ": XLA plugins read it as "
                                + known
                                + ", not "
                                + type);
            }
            try {
                options.put(name, convert(type, value));
            } catch (IllegalArgumentException e) {
                throw new IllegalArgumentException(
                        "client option " + name + "=" + value + ": " + e.getMessage(), e);
            }
        }
        return options;
    }

    /** {@code options} for messages, values as written ({@code long[]} as lists). */
    public static String describe(Map<String, Object> options) {
        StringBuilder sb = new StringBuilder();
        options.forEach(
                (k, v) -> {
                    if (!sb.isEmpty()) {
                        sb.append(';');
                    }
                    sb.append(k).append('=').append(v instanceof long[] a ? Arrays.toString(a) : v);
                });
        return sb.toString();
    }

    private static String infer(String value) {
        if (value.equals("true") || value.equals("false")) {
            return "bool";
        }
        if (value.matches("-?\\d+")) {
            return "int64";
        }
        if (value.matches("-?\\d+(\\s*,\\s*-?\\d+)+")) {
            return "int64list";
        }
        if (value.matches("-?(\\d+\\.\\d*|\\.\\d+|\\d+)([eE][-+]?\\d+)?")) {
            return "float";
        }
        return "string";
    }

    private static Object convert(String type, String value) {
        return switch (type) {
            case "string" -> value;
            case "int64" -> Long.parseLong(value);
            case "int64list" ->
                    value.isEmpty()
                            ? new long[0]
                            : Arrays.stream(value.split(","))
                                    .map(String::strip)
                                    .mapToLong(Long::parseLong)
                                    .toArray();
            case "float" -> Float.parseFloat(value);
            case "bool" -> {
                if (!value.equals("true") && !value.equals("false")) {
                    throw new IllegalArgumentException("expected true or false");
                }
                yield Boolean.parseBoolean(value);
            }
            default ->
                    throw new IllegalArgumentException(
                            "unknown type '"
                                    + type
                                    + "' (string, int64, int64list, float or bool)");
        };
    }
}
