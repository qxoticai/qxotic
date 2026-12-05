package com.qxotic.jota.distributed.topology;

import com.qxotic.jota.distributed.cluster.DeviceSpec;
import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.OptionalLong;

/**
 * Memory this process may use: the cgroup limit when running in a container (v2 {@code memory.max},
 * v1 {@code memory.limit_in_bytes}), otherwise the physical memory.
 */
public final class NodeResources {

    private static final Path CGROUP_V2 = Path.of("/sys/fs/cgroup/memory.max");
    private static final Path CGROUP_V1 = Path.of("/sys/fs/cgroup/memory/memory.limit_in_bytes");

    private NodeResources() {}

    public static long memoryLimitBytes() {
        OptionalLong cgroup =
                cgroupLimit(CGROUP_V2).isPresent()
                        ? cgroupLimit(CGROUP_V2)
                        : cgroupLimit(CGROUP_V1);
        long physical = physicalMemory();
        if (cgroup.isPresent() && cgroup.getAsLong() > 0 && cgroup.getAsLong() < physical) {
            return cgroup.getAsLong();
        }
        return physical;
    }

    /** A host device spec for this process, with {@code reservedBytes} kept free. */
    public static DeviceSpec hostDevice(String device, long reservedBytes) {
        return new DeviceSpec(device, memoryLimitBytes(), reservedBytes, 0, 0);
    }

    static OptionalLong cgroupLimit(Path file) {
        try {
            if (!Files.isReadable(file)) {
                return OptionalLong.empty();
            }
            return parseLimit(Files.readString(file));
        } catch (IOException e) {
            return OptionalLong.empty();
        }
    }

    static OptionalLong parseLimit(String text) {
        String value = text.strip();
        if (value.isEmpty() || value.equals("max")) {
            return OptionalLong.empty();
        }
        try {
            long v = Long.parseLong(value);
            // cgroup v1 reports "no limit" as a huge page-aligned number
            return v <= 0 || v >= (1L << 60) ? OptionalLong.empty() : OptionalLong.of(v);
        } catch (NumberFormatException e) {
            return OptionalLong.empty();
        }
    }

    private static long physicalMemory() {
        if (ManagementFactory.getOperatingSystemMXBean()
                instanceof com.sun.management.OperatingSystemMXBean os) {
            return os.getTotalMemorySize();
        }
        return Runtime.getRuntime().maxMemory();
    }
}
