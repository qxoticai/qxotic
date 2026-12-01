package com.qxotic.jota.distributed.ring;

import com.qxotic.jota.distributed.program.StepKernel;
import java.util.Map;
import java.util.Optional;
import java.util.ServiceLoader;
import java.util.TreeMap;

/** Kernels a stage can run, by name. */
public final class StepRegistry {

    private final Map<String, StepKernel> kernels = new TreeMap<>();

    /** An empty registry. */
    public StepRegistry() {}

    /** A registry with every {@link StepKernel} found by ServiceLoader. */
    public static StepRegistry fromServiceLoader() {
        StepRegistry r = new StepRegistry();
        ServiceLoader.load(StepKernel.class).forEach(r::register);
        return r;
    }

    /** Adds {@code kernel}; a second kernel with the same name replaces the first. */
    public synchronized StepRegistry register(StepKernel kernel) {
        kernels.put(kernel.name(), kernel);
        return this;
    }

    public synchronized Optional<StepKernel> find(String name) {
        return Optional.ofNullable(kernels.get(name));
    }

    public synchronized StepKernel require(String name) {
        StepKernel k = kernels.get(name);
        if (k == null) {
            throw new IllegalStateException(
                    "no step kernel '" + name + "' registered (known: " + kernels.keySet() + ")");
        }
        return k;
    }
}
