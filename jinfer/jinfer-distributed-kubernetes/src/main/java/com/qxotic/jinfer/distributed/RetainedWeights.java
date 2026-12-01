package com.qxotic.jinfer.distributed;

import com.qxotic.jota.distributed.program.WeightSource;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.util.Collection;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.function.BiFunction;

/**
 * A worker's weights kept across drivers: a plan that gives this rank the same tensors as the
 * previous one reuses the loaded views; a different set releases them and loads the new one.
 *
 * <p>The worker serves one ring at a time and its kernels are closed before the next plan arrives,
 * so a load never releases views still in use. The model file is fixed for the worker's life (the
 * ring checks the plan's model fingerprint before loading), so the tensor names are the whole key.
 */
final class RetainedWeights implements WeightSource, AutoCloseable {

    private final BiFunction<Collection<String>, Arena, Map<String, MemoryView<?>>> loader;

    private Set<String> names;
    private Arena arena;
    private Map<String, MemoryView<?>> views;
    private int loads;

    /**
     * @param loader loads the named tensors into the given arena
     */
    RetainedWeights(BiFunction<Collection<String>, Arena, Map<String, MemoryView<?>>> loader) {
        this.loader = loader;
    }

    @Override
    public synchronized Map<String, MemoryView<?>> load(Collection<String> weightNames) {
        Set<String> key = Set.copyOf(weightNames);
        if (!key.equals(names)) {
            release();
            Arena fresh = Arena.ofShared();
            try {
                views = Map.copyOf(loader.apply(key, fresh));
            } catch (RuntimeException | Error e) {
                fresh.close();
                throw e;
            }
            arena = fresh;
            names = key;
            loads++;
        }
        return new HashMap<>(views);
    }

    /** How many times tensors were actually loaded (not reused). */
    synchronized int loads() {
        return loads;
    }

    private void release() {
        if (arena != null) {
            arena.close();
        }
        arena = null;
        names = null;
        views = null;
    }

    @Override
    public synchronized void close() {
        release();
    }
}
