package com.qxotic.jinfer.isolated;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

/**
 * What the child loads, and how: sent with every {@code llm.load}, so a restarted child loads the
 * same model again. Paths are resolved in the child, which runs in the parent's working directory.
 *
 * @param model the GGUF file (or what {@link #factory} understands)
 * @param companions companion files by role (e.g. {@code mmproj}), as {@code ChatEngine} takes them
 * @param retainedSessions {@code PromptCache.Options.withRetainedSessions}; null = default
 * @param contextCapacity {@code PromptCache.Options.withContextCapacity}; null = default
 * @param blockBudgetBytes {@code PromptCache.Options.withBlockBudget}; null = default
 * @param catalog a JKVF prompt catalog file; null = none. It is on disk, so it survives a crash of
 *     the child, unlike the retained sessions and blocks
 * @param catalogReadOnly serve the catalog without writing to it
 * @param speculationDepth {@code ChatEngine.speculationDepth}; null = the engine's default
 * @param factory the class name of the {@link EngineFactory} that opens the engine in the child;
 *     null = {@link EngineFactory#DEFAULT} (a {@code ChatEngine} over the file)
 * @param options free settings for a custom factory
 */
public record LoadSpec(
        String model,
        Map<String, String> companions,
        Integer retainedSessions,
        Integer contextCapacity,
        Long blockBudgetBytes,
        String catalog,
        boolean catalogReadOnly,
        Integer speculationDepth,
        String factory,
        Map<String, String> options) {

    public LoadSpec {
        Objects.requireNonNull(model, "model");
        companions = Map.copyOf(companions == null ? Map.of() : companions);
        options = Map.copyOf(options == null ? Map.of() : options);
    }

    /** The model file, everything else by default. */
    public static LoadSpec of(Path model) {
        return of(model.toString());
    }

    public static LoadSpec of(String model) {
        return new LoadSpec(model, Map.of(), null, null, null, null, false, null, null, Map.of());
    }

    public LoadSpec withCompanion(String role, Path file) {
        Map<String, String> c = new LinkedHashMap<>(companions);
        c.put(role, file.toString());
        return new LoadSpec(
                model,
                c,
                retainedSessions,
                contextCapacity,
                blockBudgetBytes,
                catalog,
                catalogReadOnly,
                speculationDepth,
                factory,
                options);
    }

    public LoadSpec withCache(
            Integer retainedSessions, Integer contextCapacity, Long blockBudgetBytes) {
        return new LoadSpec(
                model,
                companions,
                retainedSessions,
                contextCapacity,
                blockBudgetBytes,
                catalog,
                catalogReadOnly,
                speculationDepth,
                factory,
                options);
    }

    public LoadSpec withCatalog(Path catalog, boolean readOnly) {
        return new LoadSpec(
                model,
                companions,
                retainedSessions,
                contextCapacity,
                blockBudgetBytes,
                catalog == null ? null : catalog.toString(),
                readOnly,
                speculationDepth,
                factory,
                options);
    }

    public LoadSpec withSpeculationDepth(int depth) {
        return new LoadSpec(
                model,
                companions,
                retainedSessions,
                contextCapacity,
                blockBudgetBytes,
                catalog,
                catalogReadOnly,
                depth,
                factory,
                options);
    }

    /** A custom {@link EngineFactory} (its class must be on the child's classpath). */
    public LoadSpec withFactory(Class<? extends EngineFactory> factory, Map<String, String> opts) {
        return new LoadSpec(
                model,
                companions,
                retainedSessions,
                contextCapacity,
                blockBudgetBytes,
                catalog,
                catalogReadOnly,
                speculationDepth,
                factory.getName(),
                opts);
    }
}
