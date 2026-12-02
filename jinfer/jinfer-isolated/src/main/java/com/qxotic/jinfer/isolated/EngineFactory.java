package com.qxotic.jinfer.isolated;

import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.LoadedEmbedder;
import com.qxotic.jinfer.chat.LoadedReranker;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.gguf.GGUFTokenizerLoader;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Opens the model of a {@link LoadSpec} in the child: a {@link ChatEngine}, an embedder or a
 * reranker. Implementations need a public no-argument constructor; the child instantiates the one
 * named by {@link LoadSpec#factory()}.
 */
public interface EngineFactory {

    /** A {@code ChatEngine} over the model file, its companions and the spec's cache settings. */
    EngineFactory DEFAULT =
            spec -> {
                ChatEngine engine =
                        new ChatEngine(Path.of(spec.model()), companions(spec), cacheOptions(spec));
                if (spec.speculationDepth() != null) {
                    engine.speculationDepth(spec.speculationDepth());
                }
                return engine;
            };

    ChatEngine open(LoadSpec spec) throws Exception;

    /**
     * Loads an embedding model into {@code arena} (owned by the caller, closed on unload); by
     * default {@code Models.loadEmbedder} over the file and its companions ({@code "media"}: a
     * projector).
     */
    default LoadedEmbedder<?> openEmbedder(LoadSpec spec, Arena arena) throws Exception {
        return Models.loadEmbedder(Path.of(spec.model()), arena, companions(spec), null);
    }

    /** Loads a reranker into {@code arena}; by default {@code Models.loadReranker}. */
    default LoadedReranker<?> openReranker(LoadSpec spec, Arena arena) throws Exception {
        return Models.loadReranker(Path.of(spec.model()), arena);
    }

    /**
     * The model's tokenizer, built in the PARENT (token counting, raw prompts) without loading the
     * child's weights; by default from the GGUF's metadata.
     */
    default Tokenizer tokenizer(LoadSpec spec) throws Exception {
        return GGUFTokenizerLoader.createBuilderWithBuiltins()
                .build()
                .fromLocal(Path.of(spec.model()));
    }

    /** The factory a spec names, or {@link #DEFAULT}. */
    static EngineFactory of(LoadSpec spec) throws ReflectiveOperationException {
        return spec.factory() == null
                ? DEFAULT
                : Class.forName(spec.factory())
                        .asSubclass(EngineFactory.class)
                        .getConstructor()
                        .newInstance();
    }

    /** The spec's companions as paths. */
    static Map<String, Path> companions(LoadSpec spec) {
        Map<String, Path> companions = new LinkedHashMap<>();
        spec.companions().forEach((role, file) -> companions.put(role, Path.of(file)));
        return companions;
    }

    /** The spec's prompt-cache settings over {@link PromptCache.Options#DEFAULTS}. */
    static PromptCache.Options cacheOptions(LoadSpec spec) {
        PromptCache.Options o = PromptCache.Options.DEFAULTS;
        if (spec.retainedSessions() != null) o = o.withRetainedSessions(spec.retainedSessions());
        if (spec.contextCapacity() != null) o = o.withContextCapacity(spec.contextCapacity());
        if (spec.blockBudgetBytes() != null) o = o.withBlockBudget(spec.blockBudgetBytes());
        if (spec.catalog() != null)
            o = o.withCatalog(Path.of(spec.catalog()), spec.catalogReadOnly());
        return o;
    }
}
