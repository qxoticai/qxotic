package com.qxotic.jinfer.chat;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.format.gguf.GGUFFormatException;
import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.SpeechSynthesisModel;
import com.qxotic.jinfer.TranscriptionModel;
import com.qxotic.jinfer.codecs.AudioCodec;
import com.qxotic.jinfer.codecs.ImageCodec;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.toknroll.Tokenizer;
import java.io.BufferedInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.FileSystemException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.ServiceLoader;
import java.util.Set;
import java.util.SortedSet;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * Loads any generative model, dispatching on {@code general.architecture} to the matching port via
 * {@link ModelProvider} services - the ports on the classpath define what is loadable. The one
 * "path to model" entry every consumer (server, CLI, benches) shares; split GGUFs load as one model
 * from any part.
 *
 * <p><b>Every loading method requires a cross-thread-accessible arena; a confined arena is refused
 * with {@link IllegalArgumentException} at load.</b> Even with one worker thread a custom pool or
 * native pthread may execute on a thread other than the arena's owner, and raw-address kernels
 * bypass JDK confinement checks. See {@link Arenas} for supported choices and lifetime
 * requirements.
 */
public final class Models {

    private static final System.Logger LOG = System.getLogger("jinfer.models");
    private static final int MODEL_SEED_SAMPLE_BYTES = 1 << 20;
    private static final int MODEL_SEED_SAMPLES = 5;
    private static final byte[] MODEL_SEED_DOMAIN =
            "jinfer:model:sampled:v2".getBytes(StandardCharsets.UTF_8);
    private static final byte[] SPLIT_SEED_DOMAIN =
            "jinfer:model:split:v1".getBytes(StandardCharsets.UTF_8);

    private Models() {}

    // Single source of truth for in-repo model ports: provider class (for shading fallback +
    // drift test), Maven artifact, and architecture prefixes (for missing-port diagnostics).
    private record Port(String providerClass, String artifact, List<String> archPrefixes) {}

    private static final List<Port> KNOWN_PORTS =
            List.of(
                    new Port(
                            "com.qxotic.jinfer.models.llama.LlamaProvider",
                            "com.qxotic:jinfer-llama",
                            List.of("llama", "minicpm", "mistral3", "smollm3")),
                    new Port(
                            "com.qxotic.jinfer.models.llama.GraniteProvider",
                            "com.qxotic:jinfer-llama",
                            List.of("granite")),
                    new Port(
                            "com.qxotic.jinfer.models.gemma4.Gemma4Provider",
                            "com.qxotic:jinfer-gemma4",
                            List.of("gemma4")),
                    new Port(
                            "com.qxotic.jinfer.models.gemmaembedding2.GemmaEmbedding2Provider",
                            "com.qxotic:jinfer-gemma-embedding2",
                            List.of("gemma-embedding2")),
                    new Port(
                            "com.qxotic.jinfer.models.clipstral.ClipstralProvider",
                            "com.qxotic:jinfer-clipstral",
                            List.of("clipstral", "mistral_contrastive")),
                    new Port(
                            "com.qxotic.jinfer.models.lfm2.Lfm2Provider",
                            "com.qxotic:jinfer-lfm2",
                            List.of("lfm")),
                    new Port(
                            "com.qxotic.jinfer.models.lfm3.Lfm3Provider",
                            "com.qxotic:jinfer-lfm3",
                            List.of("lfm3")),
                    new Port(
                            "com.qxotic.jinfer.models.qwen3.Qwen3Provider",
                            "com.qxotic:jinfer-qwen3",
                            List.of("qwen3")),
                    new Port(
                            "com.qxotic.jinfer.models.qwen35.Qwen35Provider",
                            "com.qxotic:jinfer-qwen35",
                            List.of("qwen35")),
                    new Port(
                            "com.qxotic.jinfer.models.qwen4exp.Qwen4ExpProvider",
                            "com.qxotic:jinfer-qwen4exp",
                            List.of("qwen4exp")),
                    new Port(
                            "com.qxotic.jinfer.models.bailingmoe3.BailingMoe3Provider",
                            "com.qxotic:jinfer-bailingmoe3",
                            List.of("bailingmoe3")),
                    new Port(
                            "com.qxotic.jinfer.models.inkling2.Inkling2Provider",
                            "com.qxotic:jinfer-inkling2",
                            List.of("inkling2_loop")),
                    new Port(
                            "com.qxotic.jinfer.models.laguna.LagunaProvider",
                            "com.qxotic:jinfer-laguna",
                            List.of("laguna")),
                    new Port(
                            "com.qxotic.jinfer.models.minicpm5moe.MiniCpm5MoeProvider",
                            "com.qxotic:jinfer-minicpm5moe",
                            List.of("minicpm5_moe")),
                    new Port(
                            "com.qxotic.jinfer.models.mellum.MellumProvider",
                            "com.qxotic:jinfer-mellum",
                            List.of("mellum")),
                    new Port(
                            "com.qxotic.jinfer.models.nanbeige.NanbeigeProvider",
                            "com.qxotic:jinfer-nanbeige",
                            List.of("nanbeige")),
                    new Port(
                            "com.qxotic.jinfer.models.nemotronh.NemotronHProvider",
                            "com.qxotic:jinfer-nemotronh",
                            List.of("nemotron_h")),
                    new Port(
                            "com.qxotic.jinfer.models.gptoss.GptOssProvider",
                            "com.qxotic:jinfer-gptoss",
                            List.of("gpt-oss")),
                    new Port(
                            "com.qxotic.jinfer.models.inflect2.Inflect2Provider",
                            "com.qxotic:jinfer-inflect2",
                            List.of("inflect")),
                    new Port(
                            "com.qxotic.jinfer.models.kokoro.KokoroProvider",
                            "com.qxotic:jinfer-kokoro",
                            List.of("kokoro")),
                    new Port(
                            "com.qxotic.jinfer.models.parakeet.ParakeetProvider",
                            "com.qxotic:jinfer-parakeet",
                            List.of("parakeet")));

    private static final List<String> KNOWN_PROVIDER_CLASSES =
            KNOWN_PORTS.stream().map(Port::providerClass).toList();

    private static final List<ModelProvider> PROVIDERS = discover();

    /**
     * ServiceLoader first - the contract. When it finds NOTHING, the likeliest cause is a shaded
     * jar built without merging {@code META-INF/services} (the provider CLASSES survive shading;
     * only the registration files get dropped), so fall back to the known class names and warn: the
     * setup works, but the build should add the transformer before relocation breaks it too.
     */
    private static List<ModelProvider> discover() {
        List<ModelProvider> loaded =
                ServiceLoader.load(ModelProvider.class).stream()
                        .map(ServiceLoader.Provider::get)
                        .toList();
        if (!loaded.isEmpty()) return loaded;
        List<ModelProvider> recovered = new ArrayList<>();
        for (String name : KNOWN_PROVIDER_CLASSES) {
            try {
                recovered.add(
                        (ModelProvider) Class.forName(name).getDeclaredConstructor().newInstance());
            } catch (ReflectiveOperationException | LinkageError absent) {
                // not on this classpath - fine, the list is a superset
            }
        }
        if (!recovered.isEmpty()) {
            LOG.log(
                    System.Logger.Level.WARNING,
                    "ServiceLoader found no model providers but {0} provider class(es) are"
                            + " present - your build likely shades jinfer without merging"
                            + " META-INF/services (Maven Shade: ServicesResourceTransformer)."
                            + " Recovered them reflectively; fix the build, this fallback cannot"
                            + " see third-party providers.",
                    recovered.size());
        }
        return List.copyOf(recovered);
    }

    /** Package-visible for the drift test: the fallback list must cover every classpath port. */
    static List<String> knownProviderClasses() {
        return KNOWN_PROVIDER_CLASSES;
    }

    /**
     * The name a model goes by: its file name without {@code .gguf} and without a split's {@code
     * -00001-of-00003}.
     */
    public static String name(Path path) {
        return path.getFileName().toString().replaceFirst("(?i)(-\\d{5}-of-\\d{5})?\\.gguf$", "");
    }

    /**
     * Loads {@code path}. Weights map into {@code arena}: who provides the arena owns the weights'
     * lifetime ({@code ofAuto} = GC-managed, {@code global} = process, {@code ofShared} =
     * deterministic - it must outlive every model sharing the weights).
     *
     * <p><b>A confined arena is refused, even with one worker thread.</b> See the memory-safety
     * contract on {@link Arenas}.
     */
    public static LoadedModel<?> load(Path path, Arena arena) throws IOException {
        return load(path, arena, Map.of(), null);
    }

    /**
     * Load with COMPANIONS, keyed by capability name - {@code "media"} for a projector. What a
     * companion IS - the four laws - lives on {@link ModelProvider#companionFiles()}. Values are
     * PATHS to single FILES, never references: resolving a reference is a downloader's job, done
     * before this call, so no library load ever touches the network.
     */
    public static LoadedModel<?> load(Path path, Arena arena, Map<String, Path> companions)
            throws IOException {
        return load(path, arena, companions, null);
    }

    /**
     * As {@link #load(Path, Arena, Map)} with the caller's OWN tokenizer instead of the one the
     * GGUF describes - a patched pre-tokenizer, or one built ahead of time so the load skips the
     * vocab/merges/regex build. Null means the GGUF's own; a supplied tokenizer must keep the
     * GGUF's token-id space ({@link #requireSameIdSpace}), because the embedding table and the
     * stop-token ids are indexed by id.
     */
    public static LoadedModel<?> load(
            Path path, Arena arena, Map<String, Path> companions, Tokenizer tokenizer)
            throws IOException {
        return load(path, null, arena, companions, tokenizer);
    }

    /**
     * As {@link #load(Path, Arena, Map, Tokenizer)} with an already-parsed {@link GGUF} header
     * (e.g. from an AOT preload). When {@code preloaded} is non-null, the GGUF header is not
     * re-parsed from disk while tensors are still mapped from {@code path}.
     */
    public static LoadedModel<?> load(
            Path path,
            GGUF preloaded,
            Arena arena,
            Map<String, Path> companions,
            Tokenizer tokenizer)
            throws IOException {
        Map<String, Path> attached = companions == null ? Map.of() : Map.copyOf(companions);
        return open(
                path,
                preloaded,
                attached,
                tokenizer,
                (provider, fc, gguf, file) ->
                        companionSeeded(
                                sampled(
                                        provider.loadLanguage(
                                                gguf, file, arena, attached, tokenizer),
                                        gguf),
                                attached));
    }

    /**
     * Loads an EMBEDDING model (a retrieval checkpoint, told apart from a generative one by its own
     * metadata) through the same architecture dispatch as {@link #load}.
     */
    public static LoadedEmbedder<?> loadEmbedder(Path path, Arena arena) throws IOException {
        return loadEmbedder(path, arena, null);
    }

    /**
     * As {@link #loadEmbedder(Path, Arena)} with a caller-supplied tokenizer. Null means the GGUF's
     * own; a supplied tokenizer must keep its token-id space.
     */
    public static LoadedEmbedder<?> loadEmbedder(Path path, Arena arena, Tokenizer tokenizer)
            throws IOException {
        return loadEmbedder(path, arena, Map.of(), tokenizer);
    }

    /**
     * As {@link #loadEmbedder(Path, Arena, Tokenizer)} with COMPANIONS - {@code "media"} for a
     * projector, whose inputs {@link LoadedEmbedder#embed} then takes - on the terms of {@link
     * #load(Path, Arena, Map)}.
     */
    public static LoadedEmbedder<?> loadEmbedder(
            Path path, Arena arena, Map<String, Path> companions, Tokenizer tokenizer)
            throws IOException {
        Map<String, Path> attached = Map.copyOf(companions);
        return open(
                path,
                attached,
                tokenizer,
                (provider, fc, gguf, file) -> {
                    requireRetrieval(provider, gguf, file, ModelProvider.Retrieval.EMBEDDING);
                    return provider.loadEmbedder(gguf, file, arena, attached, tokenizer);
                });
    }

    /** Loads a RERANKER - the backbone plus the family's scoring recipe. */
    public static LoadedReranker<?> loadReranker(Path path, Arena arena) throws IOException {
        return loadReranker(path, arena, null);
    }

    /**
     * As {@link #loadReranker(Path, Arena)} with a caller-supplied tokenizer. Null means the GGUF's
     * own; a supplied tokenizer must keep its token-id space.
     */
    public static LoadedReranker<?> loadReranker(Path path, Arena arena, Tokenizer tokenizer)
            throws IOException {
        return open(
                path,
                Map.of(),
                tokenizer,
                (provider, fc, gguf, file) -> {
                    requireRetrieval(provider, gguf, file, ModelProvider.Retrieval.RERANKING);
                    return provider.loadReranker(gguf, file, arena, tokenizer);
                });
    }

    /**
     * A checkpoint whose header names the OTHER retrieval face is refused before any weight is
     * read: one family's embedder and reranker share an architecture, and loaded through the wrong
     * face they produce numbers without meaning, not an error. A header that says nothing loads.
     */
    private static void requireRetrieval(
            ModelProvider provider, GGUF gguf, Path path, ModelProvider.Retrieval wanted) {
        Optional<ModelProvider.Retrieval> face = provider.retrieval(gguf);
        if (face.isEmpty() || face.get() == wanted) return;
        String is =
                wanted == ModelProvider.Retrieval.EMBEDDING
                        ? " is a reranker, not an embedder: rerank with Models.loadReranker"
                        : " is an embedder, not a reranker: embed with Models.loadEmbedder";
        throw new ModelProvider.IncompatibleModelException(path.getFileName() + is);
    }

    /**
     * Loads a DECISION model: a checkpoint trained to answer typed questions about a state with
     * probabilities (Liquid d1). A chat model is not one.
     */
    public static DecisionModel loadDecisionModel(Path path, Arena arena) throws IOException {
        return loadDecisionModel(path, arena, Map.of());
    }

    /**
     * As {@link #loadDecisionModel(Path, Arena)} with the model's companion files by role: {@code
     * "media"} names the towers a model reads pictures, sound and video through.
     */
    public static DecisionModel loadDecisionModel(
            Path path, Arena arena, Map<String, Path> companions) throws IOException {
        return loadDecisionModel(path, arena, companions, null);
    }

    /**
     * As {@link #loadDecisionModel(Path, Arena, Map)} with a caller-supplied tokenizer. Null means
     * the GGUF's own; a supplied tokenizer must keep its token-id space.
     */
    public static DecisionModel loadDecisionModel(
            Path path, Arena arena, Map<String, Path> companions, Tokenizer tokenizer)
            throws IOException {
        Map<String, Path> attached = Map.copyOf(companions);
        return open(
                path,
                attached,
                tokenizer,
                (provider, fc, gguf, file) ->
                        provider.loadDecisionModel(gguf, file, arena, attached, tokenizer));
    }

    /** Loads a SPEECH model at the port's own defaults. */
    public static SpeechSynthesisModel<?, ?, ?> loadSpeech(Path path, Arena arena)
            throws IOException {
        return loadSpeech(path, arena, Map.of());
    }

    /**
     * As {@link #loadSpeech(Path, Arena)} with COMPANIONS - {@code "lexicon"} for a pronunciation
     * lexicon. A port's own discovery (a lexicon beside the GGUF, then the classpath, then an
     * external tool) remains the DEFAULT; naming one here overrides that ladder rather than
     * extending it.
     */
    public static SpeechSynthesisModel<?, ?, ?> loadSpeech(
            Path path, Arena arena, Map<String, Path> companions) throws IOException {
        Map<String, Path> attached = Map.copyOf(companions);
        return open(
                path,
                attached,
                null,
                (provider, fc, gguf, file) -> provider.loadSpeech(fc, gguf, file, arena, attached));
    }

    /**
     * Loads a speech model whose GGUF is embedded in {@code channel} at {@code [baseOffset,
     * baseOffset + byteSize)} - an entry of a self-archive. {@code gguf} is that entry's header as
     * parsed from its own first byte; {@code path} is the enclosing file, which names the model and
     * is where a port looks for a sibling file.
     */
    public static SpeechSynthesisModel<?, ?, ?> loadSpeech(
            FileChannel channel,
            GGUF gguf,
            long baseOffset,
            long byteSize,
            Path path,
            Arena arena,
            Map<String, Path> companions)
            throws IOException {
        if (baseOffset < 0 || byteSize < 0 || baseOffset > channel.size() - byteSize)
            throw new IllegalArgumentException(
                    "invalid embedded model range: " + baseOffset + " + " + byteSize);
        if (metadataLong(gguf, "split.count") > 1)
            throw new UnsupportedOperationException(
                    "the embedded GGUF is one part of a split: embed the model as one file");
        ModelLoader.requireComplete(gguf, byteSize, "embedded GGUF");
        Map<String, Path> attached = Map.copyOf(companions);
        ModelProvider provider = provider(gguf);
        requireAccepted(provider, gguf, attached.keySet());
        return provider.loadSpeech(channel, gguf.at(baseOffset), path, arena, attached);
    }

    /** Loads a TRANSCRIPTION (speech-to-text) model at the port's own defaults. */
    public static TranscriptionModel<?, ?, ?> loadTranscription(Path path, Arena arena)
            throws IOException {
        return loadTranscription(path, arena, Map.of());
    }

    /** As {@link #loadTranscription(Path, Arena)} with COMPANIONS, named as the port declares. */
    public static TranscriptionModel<?, ?, ?> loadTranscription(
            Path path, Arena arena, Map<String, Path> companions) throws IOException {
        Map<String, Path> attached = Map.copyOf(companions);
        return open(
                path,
                attached,
                null,
                (provider, fc, gguf, file) ->
                        provider.loadTranscription(gguf, file, arena, attached));
    }

    /**
     * The capabilities {@code path}'s architecture can gain from a companion, and the filename that
     * carries each - the GGUF header only, no weights. A caller uses it to reject a capability this
     * architecture does not have BEFORE fetching anything for it.
     */
    public static Map<String, String> companionFiles(Path path) throws IOException {
        return open(path, Map.of(), null, (provider, fc, gguf, file) -> provider.companionFiles());
    }

    /**
     * As {@link #companionFiles(Path)} over an ALREADY-PARSED header - the AOT preload's bypass, so
     * a baked model is not re-parsed just to validate a {@code --with} flag.
     */
    public static Map<String, String> companionFiles(GGUF gguf) {
        return provider(gguf).companionFiles();
    }

    /**
     * Whether {@code path} is an embedding or a reranking checkpoint - the GGUF header only, no
     * weights - or empty when it is neither, or its header does not say. A caller that serves
     * whatever model it is given asks this before loading, so the weights load once, through the
     * right one of {@link #loadEmbedder} and {@link #loadReranker}.
     */
    public static Optional<ModelProvider.Retrieval> retrieval(Path path) throws IOException {
        return open(path, Map.of(), null, (provider, fc, gguf, file) -> provider.retrieval(gguf));
    }

    /**
     * The architectures the classpath's ports claim (sorted) - what {@link #load} can dispatch. For
     * tooling and startup banners.
     */
    public static SortedSet<String> supportedArchitectures() {
        TreeSet<String> archs = new TreeSet<>();
        for (ModelProvider p : PROVIDERS) archs.addAll(p.architectures());
        return archs;
    }

    private interface Load<T> {
        T apply(ModelProvider provider, FileChannel fc, GGUF gguf, Path file) throws IOException;
    }

    /**
     * Opens {@code path}, reads the GGUF header, selects the provider, checks the attached
     * companions against what it offers and the tokenizer override against the GGUF's id space,
     * then hands everything to {@code load}.
     */
    private static <T> T open(
            Path path, Map<String, Path> companions, Tokenizer tokenizer, Load<T> load)
            throws IOException {
        return open(path, null, companions, tokenizer, load);
    }

    private static <T> T open(
            Path given,
            GGUF preloaded,
            Map<String, Path> companions,
            Tokenizer tokenizer,
            Load<T> load)
            throws IOException {
        Path path = GGUF.splitPaths(given).getFirst();
        // the absolute path: a relative one or an unexpanded ~ shows where it was looked for
        String file = path.toAbsolutePath().toString();
        if (Files.isDirectory(path))
            throw new FileSystemException(file, null, "a directory, not a GGUF model file");
        if (!Files.exists(path)) throw new NoSuchFileException(file, null, "model file not found");
        try (FileChannel fc = FileChannel.open(path, StandardOpenOption.READ)) {
            GGUF gguf;
            if (preloaded != null
                    && path.equals(given)) { // a later part's header is not the model's
                gguf = preloaded;
            } else {
                fc.position(0L);
                try {
                    gguf =
                            GGUF.read(
                                    Channels.newChannel(
                                            new BufferedInputStream(
                                                    Channels.newInputStream(fc), 1 << 20)));
                } catch (GGUFFormatException | EOFException e) {
                    throw new IllegalArgumentException(unreadable(path, fc, e), e);
                }
            }
            ModelProvider provider = provider(gguf);
            requireAccepted(provider, gguf, companions.keySet());
            if (tokenizer != null) requireSameIdSpace(gguf, tokenizer);
            return load.apply(provider, fc, gguf, path);
        }
    }

    /**
     * Why a GGUF header did not parse: without the magic the file is some other format; cut short,
     * an unfinished download; otherwise the parser's detail says why (a damaged file, a newer
     * format version, an unknown type).
     */
    private static String unreadable(Path path, FileChannel fc, Exception failure)
            throws IOException {
        ByteBuffer magic = ByteBuffer.allocate(4);
        while (magic.hasRemaining() && fc.read(magic, magic.position()) > 0) {}
        if (!magic.hasRemaining()
                && new String(magic.array(), StandardCharsets.US_ASCII).equals("GGUF"))
            return failure instanceof EOFException
                    ? path
                            + " ends inside its GGUF header: an unfinished download, so fetch it"
                            + " again"
                    : path + " cannot be read as GGUF: " + failure.getMessage();
        return path
                + " is not a GGUF model file; convert a Hugging Face checkpoint (safetensors,"
                + " PyTorch) with llama.cpp's convert_hf_to_gguf.py";
    }

    /**
     * The provider for {@code arch} among {@code providers}, or null: highest {@link
     * ModelProvider#priority()} wins (a third-party override REPLACES a bundled port by declaring a
     * higher value); equal priorities resolve deterministically by class name - never by classpath
     * order - and warn, so an accidental duplicate is visible without breaking the
     * deliberate-override case. Package-visible for its unit test.
     */
    static ModelProvider select(List<ModelProvider> providers, String arch) {
        ModelProvider best = null;
        ModelProvider contender = null; // an equal-priority rival of best, for the warning
        for (ModelProvider p : providers) {
            if (!p.architectures().contains(arch)) continue;
            if (best == null) {
                best = p;
            } else if (p.priority() > best.priority()) {
                best = p;
                contender = null;
            } else if (p.priority() == best.priority()) {
                // deterministic tie-break: class name order, not jar order
                if (p.getClass().getName().compareTo(best.getClass().getName()) < 0) {
                    contender = best;
                    best = p;
                } else {
                    contender = p;
                }
            }
        }
        if (contender != null) {
            LOG.log(
                    System.Logger.Level.WARNING,
                    "architecture ''{0}'' is claimed by both {1} (selected, deterministic by"
                            + " class name) and {2} at equal priority - override"
                            + " ModelProvider.priority() on the one that should win",
                    arch,
                    best.getClass().getName(),
                    contender.getClass().getName());
        }
        return best;
    }

    /**
     * The diagnostics table's answer for {@code arch}, or null: the LONGEST matching key wins, so
     * {@code qwen35moe} names qwen35, not qwen3 - deterministic, not the map's per-run hash order.
     */
    static String artifactFor(String arch) {
        String bestKey = null;
        String bestArtifact = null;
        for (Port port : KNOWN_PORTS) {
            for (String prefix : port.archPrefixes()) {
                if (arch.startsWith(prefix)
                        && (bestKey == null || prefix.length() > bestKey.length())) {
                    bestKey = prefix;
                    bestArtifact = port.artifact();
                }
            }
        }
        return bestArtifact;
    }

    /** A numeric metadata value whatever its GGUF width (split.* is UINT16 in the wild). */
    private static long metadataLong(GGUF gguf, String key) {
        if (!gguf.containsKey(key)) return 0;
        Object v = gguf.getValue(Object.class, key);
        return v instanceof Number n ? n.longValue() : 0;
    }

    /** The port claiming the GGUF's architecture; throws a REMEDY-naming error when none does. */
    private static ModelProvider provider(GGUF gguf) {
        String arch = gguf.getString("general.architecture");
        if (arch == null)
            throw new IllegalArgumentException(
                    "the GGUF carries no general.architecture, so it is not a model (a projector,"
                            + " voice or tokenizer file?)");
        ModelProvider selected = select(PROVIDERS, arch);
        if (selected != null) return selected;
        String artifact = artifactFor(arch);
        if (PROVIDERS.isEmpty()) {
            throw new IllegalArgumentException(
                    "no model providers on the classpath. This GGUF needs architecture '"
                            + arch
                            + "': add "
                            + (artifact != null
                                    ? artifact
                                    : "the com.qxotic:jinfer-* artifact that supports it")
                            + ". (Shading jinfer into one jar? merge META-INF/services - Maven"
                            + " Shade's ServicesResourceTransformer - or ServiceLoader finds"
                            + " nothing.)");
        }
        SortedSet<String> here = supportedArchitectures();
        throw new IllegalArgumentException(
                "no provider for architecture '"
                        + arch
                        + "'"
                        + (artifact != null
                                ? " on the classpath - add " + artifact
                                : " on the classpath, and none ships with this jinfer version"
                                        + " (a newer jinfer, or a third-party ModelProvider,"
                                        + " may support it)")
                        + ". Supported architectures: "
                        + (here.isEmpty()
                                ? PROVIDERS.size() + " provider(s), none enumerated"
                                : here));
    }

    /** A companion this architecture does not have is a mistake, not something to ignore. */
    private static void requireAccepted(
            ModelProvider provider, GGUF gguf, Set<String> capabilities) {
        Map<String, String> accepted = provider.companionFiles();
        for (String capability : capabilities) {
            if (!accepted.containsKey(capability)) {
                throw new IllegalArgumentException(
                        "'"
                                + gguf.getString("general.architecture")
                                + "' has no '"
                                + capability
                                + "' capability. It offers: "
                                + (accepted.isEmpty() ? "none" : new TreeSet<>(accepted.keySet())));
            }
        }
    }

    /**
     * A supplied tokenizer must cover the GGUF's exact token-id space: token ids index the
     * embedding table and the stop-token ids.
     */
    static void requireSameIdSpace(GGUF gguf, Tokenizer tokenizer) {
        if (!gguf.containsKey("tokenizer.ggml.tokens")) {
            return; // no vocabulary in the header: nothing checkable
        }
        String[] tokens = gguf.getValue(String[].class, "tokenizer.ggml.tokens");
        if (tokenizer.vocabulary().size() != tokens.length) {
            throw new IllegalArgumentException(
                    "the supplied tokenizer has "
                            + tokenizer.vocabulary().size()
                            + " tokens but this GGUF's vocabulary has "
                            + tokens.length
                            + " - token ids index the embedding table, so this tokenizer cannot"
                            + " serve this model");
        }
    }

    /**
     * Attaches the effective sampling recommendations: the GGUF's {@code general.sampling.*} where
     * present, falling back to the port's model-author recommendation, if it declared one.
     */
    private static <S extends ContextState> LoadedModel<S> sampled(
            LoadedModel<S> loaded, GGUF gguf) {
        return new LoadedModel<>(
                loaded.model(),
                loaded.tokenizer(),
                loaded.chatTemplateSource(),
                loaded.stopTokens(),
                loaded.seed(),
                loaded.template(),
                LoadedModel.SamplingDefaults.fromGGUF(gguf)
                        .withFallback(loaded.samplingDefaults()));
    }

    /** Leads every composed cache identity, so the shape of one is greppable and versioned. */
    private static final String CACHE_IDENTITY_VERSION = "jinfer-cache/1";

    /**
     * Re-roots the cache seed with EVERY ATTACHED COMPANION, and - per modality the model actually
     * projects - that modality's decoder and preprocessing plan. Media blocks are content-keyed by
     * their SOURCE bytes, so everything standing between those bytes and the stored KV belongs in
     * the key space: a different projector, or a decoder that turns the same JPEG into different
     * pixels, must never be served blocks cached under the old one.
     *
     * <p>A load that projects no media folds NO decoder in, deliberately. A JVM resolves the
     * platform decoders and a native image resolves ffmpeg, so folding one in unconditionally would
     * partition a text-only artifact by the build that wrote it - a cache built with jbang could
     * never be read by the shipped binary, for a difference that cannot reach its blocks.
     */
    static <S extends ContextState> LoadedModel<S> companionSeeded(
            LoadedModel<S> loaded, Map<String, Path> companions) {
        if (companions.isEmpty()) {
            return loaded;
        }
        // sorted, so the identity does not depend on the order a caller listed them in
        StringBuilder identity =
                new StringBuilder(CACHE_IDENTITY_VERSION)
                        .append(" model=")
                        .append(loaded.seed().value());
        for (var companion : new TreeMap<>(companions).entrySet()) {
            identity.append(" companion:")
                    .append(companion.getKey())
                    .append('=')
                    .append(modelSeed(companion.getValue()).value());
        }
        if (loaded.model() instanceof Multimodal mm) {
            mm.projector(Media.Image.class)
                    .ifPresent(
                            projector ->
                                    identity.append(" imageDecoder=")
                                            .append(ImageCodec.decoder().name())
                                            .append(" imagePlan=\"")
                                            .append(projector.planId())
                                            .append('"'));
            mm.projector(Media.Audio.class)
                    .ifPresent(
                            projector ->
                                    identity.append(" audioDecoder=")
                                            .append(AudioCodec.decoder().name())
                                            .append(" audioPlan=\"")
                                            .append(projector.planId())
                                            .append('"'));
        }
        return new LoadedModel<>(
                loaded.model(),
                loaded.tokenizer(),
                loaded.chatTemplateSource(),
                loaded.stopTokens(),
                new ContentKey(identity.toString()),
                loaded.template(),
                loaded.samplingDefaults());
    }

    /**
     * A bounded model-file fingerprint for cache compatibility: size plus five evenly distributed 1
     * MiB samples. Files up to 1 MiB are hashed in full; larger files require at most 5 MiB of I/O.
     * This detects changes in sampled regions, not arbitrary mutations elsewhere in the file. For a
     * split GGUF, every part is hashed in order.
     */
    public static ContentKey modelSeed(Path gguf) {
        List<Path> parts = GGUF.splitPaths(gguf);
        if (parts.size() == 1) {
            try (var ch = FileChannel.open(parts.getFirst(), StandardOpenOption.READ)) {
                return modelSeed(ch);
            } catch (IOException e) {
                throw new IllegalStateException("modelSeed(" + gguf + ")", e);
            }
        }
        try {
            MessageDigest d = sha256();
            d.update(SPLIT_SEED_DOMAIN);
            d.update(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(0, parts.size()));
            for (Path part : parts) {
                try (var ch = FileChannel.open(part, StandardOpenOption.READ)) {
                    d.update(modelSeed(ch).digestBytes());
                }
            }
            return new ContentKey("sha256:" + HexFormat.of().formatHex(d.digest()));
        } catch (IOException e) {
            throw new IllegalStateException("modelSeed(" + gguf + ")", e);
        }
    }

    /** As {@link #modelSeed(Path)} on an already-open channel (positional reads). */
    public static ContentKey modelSeed(FileChannel ch) {
        try {
            MessageDigest d = sha256();
            long size = ch.size();
            d.update(MODEL_SEED_DOMAIN);
            d.update(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(0, size));
            int window = (int) Math.min(MODEL_SEED_SAMPLE_BYTES, size);
            ByteBuffer buf = ByteBuffer.allocate(window);
            int samples = size <= MODEL_SEED_SAMPLE_BYTES ? 1 : MODEL_SEED_SAMPLES;
            long span = size - window;
            long step = samples == 1 ? 0 : span / (samples - 1);
            for (int i = 0; i < samples; i++) {
                long pos = i == samples - 1 ? span : step * i;
                d.update(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(0, pos));
                buf.clear();
                readFully(ch, buf, pos);
                buf.flip();
                d.update(buf);
            }
            return new ContentKey("sha256:" + HexFormat.of().formatHex(d.digest()));
        } catch (IOException e) {
            throw new IllegalStateException("modelSeed(channel)", e);
        }
    }

    private static void readFully(FileChannel ch, ByteBuffer buf, long pos) throws IOException {
        while (buf.hasRemaining()) {
            int read = ch.read(buf, pos);
            if (read < 0) throw new EOFException("file ends at byte " + pos);
            if (read == 0) throw new IOException("read made no progress at byte " + pos);
            pos += read;
        }
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new AssertionError(e);
        }
    }
}
