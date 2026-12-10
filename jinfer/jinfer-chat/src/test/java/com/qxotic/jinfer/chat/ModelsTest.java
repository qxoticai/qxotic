package com.qxotic.jinfer.chat;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertIterableEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.codecs.ImageCodec;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.Vocabulary;
import java.lang.foreign.Arena;
import java.lang.reflect.Proxy;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.security.MessageDigest;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Consumer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.io.TempDir;

class ModelsTest {

    private static ModelProvider provider(int priority, String... archs) {
        Set<String> claimed = Set.of(archs);
        return new ModelProvider() {
            @Override
            public Set<String> architectures() {
                return claimed;
            }

            @Override
            public int priority() {
                return priority;
            }
        };
    }

    @Test
    void aModelIsNamedWithoutItsExtensionOrItsSplitPart() {
        assertEquals("LFM2.5-350M-Q8_0", Models.name(Path.of("/models/LFM2.5-350M-Q8_0.gguf")));
        assertEquals("Qwen4-Q4_K_M", Models.name(Path.of("Qwen4-Q4_K_M-00002-of-00003.gguf")));
        assertEquals("tdt-0.6b-v3-q8_0", Models.name(Path.of("tdt-0.6b-v3-q8_0.GGUF")));
        assertEquals("weights.bin", Models.name(Path.of("weights.bin")));
    }

    @Test
    void theLongestArtifactPrefixWins() {
        assertEquals("com.qxotic:jinfer-qwen35", Models.artifactFor("qwen35moe"));
        assertEquals("com.qxotic:jinfer-qwen35", Models.artifactFor("qwen35"));
        assertEquals("com.qxotic:jinfer-qwen4exp", Models.artifactFor("qwen4exp"));
        assertEquals("com.qxotic:jinfer-lfm3", Models.artifactFor("lfm3"));
        assertEquals("com.qxotic:jinfer-lfm2", Models.artifactFor("lfm2"));
        assertEquals("com.qxotic:jinfer-qwen3", Models.artifactFor("qwen3moe"));
        assertEquals("com.qxotic:jinfer-nanbeige", Models.artifactFor("nanbeige"));
        assertNull(Models.artifactFor("unknownarch"));
    }

    @Test
    void loadWithPreloadedGgufSkipsHeaderReparse(@TempDir Path dir) throws Exception {
        Path placeholder = Files.writeString(dir.resolve("baked.gguf"), "not-gguf-bytes");
        GGUF preloaded =
                Builder.newBuilder().putString("general.architecture", "nonexistent_aot").build();
        try (Arena arena = Arena.ofShared()) {
            IllegalArgumentException err =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> Models.load(placeholder, preloaded, arena, null, null));
            assertTrue(err.getMessage().contains("nonexistent_aot"), err.getMessage());
        }
    }

    @Test
    void selectHonorsPriorityAndIgnoresNonSupporters() {
        ModelProvider low = provider(0, "llama");
        ModelProvider high = provider(5, "llama");
        ModelProvider other = provider(9, "qwen35");

        assertSame(high, Models.select(List.of(low, high, other), "llama"));
        assertSame(low, Models.select(List.of(low, other), "llama"));
        assertNull(Models.select(List.of(low), "gemma4"));
    }

    @Test
    void selectBreaksEqualPriorityTiesDeterministically() {
        // two DISTINCT classes at equal priority: the class-name order decides, and list order
        // must not
        ModelProvider a = new AlphaProvider();
        ModelProvider z = new ZetaProvider();
        ModelProvider first = Models.select(List.of(a, z), "llama");
        assertSame(first, Models.select(List.of(z, a), "llama"));
        assertSame(a, first); // AlphaProvider sorts before ZetaProvider
    }

    private abstract static class NamedProvider implements ModelProvider {
        @Override
        public Set<String> architectures() {
            return Set.of("llama");
        }
    }

    private static final class AlphaProvider extends NamedProvider {}

    private static final class ZetaProvider extends NamedProvider {}

    @Test
    void companionSeedingIsOrderIndependentAndCapabilitySensitive(@TempDir Path dir)
            throws Exception {
        Path media = dir.resolve("mmproj.gguf");
        Path spec = dir.resolve("mtp.gguf");
        Files.write(media, new byte[] {1, 2, 3});
        Files.write(spec, new byte[] {4, 5, 6});

        LoadedModel<?> base = loadedModel(ContentKey.sha256(new byte[] {0}));
        LoadedModel<?> ab = Models.companionSeeded(base, Map.of("media", media, "spec", spec));
        Map<String, Path> reversed = new LinkedHashMap<>();
        reversed.put("spec", spec);
        reversed.put("media", media);
        LoadedModel<?> ba = Models.companionSeeded(base, reversed);

        assertEquals(ab.seed(), ba.seed()); // sorted: listing order is irrelevant
        assertNotEquals(base.seed(), ab.seed()); // companions change the key space
        assertSame(base, Models.companionSeeded(base, Map.of())); // no companions, no re-root

        // The seed is PRINTABLE: the components in canonical order, not a digest of them, so a
        // cache that refuses to open can say what this load is made of. A load that projects no
        // media names the model and the companions and NOTHING else - in particular no media
        // decoder, whose identity differs between a JVM and a native image; folding one in here
        // would partition a text-only artifact by the build that wrote it.
        assertEquals(
                "jinfer-cache/1 model="
                        + base.seed()
                        + " companion:media="
                        + Models.modelSeed(media)
                        + " companion:spec="
                        + Models.modelSeed(spec),
                ab.seed().value());
        // and the digest an artifact stores is the line's SHA-256, reproducible by hand
        assertArrayEquals(
                MessageDigest.getInstance("SHA-256")
                        .digest(ab.seed().value().getBytes(StandardCharsets.UTF_8)),
                ab.seed().digestBytes());
    }

    @Test
    void aMediaLoadNamesTheDecoderAndPlanOfEachModalityItProjects(@TempDir Path dir)
            throws Exception {
        Path media = dir.resolve("mmproj.gguf");
        Files.write(media, new byte[] {1, 2, 3});
        LoadedModel<?> base = multimodalModel(ContentKey.sha256(new byte[] {0}), "tiles=4 pos=16");

        String identity = Models.companionSeeded(base, Map.of("media", media)).seed().value();

        // the image decoder this JVM resolved, and the plan quoted as ONE field despite its spaces
        assertTrue(
                identity.endsWith(
                        " imageDecoder="
                                + ImageCodec.decoder().name()
                                + " imagePlan=\"tiles=4 pos=16\""),
                identity);
        // no audio projector: no audio decoder in the key space
        assertFalse(identity.contains("audioDecoder"), identity);
    }

    @Test
    void modelSeedIsStableAndContentSensitive(@TempDir Path dir) throws Exception {
        Path a = dir.resolve("a.gguf");
        Files.write(a, new byte[] {1, 2, 3, 4});
        ContentKey first = Models.modelSeed(a);
        assertEquals(first, Models.modelSeed(a));
        Files.write(a, new byte[] {1, 2, 3, 5});
        assertNotEquals(first, Models.modelSeed(a));
        assertTrue(first.value().startsWith("sha256:"));
    }

    @Test
    void modelSeedDetectsChangesInTheMiddleOfLargeFiles(@TempDir Path dir) throws Exception {
        Path model = dir.resolve("large.gguf");
        long size = 16L << 20;
        try (FileChannel channel =
                FileChannel.open(model, StandardOpenOption.CREATE, StandardOpenOption.WRITE)) {
            channel.write(ByteBuffer.wrap(new byte[] {0}), size - 1);
        }

        ContentKey first = Models.modelSeed(model);
        try (FileChannel channel = FileChannel.open(model, StandardOpenOption.WRITE)) {
            channel.write(ByteBuffer.wrap(new byte[] {1}), size / 2);
        }

        assertNotEquals(first, Models.modelSeed(model));
    }

    @Test
    void loadedModelKeepsStopTokenOrderAndOwnership() {
        Set<Integer> source = new LinkedHashSet<>(List.of(5, 2, 9));
        LoadedModel<?> loaded = loadedModel(ContentKey.sha256(new byte[] {0}), source);

        source.add(4);
        assertIterableEquals(List.of(5, 2, 9), loaded.stopTokens());
        assertThrows(UnsupportedOperationException.class, () -> loaded.stopTokens().add(4));
    }

    @Test
    void customChatTemplateSourceIsImmutableAndKeepsOnlyThePromptStart() {
        IntSequence promptStart = IntSequence.of(7, 8);
        ChatTemplate nativeTemplate =
                new ChatTemplate() {
                    @Override
                    public IntSequence promptStart() {
                        return promptStart;
                    }

                    @Override
                    public ReplyState encode(
                            Conversation conversation, int batchCapacity, Consumer<Batch> sink) {
                        return null;
                    }
                };
        LoadedModel<?> base =
                new LoadedModel<>(
                        loadedModel(ContentKey.sha256(new byte[] {0})).model(),
                        tokenizer(0),
                        "original",
                        Set.of(2),
                        ContentKey.sha256(new byte[] {1}),
                        Optional.of(nativeTemplate),
                        LoadedModel.SamplingDefaults.NONE);

        LoadedModel<?> changed = base.withChatTemplateSource("replacement");

        assertEquals("original", base.chatTemplateSource());
        assertSame(nativeTemplate, base.template().orElseThrow());
        assertEquals("replacement", changed.chatTemplateSource());
        ChatTemplate fallback = changed.template().orElseThrow();
        assertEquals(promptStart, fallback.promptStart());
        assertThrows(UnsupportedConversation.class, () -> fallback.encode(null, 1, ignored -> {}));
        assertSame(base.model(), changed.model());
        assertSame(base.tokenizer(), changed.tokenizer());
        assertEquals(base.seed(), changed.seed());
        assertThrows(IllegalArgumentException.class, () -> base.withChatTemplateSource(null));
        assertThrows(IllegalArgumentException.class, () -> base.withChatTemplateSource("  "));
    }

    @Test
    void customChatTemplateDoesNotRetainAnEmptyCodec() {
        LoadedModel<?> base = loadedModel(ContentKey.sha256(new byte[] {0}));

        assertTrue(base.withChatTemplateSource("replacement").template().isEmpty());
    }

    @Test
    void tokenizerOverrideMustKeepTheModelsIdSpace() {
        GGUF gguf =
                Builder.newBuilder()
                        .putArrayOfString("tokenizer.ggml.tokens", new String[] {"a", "b"})
                        .build();

        assertDoesNotThrow(() -> Models.requireSameIdSpace(gguf, tokenizer(2)));
        IllegalArgumentException failure =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> Models.requireSameIdSpace(gguf, tokenizer(1)));
        assertTrue(failure.getMessage().contains("1 tokens"), failure.getMessage());
        assertTrue(failure.getMessage().contains("2"), failure.getMessage());
    }

    @Test
    void providerDefaultsRefuseEveryKindByArchitectureName() {
        ModelProvider speechOnly =
                new ModelProvider() {
                    @Override
                    public Set<String> architectures() {
                        return Set.of("kokoro");
                    }
                };
        GGUF gguf = Builder.newBuilder().putString("general.architecture", "kokoro").build();
        Path none = Path.of("none");

        for (Executable load :
                List.<Executable>of(
                        () -> speechOnly.loadLanguage(gguf, none, null, Map.of(), null),
                        () -> speechOnly.loadEmbedder(gguf, none, null, null),
                        () -> speechOnly.loadReranker(gguf, none, null, null),
                        () -> speechOnly.loadSpeech(null, gguf, none, null, Map.of()))) {
            var refused = assertThrows(ModelProvider.IncompatibleModelException.class, load);
            assertTrue(
                    refused.getMessage().matches("'kokoro' is not an? \\w+ architecture"),
                    refused.getMessage());
        }
        assertEquals(Map.of(), speechOnly.companionFiles());
        assertEquals(0, speechOnly.priority());
    }

    @Test
    void embeddedRangeMustLieInsideTheChannel(@TempDir Path dir) throws Exception {
        GGUF gguf = Builder.newBuilder().putString("general.architecture", "x").build();
        Path file = dir.resolve("archive");
        Files.write(file, new byte[64]);
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
            for (long[] range : new long[][] {{-1, 8}, {8, -1}, {60, 8}}) {
                assertThrows(
                        IllegalArgumentException.class,
                        () ->
                                Models.loadSpeech(
                                        channel,
                                        gguf,
                                        range[0],
                                        range[1],
                                        file,
                                        Arena.global(),
                                        Map.of()));
            }
        }
    }

    @Test
    void rejectsEmbeddedSplitGgufs(@TempDir Path dir) throws Exception {
        GGUF split = Builder.newBuilder().putLong("split.count", 2).putLong("split.no", 0).build();
        Path file = Files.createFile(dir.resolve("archive"));
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
            assertThrows(
                    UnsupportedOperationException.class,
                    () -> Models.loadSpeech(channel, split, 0, 0, file, Arena.global(), Map.of()));
        }
    }

    @Test
    void modelSeedOfSplitChangesWhenLaterPartChanges(@TempDir Path dir) throws Exception {
        Path p1 = Files.writeString(dir.resolve("m-00001-of-00002.gguf"), "header");
        Path p2 = Files.writeString(dir.resolve("m-00002-of-00002.gguf"), "weights-a");
        ContentKey before = Models.modelSeed(p1);
        assertEquals(before, Models.modelSeed(p2));
        Files.writeString(p2, "weights-b");
        assertNotEquals(before, Models.modelSeed(p1));
    }

    private static LoadedModel<?> loadedModel(ContentKey seed) {
        return loadedModel(seed, Set.of());
    }

    /** A model that projects images under {@code imagePlan} and nothing else. */
    private static LoadedModel<?> multimodalModel(ContentKey seed, String imagePlan) {
        MediaProjector<Media.Image> images =
                new MediaProjector<>() {
                    @Override
                    public int positions(Media.Image media) {
                        throw new UnsupportedOperationException();
                    }

                    @Override
                    public void project(
                            Media.Image media, int maxChunkSize, Consumer<MemoryView<?>> sink) {
                        throw new UnsupportedOperationException();
                    }

                    @Override
                    public String planId() {
                        return imagePlan;
                    }
                };
        LanguageModel<?, ?, ?> model =
                (LanguageModel<?, ?, ?>)
                        Proxy.newProxyInstance(
                                ModelsTest.class.getClassLoader(),
                                new Class<?>[] {LanguageModel.class, Multimodal.class},
                                (proxy, method, args) -> {
                                    if (method.getName().equals("projector")) {
                                        return args[0] == Media.Image.class
                                                ? Optional.of(images)
                                                : Optional.empty();
                                    }
                                    throw new UnsupportedOperationException(method.getName());
                                });
        return new LoadedModel<>(
                model,
                tokenizer(0),
                "",
                Set.of(),
                seed,
                Optional.empty(),
                LoadedModel.SamplingDefaults.NONE);
    }

    private static LoadedModel<?> loadedModel(ContentKey seed, Set<Integer> stopTokens) {
        LanguageModel<?, ?, ?> model =
                (LanguageModel<?, ?, ?>)
                        Proxy.newProxyInstance(
                                ModelsTest.class.getClassLoader(),
                                new Class<?>[] {LanguageModel.class},
                                (proxy, method, args) -> {
                                    throw new UnsupportedOperationException();
                                });
        return new LoadedModel<>(
                model,
                tokenizer(0),
                "",
                stopTokens,
                seed,
                Optional.empty(),
                LoadedModel.SamplingDefaults.NONE);
    }

    private static Tokenizer tokenizer(int vocabularySize) {
        Vocabulary vocabulary =
                (Vocabulary)
                        Proxy.newProxyInstance(
                                ModelsTest.class.getClassLoader(),
                                new Class<?>[] {Vocabulary.class},
                                (proxy, method, args) -> {
                                    if (method.getName().equals("size")) return vocabularySize;
                                    throw new UnsupportedOperationException();
                                });
        return (Tokenizer)
                Proxy.newProxyInstance(
                        ModelsTest.class.getClassLoader(),
                        new Class<?>[] {Tokenizer.class},
                        (proxy, method, args) -> {
                            if (method.getName().equals("vocabulary")) return vocabulary;
                            throw new UnsupportedOperationException();
                        });
    }
}
