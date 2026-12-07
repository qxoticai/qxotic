package com.qxotic.jinfer.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGUF;
import java.io.IOException;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The preload's matching policy: a hit must be PROVEN (size, then the header digest), and every
 * kind of miss - wrong size, same-size different-bytes - must fall back to null, never to a wrong
 * entry. The entries here carry no GGUF or tokenizer: match() must not need them.
 */
final class AOTTest {

    /** An entry as preload() would bake it for {@code file}, treating the whole file as header. */
    private static AOT.PreloadedFile entryFor(Path file) throws IOException {
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
            return new AOT.PreloadedFile(
                    file.getFileName().toString(),
                    channel.size(),
                    channel.size(),
                    AOT.headerSha256(channel, channel.size()),
                    null,
                    null);
        }
    }

    @Test
    void aByteIdenticalFileMatchesWhateverItIsCalled(@TempDir Path dir) throws IOException {
        Path original = Files.writeString(dir.resolve("model.gguf"), "the same weights");
        AOT.PreloadedFile entry = entryFor(original);
        Path renamed = Files.copy(original, dir.resolve("renamed-elsewhere.bin"));

        assertSame(entry, AOT.match(List.of(entry), original));
        assertSame(entry, AOT.match(List.of(entry), renamed), "content is the identity, not name");
    }

    @Test
    void aDifferentSizeMisses(@TempDir Path dir) throws IOException {
        AOT.PreloadedFile entry = entryFor(Files.writeString(dir.resolve("model.gguf"), "weights"));
        Path swapped = Files.writeString(dir.resolve("model2.gguf"), "different length here");

        assertNull(AOT.match(List.of(entry), swapped));
    }

    @Test
    void sameSizeDifferentBytesIsCaughtByTheDigests(@TempDir Path dir) throws IOException {
        AOT.PreloadedFile entry =
                entryFor(Files.writeString(dir.resolve("model.gguf"), "the same weights"));
        Path impostor = Files.writeString(dir.resolve("impostor.gguf"), "the SAME weights");

        assertNotNull(
                AOT.match(List.of(entry), dir.resolve("model.gguf")), "sanity: real file hits");
        assertNull(
                AOT.match(List.of(entry), impostor),
                "equal size must not be enough - the header bytes differ");
    }

    @Test
    void aSizeTieIsSettledByContent(@TempDir Path dir) throws IOException {
        Path a = Files.writeString(dir.resolve("a.gguf"), "sixteen bytes ok");
        Path b = Files.writeString(dir.resolve("b.gguf"), "also 16 bytes ok");
        List<AOT.PreloadedFile> tied = List.of(entryFor(a), entryFor(b));

        assertSame(tied.get(0), AOT.match(tied, a));
        assertSame(tied.get(1), AOT.match(tied, b));
    }

    @Test
    void anUnreadableOrMissingFileMisses(@TempDir Path dir) throws IOException {
        AOT.PreloadedFile entry = entryFor(Files.writeString(dir.resolve("model.gguf"), "weights"));

        assertNull(AOT.match(List.of(entry), dir.resolve("no-such-file.gguf")));
    }

    @Test
    void preloadRejectsMissingFilesAndModelsWithoutVocabulary(@TempDir Path dir) throws Exception {
        assertEquals(List.of(), AOT.preload(""));
        assertThrows(
                IllegalArgumentException.class,
                () -> AOT.preload(dir.resolve("missing.gguf").toString()));
        Path file = dir.resolve("speech.gguf");
        GGUF.write(
                Builder.newBuilder().putString("general.architecture", "cli_test_speech").build(),
                file);
        var error =
                assertThrows(IllegalArgumentException.class, () -> AOT.preload(file.toString()));
        assertTrue(error.getMessage().contains("no vocabulary"));
    }

    @Test
    void shaMismatchAndTruncatedHeaderBothFallBack(@TempDir Path dir) throws Exception {
        Path file = Files.writeString(dir.resolve("model.gguf"), "weights");
        AOT.PreloadedFile actual = entryFor(file);
        var differentSha =
                new AOT.PreloadedFile(
                        actual.fileName(),
                        actual.fileSize(),
                        actual.headerLength(),
                        "0".repeat(64),
                        null,
                        null);
        assertNull(AOT.match(List.of(differentSha), file), "stale metadata is never selected");
        var truncated =
                new AOT.PreloadedFile(
                        actual.fileName(),
                        actual.fileSize(),
                        actual.headerLength() + 1,
                        actual.headerSha256(),
                        null,
                        null);
        assertNull(AOT.match(List.of(truncated), file));
        Files.writeString(file, "new and longer weights");
        assertNull(AOT.match(List.of(actual), file), "same filename is not an identity");
    }

    @Test
    void tokenizerFromWrapsCorruptGgufAsIllegalArgument(@TempDir Path dir) throws Exception {
        Path corrupt = Files.writeString(dir.resolve("corrupt.gguf"), "NOT_A_GGUF_HEADER_AT_ALL");
        IllegalArgumentException err =
                assertThrows(IllegalArgumentException.class, () -> AOT.tokenizerFrom(corrupt));
        assertTrue(err.getMessage().contains("cannot load tokenizer"), err.getMessage());
    }

    @Test
    void splitSecondPartResolvesPartOneForPreloadMatchAndTokenizer(@TempDir Path dir)
            throws Exception {
        Path part1 = dir.resolve("model-00001-of-00002.gguf");
        Path part2 = dir.resolve("model-00002-of-00002.gguf");
        GGUF.write(
                Builder.newBuilder()
                        .putString("general.architecture", "llama")
                        .putString("tokenizer.ggml.model", "llama")
                        .putString("tokenizer.ggml.pre", "default")
                        .putArrayOfString("tokenizer.ggml.tokens", new String[] {"<unk>", "hi"})
                        .putArrayOfFloat("tokenizer.ggml.scores", new float[] {0f, 0f})
                        .putArrayOfInteger("tokenizer.ggml.token_type", new int[] {2, 1})
                        .build(),
                part1);
        GGUF.write(Builder.newBuilder().build(), part2);

        List<AOT.PreloadedFile> baked = AOT.preload(part2.toString());
        assertEquals(1, baked.size());
        assertEquals(part1.getFileName().toString(), baked.getFirst().fileName());
        assertSame(baked.getFirst(), AOT.match(baked, part2));
        assertEquals(2, AOT.tokenizerFrom(part2).vocabulary().size());
    }
}
