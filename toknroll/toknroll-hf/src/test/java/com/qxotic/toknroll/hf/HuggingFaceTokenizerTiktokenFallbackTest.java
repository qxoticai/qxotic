package com.qxotic.toknroll.hf;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.fetch.Transport;
import com.qxotic.toknroll.Specials;
import com.qxotic.toknroll.StandardTokenType;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.TokenizerLoadException;
import com.qxotic.toknroll.testkit.TestSystemProperties;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Base64;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class HuggingFaceTokenizerTiktokenFallbackTest {
    private static final String CACHE_ROOT_PROPERTY = TestSystemProperties.ARTIFACT_CACHE_ROOT;

    @TempDir Path tempDir;

    @Test
    void tiktokenFallbackLoadsSpecialTokensFromTokenizerConfig() throws Exception {
        writeHfCacheFile(
                "alice",
                "demo",
                "main",
                "tiktoken.model",
                tiktokenWithBaseBytes(tokenLine("ab", 256), tokenLine("cd", 257)));
        writeHfCacheFile(
                "alice",
                "demo",
                "main",
                "tokenizer_config.json",
                "{\"pat_str\":\"[a-z]+|\\\\s+\",\"added_tokens_decoder\":{\"99\":{\"content\":\"<|end|>\"}}}");

        Tokenizer tokenizer =
                HuggingFaceTokenizerLoader.loadFromTiktokenModel(
                        HuggingFaceTokenizerLoader.SOURCE_HUGGING_FACE,
                        RepositoryArtifactCache.create(tempDir, Transport.offline()),
                        "alice",
                        "demo",
                        "main",
                        false);

        assertArrayEquals(new int[] {256, 32, 257}, tokenizer.encode("ab cd").toArray());
        assertTrue(tokenizer.vocabulary().id("<|end|>") >= 258);
    }

    /** No merge builds "abc" (there is no "ab" and no "bc"), and tiktoken emits it all the same. */
    @Test
    void tiktokenFallbackEmitsAPieceThatIsATokenWhole() throws Exception {
        writeHfCacheFile(
                "erin",
                "demo",
                "main",
                "tiktoken.model",
                tiktokenWithBaseBytes(tokenLine("abc", 256)));
        writeHfCacheFile(
                "erin", "demo", "main", "tokenizer_config.json", "{\"pat_str\":\"[a-z]+|\\\\s+\"}");

        Tokenizer tokenizer =
                HuggingFaceTokenizerLoader.loadFromTiktokenModel(
                        HuggingFaceTokenizerLoader.SOURCE_HUGGING_FACE,
                        RepositoryArtifactCache.create(tempDir, Transport.offline()),
                        "erin",
                        "demo",
                        "main",
                        false);

        assertArrayEquals(
                new int[] {256, 32, 'a', 'b', 'c', 'c'}, tokenizer.encode("abc abcc").toArray());
    }

    /** Kimi's tool-call markers are {@code special: false}, and matched whole all the same. */
    @Test
    void tiktokenFallbackTypesAddedTokensAndSpecialsMatchThem() throws Exception {
        writeHfCacheFile(
                "carol",
                "demo",
                "main",
                "tiktoken.model",
                tiktokenWithBaseBytes(tokenLine("ab", 256)));
        writeHfCacheFile(
                "carol",
                "demo",
                "main",
                "tokenizer_config.json",
                "{\"pat_str\":\"[a-z]+|\\\\s+\",\"added_tokens_decoder\":{"
                        + "\"257\":{\"content\":\"<|im_end|>\",\"special\":true},"
                        + "\"258\":{\"content\":\"<|tool_call_begin|>\",\"special\":false}}}");

        Tokenizer tokenizer =
                HuggingFaceTokenizerLoader.loadFromTiktokenModel(
                        HuggingFaceTokenizerLoader.SOURCE_HUGGING_FACE,
                        RepositoryArtifactCache.create(tempDir, Transport.offline()),
                        "carol",
                        "demo",
                        "main",
                        false);

        assertTrue(tokenizer.vocabulary().isTokenOfType(257, StandardTokenType.CONTROL));
        assertTrue(tokenizer.vocabulary().isTokenOfType(258, StandardTokenType.USER_DEFINED));
        assertArrayEquals(
                new int[] {258, 256, 257},
                Specials.of(tokenizer)
                        .encode(tokenizer, "<|tool_call_begin|>ab<|im_end|>")
                        .toArray());
    }

    @Test
    void tiktokenFallbackRefusesAnAddedTokenThatStripsWhitespace() throws Exception {
        writeHfCacheFile(
                "dave",
                "demo",
                "main",
                "tiktoken.model",
                tiktokenWithBaseBytes(tokenLine("ab", 256)));
        writeHfCacheFile(
                "dave",
                "demo",
                "main",
                "tokenizer_config.json",
                "{\"pat_str\":\"[a-z]+\",\"added_tokens_decoder\":{"
                        + "\"257\":{\"content\":\"<|end|>\",\"rstrip\":true}}}");

        IllegalArgumentException error =
                assertThrows(
                        IllegalArgumentException.class,
                        () ->
                                HuggingFaceTokenizerLoader.loadFromTiktokenModel(
                                        HuggingFaceTokenizerLoader.SOURCE_HUGGING_FACE,
                                        RepositoryArtifactCache.create(
                                                tempDir, Transport.offline()),
                                        "dave",
                                        "demo",
                                        "main",
                                        false));
        assertTrue(
                error.getMessage().contains("added_tokens_decoder.rstrip: true, for <|end|>"),
                error.getMessage());
    }

    @Test
    void tiktokenFallbackParsesPatStrFromAutoMapModule() throws Exception {
        writeHfCacheFile(
                "bob",
                "demo",
                "main",
                "tiktoken.model",
                tiktokenWithBaseBytes(tokenLine("xy", 256)));
        writeHfCacheFile(
                "bob",
                "demo",
                "main",
                "tokenizer_config.json",
                "{\"auto_map\":{\"AutoTokenizer\":[\"tokenization_demo.CustomTokenizer\"]}}" + "");
        writeHfCacheFile(
                "bob",
                "demo",
                "main",
                "tokenization_demo.py",
                "pat_str = \"|\".join([\n"
                        + "r\"\"\"\\p{Han}+\"\"\",\n"
                        + "r\"\"\"xy\"\"\"\n"
                        + "])\n");

        Tokenizer tokenizer =
                HuggingFaceTokenizerLoader.loadFromTiktokenModel(
                        HuggingFaceTokenizerLoader.SOURCE_HUGGING_FACE,
                        RepositoryArtifactCache.create(tempDir, Transport.offline()),
                        "bob",
                        "demo",
                        "main",
                        false);

        assertArrayEquals(new int[] {256}, tokenizer.encode("xy").toArray());
    }

    @Test
    void parsePatStrFromPythonModuleRewritesHanClassForJavaRegex() {
        String source =
                "pat_str = \"|\".join([\n"
                        + "r\"\"\"\\p{Han}+\"\"\",\n"
                        + "r\"\"\"[a-z]+\"\"\"\n"
                        + "])\n";
        assertEquals(
                "\\p{IsHan}+|[a-z]+",
                HuggingFaceTokenizerLoader.parsePatStrFromPythonModule(source));
    }

    @Test
    void parsePatStrFromPythonModuleJoinsAdjacentRawStrings() {
        String source =
                "    pat_str = (\n"
                        + "        r\"(?i:'s|'t)\"\n"
                        + "        r\"|[^\\r\\n\\p{L}]?\\p{L}+\"\n"
                        + "        r\"|\\s+(?!\\S)\"\n"
                        + "    )\n"
                        + "    other = (r\"no\")\n";

        assertEquals(
                "(?i:'s|'t)|[^\\r\\n\\p{L}]?\\p{L}+|\\s+(?!\\S)",
                HuggingFaceTokenizerLoader.parsePatStrFromPythonModule(source));
    }

    @Test
    void parsePatStrFromPythonModuleRefusesWhatItCannotReadWhole() {
        // a comment between the strings: no pattern, never half of one
        assertNull(
                HuggingFaceTokenizerLoader.parsePatStrFromPythonModule(
                        "pat_str = \"|\".join([\nr\"\"\"a\"\"\",  # c\nr\"\"\"b\"\"\",\n])\n"));
    }

    @Test
    void tiktokenFallbackFailsFastWhenPatStrIsUnavailable() throws Exception {
        writeHfCacheFile(
                "nopat",
                "demo",
                "main",
                "tiktoken.model",
                tiktokenWithBaseBytes(tokenLine("xy", 256)));
        writeHfCacheFile("nopat", "demo", "main", "tokenizer_config.json", "{}");

        IllegalArgumentException error =
                assertThrows(
                        IllegalArgumentException.class,
                        () ->
                                HuggingFaceTokenizerLoader.loadFromTiktokenModel(
                                        HuggingFaceTokenizerLoader.SOURCE_HUGGING_FACE,
                                        RepositoryArtifactCache.create(
                                                tempDir, Transport.offline()),
                                        "nopat",
                                        "demo",
                                        "main",
                                        false));
        assertTrue(error.getMessage().contains("requires pat_str"));
    }

    @Test
    void fromLocal_folderHoldingTiktokenModelLoadsLikeAHubRepository() throws Exception {
        Path folder = Files.createDirectories(tempDir.resolve("checkout"));
        Files.writeString(
                folder.resolve("tiktoken.model"),
                tiktokenWithBaseBytes(tokenLine("xy", 256)),
                StandardCharsets.UTF_8);
        Files.writeString(
                folder.resolve("tokenizer_config.json"),
                "{\"auto_map\":{\"AutoTokenizer\":[\"tokenization_demo.CustomTokenizer\"]}}",
                StandardCharsets.UTF_8);
        Files.writeString(
                folder.resolve("tokenization_demo.py"),
                "pat_str = \"|\".join([\nr\"\"\"xy\"\"\"\n])\n",
                StandardCharsets.UTF_8);

        Tokenizer tokenizer = HuggingFaceTokenizerLoader.fromLocal(folder);

        assertArrayEquals(new int[] {256}, tokenizer.encode("xy").toArray());
    }

    @Test
    void fromHuggingFace_cacheOnlyCanFallbackToCachedTiktokenModel() throws Exception {
        String previous = System.getProperty(CACHE_ROOT_PROPERTY);
        System.setProperty(CACHE_ROOT_PROPERTY, tempDir.toString());
        try {
            TokenizerLoadException error =
                    assertThrows(
                            TokenizerLoadException.class,
                            () ->
                                    HuggingFaceTokenizerLoader.fromHuggingFace(
                                            "cacheonly", "demo", "main", true, false));
            assertTrue(error.getCause() instanceof IOException);
            assertTrue(error.getCause().getMessage().contains("offline"));
        } finally {
            restoreProperty(CACHE_ROOT_PROPERTY, previous);
        }
    }

    @Test
    void fromHuggingFace_cacheOnlyLoadsWhenCachedTiktokenModelExists() throws Exception {
        writeHfCacheFile(
                "cacheonly",
                "demo",
                "main",
                "tiktoken.model",
                tiktokenWithBaseBytes(tokenLine("xy", 256)));
        writeHfCacheFile(
                "cacheonly", "demo", "main", "tokenizer_config.json", "{\"pat_str\":\"[a-z]+\"}");

        String previous = System.getProperty(CACHE_ROOT_PROPERTY);
        System.setProperty(CACHE_ROOT_PROPERTY, tempDir.toString());
        try {
            Tokenizer tokenizer =
                    HuggingFaceTokenizerLoader.fromHuggingFace(
                            "cacheonly", "demo", "main", true, false);
            assertArrayEquals(new int[] {256}, tokenizer.encode("xy").toArray());
        } finally {
            restoreProperty(CACHE_ROOT_PROPERTY, previous);
        }
    }

    private Path writeHfCacheFile(
            String user, String repository, String revision, String fileName, String content)
            throws IOException {
        Path target =
                tempDir.resolve("repository-artifacts")
                        .resolve("huggingface")
                        .resolve(user)
                        .resolve(repository)
                        .resolve(revision)
                        .resolve(fileName);
        Files.createDirectories(target.getParent());
        return Files.writeString(target, content, StandardCharsets.UTF_8);
    }

    private static String tiktokenWithBaseBytes(String... extras) {
        String[] lines = new String[256 + extras.length];
        for (int b = 0; b < 256; b++) {
            lines[b] = tokenLine(new byte[] {(byte) b}, b);
        }
        for (int i = 0; i < extras.length; i++) {
            lines[256 + i] = extras[i];
        }
        return tiktokenLines(lines);
    }

    private static String tiktokenLines(String... lines) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < lines.length; i++) {
            if (i > 0) {
                sb.append('\n');
            }
            sb.append(lines[i]);
        }
        sb.append('\n');
        return sb.toString();
    }

    private static String tokenLine(String token, int rank) {
        String base64 = Base64.getEncoder().encodeToString(token.getBytes(StandardCharsets.UTF_8));
        return base64 + " " + rank;
    }

    private static String tokenLine(byte[] tokenBytes, int rank) {
        String base64 = Base64.getEncoder().encodeToString(tokenBytes);
        return base64 + " " + rank;
    }

    private static void restoreProperty(String key, String value) {
        if (value == null) {
            System.clearProperty(key);
        } else {
            System.setProperty(key, value);
        }
    }
}
