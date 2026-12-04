package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.jinfer.testkit.TestModels;
import com.qxotic.toknroll.Specials;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.gguf.GGUFTokenizerLoader;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.HexFormat;
import java.util.Set;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * The GGUF's tokenizer ({@code tokenizer.ggml.pre = qwen4}: Qwen3.5's split, a word that is a token
 * taken whole, llama-vocab.cpp:2586) against llama.cpp's ids with special tokens parsed, over
 * {@code tokenizer-golden.txt}: ASCII, code, accents and combining marks, Greek, Cyrillic, CJK,
 * Arabic, Hebrew, Thai, Devanagari, emoji sequences, whitespace runs, control characters and the
 * chat and tool-call markers.
 */
@Tag("integration")
final class Qwen4ExpTokenizerParityTest {

    private static Tokenizer tokenizer(GGUF[] header) throws Exception {
        Path path = TestModels.require(Qwen4ExpTextParityTest.model("Q4_K_M"));
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            GGUF gguf = ModelLoader.readGguf(channel, path.toString());
            header[0] = gguf;
            return GGUFTokenizerLoader.createBuilderWithBuiltins().build().fromGGUF(gguf);
        }
    }

    @Test
    void everyCaseEncodesToLlamaCppsIds() throws Exception {
        GGUF[] header = new GGUF[1];
        Tokenizer tokenizer = tokenizer(header);
        assertEquals("qwen4", header[0].getString("tokenizer.ggml.pre"));
        Specials specials = Specials.of(tokenizer);
        int cases = 0;
        try (BufferedReader golden =
                new BufferedReader(
                        new InputStreamReader(
                                getClass().getResourceAsStream("/qwen4exp/tokenizer-golden.txt"),
                                StandardCharsets.UTF_8))) {
            for (String line; (line = golden.readLine()) != null; ) {
                if (line.startsWith("#")) continue;
                int tab = line.indexOf('\t');
                String text =
                        new String(
                                HexFormat.of().parseHex(line.substring(0, tab)),
                                StandardCharsets.UTF_8);
                String ids = line.substring(tab + 1).trim();
                int[] expected =
                        ids.isEmpty()
                                ? new int[0]
                                : Arrays.stream(ids.split(" "))
                                        .mapToInt(Integer::parseInt)
                                        .toArray();
                assertArrayEquals(
                        expected,
                        specials.encode(tokenizer, text).toArray(),
                        () -> "case: " + text);
                cases++;
            }
        }
        assertTrue(cases >= 40, cases + " cases");
    }

    @Test
    void theStopsAreTheTurnEndAndTheEndOfText() throws Exception {
        GGUF[] header = new GGUF[1];
        Tokenizer tokenizer = tokenizer(header);
        int eos = header[0].getValue(int.class, "tokenizer.ggml.eos_token_id");
        assertEquals(248046, eos);
        assertEquals(
                Set.of(248046, 248044),
                Set.copyOf(SpecialTokens.stops(tokenizer, eos, "<|im_end|>", "<|endoftext|>")),
                "<|im_end|> and <|endoftext|>");
    }
}
