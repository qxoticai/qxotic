package com.qxotic.jinfer.bench;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGUF;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class SplitMetadataTest {

    @Test
    void partTwoReadsMetadataFromPartOne(@TempDir Path dir) throws Exception {
        Path part1 = dir.resolve("demo-00001-of-00002.gguf");
        Path part2 = dir.resolve("demo-00002-of-00002.gguf");
        GGUF.write(
                Builder.newBuilder()
                        .putBoolean("tokenizer.ggml.add_bos_token", true)
                        .putInteger("tokenizer.ggml.bos_token_id", 42)
                        .putString("general.architecture", "lfm3")
                        .putBoolean("lfm3.attention.causal", true)
                        .build(),
                part1);
        GGUF.write(Builder.newBuilder().build(), part2);

        assertEquals(42, Divergence.bos(part1));
        assertEquals(42, Divergence.bos(part2));
        assertNull(JinferBench.BenchModel.openDecision(part2));

        Path dec1 = dir.resolve("decision-00001-of-00002.gguf");
        Path dec2 = dir.resolve("decision-00002-of-00002.gguf");
        GGUF.write(
                Builder.newBuilder()
                        .putString("general.architecture", "lfm3")
                        .putBoolean("lfm3.attention.causal", false)
                        .build(),
                dec1);
        GGUF.write(Builder.newBuilder().build(), dec2);

        // Non-causal lfm3 triggers Lfm3.loadModel rather than returning null as empty part 2 would.
        assertThrows(RuntimeException.class, () -> JinferBench.BenchModel.openDecision(dec2));
    }
}
