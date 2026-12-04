package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.jinfer.Views;
import com.qxotic.jota.memory.MemoryAllocators;
import java.lang.foreign.Arena;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * The hyperparameters of a small synthetic qwen4exp header, and every rule of {@code
 * llama_model_qwen4exp::load_arch_hparams} (qwen4exp.cpp:26) as an error that names what is wrong.
 */
final class Qwen4ExpConfigurationTest {

    private static final String P = "qwen4exp.";

    @Test
    void readsTheLayoutTheHeaderStates() {
        Qwen4Exp.Configuration c = read(metadata());
        assertEquals(8, c.numberOfLayers());
        assertEquals(64, c.wide(), "hc streams of n_embd");
        assertArrayEquals(
                new boolean[] {true, true, true, false, true, true, true, false}, c.isRecurrent());
        assertArrayEquals(new int[] {0, 0, 0, 4, 0, 0, 0, 4}, c.compressRatios());
        assertEquals(4, c.poolSize());
        assertEquals(19, c.denseRows(), "top_k + pool - 1 positions before the indexer cuts");
        assertEquals(1, c.pleLayer());
        assertEquals(4, c.pleHeads(), "(ngram - 1) * heads per n-gram");
        assertEquals(6, c.pleHistoryRows(), "(kernel - 1) * ngram rows of conv history");
        assertEquals(60, c.pleEmbeddingToken(), "an embedding row hashes as the image token");
        assertArrayEquals(new int[] {0, 11, 24, 41}, c.pleHeadOffsets());
        assertArrayEquals(new long[] {7, 5, 3}, c.pleMultipliers());
        assertEquals(24, c.convChannels(), "2 * key + value");

        assertEquals(1.0f, Qwen4ExpProvider.SAMPLING_DEFAULTS.temperature());
        assertEquals(0.95f, Qwen4ExpProvider.SAMPLING_DEFAULTS.topP());
        assertEquals(20, Qwen4ExpProvider.SAMPLING_DEFAULTS.topK());
        assertEquals(java.util.Set.of("qwen4exp"), new Qwen4ExpProvider().architectures());
    }

    @Test
    void fallsBackToTheIntervalAndTheEosToken() {
        Builder interval = metadata();
        interval.removeKey(P + "attention.recurrent_layers");
        interval.putInteger(P + "full_attention_interval", 2);
        interval.putArrayOfInteger(P + "ple.layers", new int[] {0});
        interval.putArrayOfInteger(P + "attention.compress_ratios", new int[8]);
        assertArrayEquals(
                new boolean[] {true, false, true, false, true, false, true, false},
                read(interval).isRecurrent());
        assertEquals(0, read(interval).poolSize(), "no QSA layer: dense attention everywhere");
        assertEquals(Integer.MAX_VALUE, read(interval).denseRows());

        Builder eos = metadata();
        eos.removeKey(P + "ple.image_token_id");
        assertEquals(59, read(eos).pleEmbeddingToken());

        Builder none = metadata();
        none.removeKey(P + "ple.layers");
        assertEquals(-1, read(none).pleLayer());
        assertEquals(0, read(none).pleHeads());
    }

    @Test
    void anMtpSidecarCountsItsHeadBlockOutOfTheTrunk() {
        Builder sidecar = metadata().putInteger(P + "nextn_predict_layers", 1);
        assertEquals(7, read(sidecar).numberOfLayers());
        assertRejected(
                metadata().putInteger(P + "nextn_predict_layers", 2), "nextn_predict_layers");
    }

    @Test
    void rejectsWhatLlamaCppRejects() {
        assertRejected(metadata().putString("general.architecture", "qwen35"), "architecture");
        for (String key :
                new String[] {
                    "ssm.conv_kernel",
                    "ssm.inner_size",
                    "ssm.state_size",
                    "ssm.time_step_rank",
                    "ssm.group_count",
                    "hyper_connection.low_rank",
                    "attention.indexer.head_count",
                    "attention.indexer.key_length",
                    "attention.indexer.top_k",
                    "ple.conv_kernel",
                    "embedding_length_per_layer_input"
                })
            assertRejected(metadata().putInteger(P + key, 0), key + " must be greater than zero");
        assertRejected(
                metadata().putInteger(P + "hyper_connection.count", 1), "must be greater than one");
        // QSA: one pool size, above one, that divides the budget
        assertRejected(
                metadata()
                        .putArrayOfInteger(
                                P + "attention.compress_ratios",
                                new int[] {0, 0, 0, 4, 0, 0, 0, 8}),
                "QSA layers must share one compress ratio, got 4 and 8");
        assertRejected(
                metadata()
                        .putArrayOfInteger(
                                P + "attention.compress_ratios",
                                new int[] {0, 0, 0, 1, 0, 0, 0, 1}),
                "compress ratio above 1");
        assertRejected(
                metadata().putInteger(P + "attention.indexer.top_k", 18),
                "divides the budget, got 4 and 18");
        // PLE
        assertRejected(
                metadata().putArrayOfInteger(P + "ple.layers", new int[] {1, 2}),
                "only one PLE layer is supported");
        assertRejected(
                metadata().putArrayOfInteger(P + "ple.layers", new int[] {8}), "out of range");
        assertRejected(metadata().putInteger(P + "ple.ngram_size", 1), "n-gram size 1");
        assertRejected(metadata().putInteger(P + "ple.ngram_size", 9), "n-gram size 9");
        assertRejected(metadata().putInteger(P + "ple.heads_per_ngram", 0), "head count 0");
        assertRejected(metadata().putInteger(P + "ple.heads_per_ngram", 33), "head count 66");
        assertRejected(
                metadata().putArrayOfLong(P + "ple.layer_multipliers", new long[] {7, 5}),
                "layer_multipliers has 2 entries, but at least 3 are required");
        assertRejected(
                metadata().putArrayOfLong(P + "ple.head_offsets", new long[] {0, 11, 24}),
                "head_offsets has 3 entries, but at least 4 are required");
        assertRejected(
                metadata().putArrayOfLong(P + "ple.head_vocab_sizes", new long[] {11, 13, 17}),
                "head_vocab_sizes has 3 entries");
        assertRejected(
                metadata().putArrayOfLong(P + "ple.head_vocab_sizes", new long[] {11, 0, 17, 19}),
                "PLE head 1 range does not fit the int32 row index");
        assertRejected(
                metadata()
                        .putArrayOfLong(
                                P + "ple.head_offsets", new long[] {0, 11, 24, Integer.MAX_VALUE}),
                "PLE head 3 range does not fit the int32 row index");
        assertRejected(
                metadata()
                        .putArrayOfLong(
                                P + "ple.head_vocab_sizes", new long[] {11, 13, 1L << 31, 19}),
                "PLE head 2 range does not fit the int32 row index");
        // the PLE conv history lives in a recurrent cache row
        assertRejected(
                metadata().putArrayOfInteger(P + "ple.layers", new int[] {3}),
                "PLE layer 3 is not a linear attention layer");
        Builder interval = metadata();
        interval.removeKey(P + "attention.recurrent_layers");
        assertRejected(
                interval.putInteger(P + "full_attention_interval", 0), "must be greater than zero");
    }

    @Test
    void rejectsWhatThePortCannotRun() {
        assertRejected(metadata().putInteger(P + "attention.head_count", 0), "head_count");
        assertRejected(metadata().putInteger(P + "attention.value_length", 4), "attention");
        assertRejected(
                metadata().putArrayOfInteger(P + "rope.dimension_sections", new int[] {3, 1, 1, 0}),
                "attention");
        assertRejected(
                metadata().putArrayOfInteger(P + "rope.dimension_sections", new int[] {2, 1, 1}),
                "attention");
        assertRejected(metadata().putFloat(P + "rope.freq_base", Float.NaN), "attention");
        assertRejected(metadata().putInteger(P + "ssm.inner_size", 12), "SSM");
        assertRejected(metadata().putInteger(P + "ssm.group_count", 3), "SSM");
        assertRejected(metadata().putInteger(P + "expert_count", 0), "dense feed-forward");
        assertRejected(metadata().putInteger(P + "expert_used_count", 9), "expert_used_count");
        assertRejected(
                metadata()
                        .putArrayOfInteger(
                                P + "attention.compress_ratios",
                                new int[] {4, 0, 0, 4, 0, 0, 0, 4}),
                "layer 0 has a compress ratio but is not a full attention layer");
        assertRejected(metadata().putInteger(P + "vocab_size", 65), "vocabulary");
        assertRejected(metadata().putInteger(P + "attention.indexer.key_length", 4), "indexer");
    }

    @Test
    void namesTheTensorThatDoesNotFit() {
        try (Arena arena = Arena.ofConfined()) {
            var rows = Views.allocateF32(MemoryAllocators.ofArena(arena), 63, 16);
            IllegalArgumentException failure =
                    assertThrows(
                            IllegalArgumentException.class,
                            () ->
                                    Qwen4Exp.loadWeights(
                                            Map.of("token_embd.weight", rows), read(metadata())));
            assertTrue(failure.getMessage().contains("token_embd.weight"), failure::getMessage);
            assertFalse(failure.getMessage().isBlank());
        }
    }

    private static Qwen4Exp.Configuration read(Builder metadata) {
        return Qwen4Exp.readConfiguration(metadata.build(), 64);
    }

    private static void assertRejected(Builder metadata, String message) {
        IllegalArgumentException failure =
                assertThrows(IllegalArgumentException.class, () -> read(metadata));
        assertTrue(failure.getMessage().contains(message), failure::getMessage);
    }

    /** Qwen4-35B-A3B's header at toy sizes: 8 layers, every 4th full attention with QSA. */
    static Builder metadata() {
        return Builder.newBuilder()
                .putString("general.architecture", "qwen4exp")
                .putInteger(P + "context_length", 128)
                .putInteger(P + "embedding_length", 16)
                .putInteger(P + "block_count", 8)
                .putInteger(P + "attention.head_count", 2)
                .putInteger(P + "attention.head_count_kv", 1)
                .putInteger(P + "attention.key_length", 8)
                .putInteger(P + "attention.value_length", 8)
                .putFloat(P + "attention.layer_norm_rms_epsilon", 1e-6f)
                .putInteger(P + "rope.dimension_count", 8)
                .putArrayOfInteger(P + "rope.dimension_sections", new int[] {2, 1, 1, 0})
                .putFloat(P + "rope.freq_base", 10_000_000f)
                .putInteger(P + "full_attention_interval", 4)
                .putArrayOfBoolean(
                        P + "attention.recurrent_layers",
                        new boolean[] {true, true, true, false, true, true, true, false})
                .putInteger(P + "ssm.conv_kernel", 4)
                .putInteger(P + "ssm.state_size", 4)
                .putInteger(P + "ssm.group_count", 2)
                .putInteger(P + "ssm.time_step_rank", 2)
                .putInteger(P + "ssm.inner_size", 8)
                .putInteger(P + "hyper_connection.count", 4)
                .putInteger(P + "hyper_connection.low_rank", 6)
                .putInteger(P + "attention.indexer.head_count", 2)
                .putInteger(P + "attention.indexer.key_length", 8)
                .putInteger(P + "attention.indexer.top_k", 16)
                .putArrayOfInteger(
                        P + "attention.compress_ratios", new int[] {0, 0, 0, 4, 0, 0, 0, 4})
                .putArrayOfInteger(P + "ple.layers", new int[] {1})
                .putInteger(P + "ple.ngram_size", 3)
                .putInteger(P + "ple.heads_per_ngram", 2)
                .putInteger(P + "ple.conv_kernel", 3)
                .putInteger(P + "ple.eos_token_id", 59)
                .putInteger(P + "ple.image_token_id", 60)
                .putInteger(P + "embedding_length_per_layer_input", 4)
                .putArrayOfLong(P + "ple.layer_multipliers", new long[] {7, 5, 3})
                .putArrayOfLong(P + "ple.head_offsets", new long[] {0, 11, 24, 41})
                .putArrayOfLong(P + "ple.head_vocab_sizes", new long[] {11, 13, 17, 19})
                .putInteger(P + "expert_count", 8)
                .putInteger(P + "expert_used_count", 2)
                .putInteger(P + "expert_feed_forward_length", 12)
                .putInteger(P + "expert_shared_feed_forward_length", 12);
    }
}
