package com.qxotic.jinfer.models.nanbeige;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.chat.ModelProvider;
import java.util.ServiceLoader;
import org.junit.jupiter.api.Test;

final class NanbeigeConfigurationTest {

    @Test
    void providerIsRegistered() {
        assertEquals(
                1,
                ServiceLoader.load(ModelProvider.class).stream()
                        .filter(provider -> provider.type().equals(NanbeigeProvider.class))
                        .count());
    }

    @Test
    void readsLoopedNanbeige43Metadata() {
        Nanbeige.Configuration config = Nanbeige.loadConfiguration(metadata().build(), 166_144);

        assertEquals(3_072, config.embeddingLength());
        assertEquals(22, config.physicalLayers());
        assertEquals(2, config.numLoops());
        assertEquals(44, config.numberOfLayers());
        assertFalse(config.skipLoopFinalNorm());
        assertEquals(48, config.numberOfHeads());
        assertEquals(8, config.numberOfKeyValueHeads());
        assertEquals(128, config.headSize());
        assertEquals(6_144, config.queryDim());
        assertEquals(1_024, config.kvDim());
        assertEquals(10_752, config.feedForwardLength());
        assertEquals(166_144, config.vocabularySize());
        assertEquals(524_288, config.maxContextLength());
        assertEquals(1e-5f, config.rmsNormEps());
        assertEquals(120_000_000d, config.ropeTheta());
        assertEquals(128, config.ropeDimensionCount());
        assertEquals(64, config.ropeHalf());
        assertEquals(1.0f / (float) Math.sqrt(128), config.attentionScale());
        assertEquals(
                0.125f,
                Nanbeige.loadConfiguration(
                                metadata().putFloat("nanbeige.attention.scale", 0.125f).build(),
                                166_144)
                        .attentionScale());
    }

    @Test
    void appliesDefaultsWhenOptionalKeysAreAbsent() {
        GGUF gguf =
                Builder.newBuilder()
                        .putInteger("nanbeige.block_count", 4)
                        .putInteger("nanbeige.context_length", 4_096)
                        .putInteger("nanbeige.embedding_length", 512)
                        .putInteger("nanbeige.feed_forward_length", 1_024)
                        .putInteger("nanbeige.attention.head_count", 8)
                        .build();

        Nanbeige.Configuration config = Nanbeige.loadConfiguration(gguf, 32_000);

        assertEquals(1, config.numLoops());
        assertEquals(4, config.numberOfLayers());
        assertFalse(config.skipLoopFinalNorm());
        assertEquals(8, config.numberOfKeyValueHeads());
        assertEquals(64, config.headSize());
        assertEquals(1e-5f, config.rmsNormEps());
        assertEquals(10_000d, config.ropeTheta());
        assertEquals(64, config.ropeDimensionCount());
        assertEquals(1.0f / (float) Math.sqrt(64), config.attentionScale());
    }

    @Test
    void rejectsInvalidMetadata() {
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        Nanbeige.loadConfiguration(
                                metadata().putInteger("nanbeige.num_loops", 0).build(), 166_144));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        Nanbeige.loadConfiguration(
                                metadata()
                                        .putInteger("nanbeige.attention.value_length", 64)
                                        .build(),
                                166_144));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        Nanbeige.loadConfiguration(
                                metadata().putInteger("nanbeige.rope.dimension_count", 256).build(),
                                166_144));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        Nanbeige.loadConfiguration(
                                metadata().putString("nanbeige.rope.scaling.type", "yarn").build(),
                                166_144));
        assertThrows(
                IllegalArgumentException.class,
                () -> Nanbeige.loadConfiguration(metadata().build(), 166_145));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        Nanbeige.loadConfiguration(
                                metadata().putInteger("nanbeige.expert_count", 8).build(),
                                166_144));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        Nanbeige.loadConfiguration(
                                metadata()
                                        .putFloat("nanbeige.attention.layer_norm_rms_epsilon", 0f)
                                        .build(),
                                166_144));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        Nanbeige.loadConfiguration(
                                metadata().putInteger("nanbeige.attention.head_count", 0).build(),
                                166_144));
    }

    private static Builder metadata() {
        return Builder.newBuilder()
                .putInteger("nanbeige.block_count", 22)
                .putInteger("nanbeige.num_loops", 2)
                .putBoolean("nanbeige.skip_loop_final_norm", false)
                .putInteger("nanbeige.context_length", 524_288)
                .putInteger("nanbeige.embedding_length", 3_072)
                .putInteger("nanbeige.feed_forward_length", 10_752)
                .putInteger("nanbeige.attention.head_count", 48)
                .putInteger("nanbeige.attention.head_count_kv", 8)
                .putInteger("nanbeige.attention.key_length", 128)
                .putInteger("nanbeige.attention.value_length", 128)
                .putFloat("nanbeige.attention.layer_norm_rms_epsilon", 1e-5f)
                .putFloat("nanbeige.rope.freq_base", 120_000_000f)
                .putInteger("nanbeige.rope.dimension_count", 128)
                .putInteger("nanbeige.vocab_size", 166_144);
    }
}
