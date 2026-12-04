package com.qxotic.jinfer.models.minicpm5moe;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.Builder;
import java.util.Set;
import org.junit.jupiter.api.Test;

final class MiniCpm5MoeConfigurationTest {

    private static final String P = "minicpm5_moe.";

    @Test
    void parsesValidMetadataAndDerivedDimensions() {
        MiniCpm5Moe.Configuration c = read(metadata());
        assertEquals(64, c.queryDim());
        assertEquals(16, c.kvDim());
        assertEquals(24, c.sharedFeedForwardLength());
        assertEquals(Set.of("minicpm5_moe"), new MiniCpm5MoeProvider().architectures());

        MiniCpm5Moe.Configuration noDense =
                read(
                        metadata()
                                .putInteger(P + "leading_dense_block_count", 0)
                                .putInteger(P + "feed_forward_length", 0));
        assertEquals(0, noDense.denseLeadingLayers());
    }

    @Test
    void rejectsInvalidMetadata() {
        assertRejected(metadata().putInteger(P + "embedding_length", 0), "attention");
        assertThrows(
                IllegalArgumentException.class,
                () -> MiniCpm5Moe.loadConfiguration(metadata().build(), 0));
        assertRejected(
                metadata().putFloat(P + "attention.layer_norm_rms_epsilon", 0f), "attention");
        assertRejected(metadata().putFloat(P + "rope.freq_base", Float.NaN), "RoPE");
        assertRejected(metadata().putInteger(P + "attention.value_length", 8), "head sizes");
        assertRejected(metadata().putString(P + "rope.scaling.type", "yarn"), "RoPE scaling");
        assertRejected(metadata().putInteger(P + "expert_gating_func", 1), "sigmoid");
        assertRejected(metadata().putBoolean(P + "expert_weights_norm", false), "normalized");
        assertRejected(metadata().putInteger(P + "feed_forward_length", 0), "FFN or MoE");
        assertRejected(metadata().putInteger(P + "expert_feed_forward_length", 0), "FFN or MoE");
    }

    private static MiniCpm5Moe.Configuration read(Builder builder) {
        return MiniCpm5Moe.loadConfiguration(builder.build(), 64);
    }

    private static void assertRejected(Builder builder, String expected) {
        IllegalArgumentException e =
                assertThrows(IllegalArgumentException.class, () -> read(builder));
        assertTrue(e.getMessage().contains(expected), e::getMessage);
    }

    private static Builder metadata() {
        return Builder.newBuilder()
                .putString("general.architecture", "minicpm5_moe")
                .putInteger(P + "embedding_length", 32)
                .putInteger(P + "block_count", 4)
                .putInteger(P + "attention.head_count", 4)
                .putInteger(P + "attention.head_count_kv", 1)
                .putInteger(P + "attention.key_length", 16)
                .putInteger(P + "attention.value_length", 16)
                .putInteger(P + "context_length", 128)
                .putFloat(P + "attention.layer_norm_rms_epsilon", 1e-5f)
                .putInteger(P + "feed_forward_length", 48)
                .putInteger(P + "leading_dense_block_count", 1)
                .putInteger(P + "expert_count", 8)
                .putInteger(P + "expert_used_count", 2)
                .putInteger(P + "expert_feed_forward_length", 12)
                .putInteger(P + "expert_shared_count", 2)
                .putFloat(P + "expert_weights_scale", 1f)
                .putBoolean(P + "expert_weights_norm", true);
    }
}
