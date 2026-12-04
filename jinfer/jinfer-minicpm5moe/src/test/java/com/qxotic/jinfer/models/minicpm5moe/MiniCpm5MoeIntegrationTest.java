package com.qxotic.jinfer.models.minicpm5moe;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.models.llama.MiniCpm5ChatTemplate;
import com.qxotic.jinfer.testkit.TestModels;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("integration")
final class MiniCpm5MoeIntegrationTest {
    private static final String MODEL_REF =
            "hf.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q8_0.gguf";
    private static final String PROMPT =
            "The capital of France is Paris, and the capital of Germany is";
    // llama.cpp's tokenization of PROMPT (BOS first) and its greedy next token, " Berlin"
    private static final int[] REFERENCE_TOKENS = {
        0, 608, 4894, 304, 6918, 357, 8181, 33, 316, 285, 4894, 304, 7830, 357
    };
    private static final int BERLIN = 13244;

    @Test
    void loadsThroughTheProviderAndMatchesTheReference() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            LoadedModel<?> loaded = Models.load(model(), arena);
            MiniCpm5Moe model = assertInstanceOf(MiniCpm5Moe.class, loaded.model());
            assertInstanceOf(MiniCpm5ChatTemplate.class, loaded.template().orElseThrow());
            assertEquals(.95f, loaded.samplingDefaults().topP());
            assertEquals(0f, loaded.samplingDefaults().minP());
            assertEquals(
                    List.of("<|im_end|>", "</s>", "<|im_start|>"),
                    loaded.stopTokens().stream()
                            .map(id -> model.tokenizer().decode(new int[] {id}))
                            .toList());

            MiniCpm5Moe.Configuration config = model.configuration();
            assertEquals(28, config.numberOfLayers());
            assertEquals(2_048, config.embeddingLength());
            assertEquals(130_560, config.vocabularySize());
            assertEquals(160, config.expertCount());
            assertEquals(16, config.expertUsedCount());
            assertEquals(1, config.denseLeadingLayers());
            assertEquals(512, config.sharedFeedForwardLength());

            int[] prompt = model.tokenizer().encodeToArray(PROMPT);
            assertArrayEquals(
                    Arrays.copyOfRange(REFERENCE_TOKENS, 1, REFERENCE_TOKENS.length), prompt);
            try (MiniCpm5Moe.State state = model.newState(64, REFERENCE_TOKENS.length)) {
                model.ingest(state, Batch.prefill(REFERENCE_TOKENS));
                assertEquals(BERLIN, argmax(logits(model, state)));
            }
            assertEquals(" Berlin", model.tokenizer().decode(new int[] {BERLIN}));
        }
    }

    @Test
    void batchedAndIncrementalInferenceAgreeAndResetReplays() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            MiniCpm5Moe model = MiniCpm5Moe.loadModel(model(), arena);
            float[] batched;
            try (MiniCpm5Moe.State state = model.newState(64, REFERENCE_TOKENS.length)) {
                model.ingest(state, Batch.prefill(REFERENCE_TOKENS));
                batched = logits(model, state);
            }
            try (MiniCpm5Moe.State state = model.newState(64, 1)) {
                for (int token : REFERENCE_TOKENS) model.ingest(state, Batch.step(token));
                float[] incremental = logits(model, state);
                assertEquals(argmax(batched), argmax(incremental));
                // prefill (gemm) and decode (gemv) round differently, and near-tied routes in
                // the 160-expert top-16 router carry that into the logits
                assertTrue(cosineSimilarity(batched, incremental) > .995);

                state.reset();
                for (int token : REFERENCE_TOKENS) model.ingest(state, Batch.step(token));
                assertArrayEquals(incremental, logits(model, state), .01f);
            }
        }
    }

    @Test
    void promptCacheRestoresTheKvCache() throws Exception {
        Path path = model();
        try (Arena arena = Arena.ofShared()) {
            MiniCpm5Moe model = MiniCpm5Moe.loadModel(path, arena);
            int[] tokens = new Random(7).ints(300, 1_000, 100_000).toArray();
            List<Batch> prompt =
                    List.of(
                            Batch.prefill(Arrays.copyOfRange(tokens, 0, 150)),
                            Batch.prefill(Arrays.copyOfRange(tokens, 150, tokens.length - 1)),
                            Batch.step(tokens[tokens.length - 1]));
            PromptCache.Options options =
                    PromptCache.Options.DEFAULTS
                            .withRetainedSessions(0)
                            .withContextCapacity(512)
                            .withBlockBudget(64L << 20);
            try (PromptCache<MiniCpm5Moe.State> cache =
                    PromptCache.of(model, Models.modelSeed(path), options)) {
                CacheResult fresh = cachedLogits(cache, model, prompt);
                CacheResult restored = cachedLogits(cache, model, prompt);
                assertEquals(PromptCache.Tier.FRESH, fresh.tier());
                assertEquals(PromptCache.Tier.BLOCKS, restored.tier());
                assertEquals(tokens.length - 1, restored.restored());
                assertArrayEquals(fresh.logits(), restored.logits(), 1e-4f);
            }
        }
    }

    private static Path model() {
        return TestModels.require(MODEL_REF);
    }

    private static float[] logits(MiniCpm5Moe model, MiniCpm5Moe.State state) {
        return Views.toFloatArray(
                Views.castToSegmentBacked(model.logits(state), "logits"), "logits");
    }

    private static CacheResult cachedLogits(
            PromptCache<MiniCpm5Moe.State> cache, MiniCpm5Moe model, List<Batch> prompt) {
        return cache.serve(
                prompt,
                (state, serving) ->
                        new CacheResult(serving.tier(), serving.restored(), logits(model, state)));
    }

    private static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
        return best;
    }

    private static double cosineSimilarity(float[] left, float[] right) {
        double dot = 0, leftSquareSum = 0, rightSquareSum = 0;
        for (int i = 0; i < left.length; i++) {
            dot += (double) left[i] * right[i];
            leftSquareSum += (double) left[i] * left[i];
            rightSquareSum += (double) right[i] * right[i];
        }
        return dot / Math.sqrt(leftSquareSum * rightSquareSum);
    }

    private record CacheResult(PromptCache.Tier tier, int restored, float[] logits) {}
}
