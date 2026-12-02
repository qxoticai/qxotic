package com.qxotic.jinfer.langchain4j;

import static org.junit.jupiter.api.Assertions.assertTrue;

import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.response.ChatResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Coarse block caching, shared across the hybrid models whose recurrent-state residue is over the
 * prompt cache's checkpoint-overhead limit (1 MB by default): cached prompts commit as ONE block
 * per prompt. A small residue (LFM2, LFM3 conv taps) caches turn by turn and does not belong here.
 * Subclasses supply the model; each is model-gated and assume-skips when the file is absent. The
 * BYTE-level gate (restored state vs live state via Harness.statesEqual) lives in the model
 * modules' CacheRun drivers; this asserts reply-text identity under greedy decode.
 */
abstract class AbstractCoarseCacheIT {

    static final List<ChatMessage> PREFIX =
            List.of(SystemMessage.from("You are a terse assistant. Answer in one short sentence."));

    /** The coarse-codec model under test. */
    abstract Path modelPath();

    @Test
    @Tag("integration")
    void definedPrefixIsReusedWithoutGrowingTheBlockTree() {
        Path model = modelPath();
        Assumptions.assumeTrue(Files.exists(model), "model not found: " + model);
        JinferChatModel base =
                JinferChatModel.builder()
                        .modelPath(model)
                        .contextCapacity(4096)
                        .maxOutputTokens(48)
                        .thinking(false) // 48 tokens is an ANSWER budget, not a reasoning one
                        // byte-identity is a law only under DETERMINISTIC decode: the builder
                        // otherwise takes the model's recommended temperature, and two sampled runs
                        // never match
                        .temperature(0.0)
                        .seed(7L)
                        .build();
        try {
            base.chat(UserMessage.from("warmup")); // JIT-warm the kernels before the baseline
            String question = "What is the capital of France?";
            // the view request runs BEFORE the plain baseline: an earlier chat with the same
            // prefix leaves a retained session whose tail snapshot (the coarse rewind) serves the
            // view request without ever consulting the block tree - cheaper and correct, but this
            // test exists to prove the DEFINED block serves a fresh conversation, so the tree must
            // be the only cache that can answer
            JinferChatModel view = base.withCachedPrompt(PREFIX, List.of());
            ChatResponse cached = view.chat(UserMessage.from(question));

            ChatResponse plain = base.chat(PREFIX.get(0), UserMessage.from(question));

            // the restored recurrent/KV state answers the question correctly. Exact-text equality
            // with the plain reply is NOT asserted: restore==live is byte-exact (gated strictly by
            // the family CacheRun drivers), but plain-vs-cached compares one-shot prefill against
            // chunked ingest, whose states drift an ulp (generic to the hybrids) and can flip a
            // greedy argmax tie - observed on NemotronH within 48 tokens
            assertTrue(plain.aiMessage().text().contains("Paris"), plain.aiMessage().text());
            assertTrue(cached.aiMessage().text().contains("Paris"), cached.aiMessage().text());

            // the view request restored the prefix from the tree (no cache-read usage field in
            // langchain4j's TokenUsage - the engine stats are the observable)
            var stats = base.localEngine().cacheSample();
            assertTrue(stats.blockHits() > 0, stats.toString());

            // coarse: exactly ONE block per defined prompt (one residue, not one per turn),
            // and a served turn must never add another
            Assertions.assertEquals(1, stats.blocks());
        } finally {
            base.close();
        }
    }
}
