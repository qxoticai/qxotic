package com.qxotic.jinfer.langchain4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.testkit.ProcessRss;
import com.qxotic.jinfer.testkit.TestModels;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.PartialThinking;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * {@code AutoCloseable} semantics against the small LFM2 (cheap to load per test) - the mirror of
 * the spring twin's lifecycle contract. Model-gated: assume-skips when the file is absent.
 */
@Tag("integration")
class JinferLifecycleIT {

    private static final String REF = "hf.co/LiquidAI/LFM2.5-350M-GGUF/LFM2.5-350M-Q8_0.gguf";

    private static JinferChatModel load() {
        return JinferChatModel.builder()
                .modelPath(TestModels.require(REF))
                .contextCapacity(2048)
                .maxOutputTokens(8)
                // GREEDY, which the state-independence assertion below states but the builder
                // does not otherwise give: unset means the model's recommended temperature, and
                // two sampled runs of one prompt differ whatever the state did
                .temperature(0.0)
                .build();
    }

    @Test
    void closeGuardsEveryEntryPointAndIsIdempotent() throws Exception {
        JinferChatModel m = load();
        m.chat(UserMessage.from("hi")); // proves the model worked before close
        m.close();
        m.close(); // idempotent
        assertThrows(IllegalStateException.class, () -> m.chat(UserMessage.from("hi")));
        assertThrows(
                IllegalStateException.class,
                () ->
                        m.streaming()
                                .chat(
                                        "hi",
                                        new dev.langchain4j.model.chat.response
                                                .StreamingChatResponseHandler() {
                                            @Override
                                            public void onPartialResponse(String partial) {}

                                            @Override
                                            public void onCompleteResponse(ChatResponse response) {}

                                            @Override
                                            public void onError(Throwable error) {}
                                        }));
        assertThrows(
                IllegalStateException.class,
                () -> m.withCachedPrompt(List.of(SystemMessage.from("x")), List.of()));
        assertThrows(
                IllegalStateException.class,
                () -> m.saveCachedPrompts(Path.of("/tmp/jinfer-closed.jkv")));
    }

    @Test
    void closeDuringALiveStreamWaitsForItInsteadOfCrashing() throws Exception {
        // the arena law made executable: close() must not free state memory while the stream
        // driver is mid-generation - it blocks (engine lock + driver await), the stream finishes
        // or fails cleanly, and only then the pooled states' arenas die
        JinferChatModel m = load();
        var done = new CountDownLatch(1);
        var failure = new AtomicReference<Throwable>();
        var sawToken = new CountDownLatch(1);
        m.streaming()
                .chat(
                        "Count from 1 to 30.",
                        new StreamingChatResponseHandler() {
                            @Override
                            public void onPartialResponse(String partial) {
                                sawToken.countDown();
                            }

                            @Override
                            public void onPartialThinking(PartialThinking partial) {
                                sawToken.countDown(); // thinking families stream these first
                            }

                            @Override
                            public void onCompleteResponse(ChatResponse response) {
                                done.countDown();
                            }

                            @Override
                            public void onError(Throwable error) {
                                failure.set(error);
                                done.countDown();
                            }
                        });
        // provably mid-generation (any delta); a capped wait so a silent family can't hang us
        sawToken.await(60, TimeUnit.SECONDS);
        m.close(); // must BLOCK until the generation completed - never a crash
        Assertions.assertTrue(
                done.await(30, TimeUnit.SECONDS),
                "stream neither completed nor failed after close returned");
        if (failure.get() != null) {
            Assertions.assertInstanceOf(
                    IllegalStateException.class, failure.get(), String.valueOf(failure.get()));
        }
    }

    @Test
    void theDefaultRetainsAndRecyclesOneContext() {
        // the pool IS the allocator: the first request allocates this pipeline's context, every
        // later one reuses it (reset between requests). N requests cost ONE context, and the
        // default retains at most one completed conversation.
        try (JinferChatModel model = load()) {
            for (int i = 0; i < 5; i++) {
                model.chat(UserMessage.from("say hi to guest " + i));
            }
            String stats = model.localEngine().sessionStats();
            assertTrue(stats.contains("allocations=1"), "one context for five requests: " + stats);
            assertTrue(stats.contains("hits=0"), "unrelated requests do not match: " + stats);
            assertTrue(stats.contains("sessions=1"), "the default retains one session: " + stats);
        }
    }

    @Test
    void zeroRetainsNoStateAndAllocatesPerRequest() {
        try (JinferChatModel model =
                JinferChatModel.builder()
                        .modelPath(TestModels.require(REF))
                        .contextCapacity(2048)
                        .maxOutputTokens(1)
                        .temperature(0.0)
                        .retainedSessions(0)
                        .build()) {
            model.chat(UserMessage.from("say hi"));
            model.chat(UserMessage.from("say bye"));
            String stats = model.localEngine().sessionStats();
            assertTrue(stats.contains("allocations=2"), stats);
            assertTrue(stats.contains("sessions=0"), stats);
            assertTrue(stats.contains("hits=0"), stats);
        }
    }

    @Test
    void retainedStateNeverChangesAnUnrelatedRequest() {
        // A retained state is recycled when the prompt does not extend it, so an unrelated
        // request cannot see the previous conversation, and an identical request is never an
        // append-only EXTENSION of live state. (It may still restore KV from the block tree -
        // that is the separate block-cache tier, byte-identical by law.)
        try (JinferChatModel model = load()) {
            String first = model.chat(UserMessage.from("name a colour")).aiMessage().text();
            model.chat(UserMessage.from("name a country"));
            String again = model.chat(UserMessage.from("name a colour")).aiMessage().text();
            assertEquals(first, again, "a greedy request must not depend on what ran before it");
            assertTrue(
                    model.localEngine().sessionStats().contains("hits=0"),
                    "unrelated prompts must never serve from a retained conversation");
        }
    }

    @Test
    void repeatedLoadChatCloseIsFootprintBounded() throws Exception {
        // the leak gate that would have caught the 51GB battery OOM: every cycle frees its
        // states deterministically at close, so N cycles cost ~one model, not N
        Assumptions.assumeTrue(ProcessRss.supported(), ProcessRss.unsupportedReason());
        long before = rssKb();
        Assumptions.assumeTrue(before > 0, "the resident set could not be read");
        for (int i = 0; i < 6; i++) {
            JinferChatModel m = load();
            m.chat(UserMessage.from("hi"));
            m.close();
        }
        long grownMb = (rssKb() - before) / 1024;
        // one 350M state is ~hundreds of MB; 6 leaked cycles would blow far past this bound
        Assertions.assertTrue(
                grownMb < 1500, "RSS grew " + grownMb + " MB over 6 load/chat/close cycles");
    }

    /** Linux through /proc, macOS through ps; 0 when the reading fails (the gate then skips). */
    private static long rssKb() {
        return ProcessRss.kilobytes().orElse(0);
    }

    @Test
    void closingTheBaseClosesViews() {
        JinferChatModel m = load();
        JinferChatModel view =
                m.withCachedPrompt(List.of(SystemMessage.from("You are terse.")), List.of());
        m.close();
        assertThrows(IllegalStateException.class, () -> view.chat(UserMessage.from("hi")));
    }
}
