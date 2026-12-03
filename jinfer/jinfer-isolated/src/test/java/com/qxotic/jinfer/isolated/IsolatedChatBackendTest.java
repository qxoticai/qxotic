package com.qxotic.jinfer.isolated;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.chat.ChatBackend;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.Conversation;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.langchain4j.JinferChatModel;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.testkit.TestLanguageModel;
import com.qxotic.jota.runtime.isolated.IsolatedException;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.model.chat.response.StreamingChatResponseHandler;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/**
 * {@link IsolatedChatEngine} as a {@link ChatBackend}, alone and behind the LangChain4j provider.
 */
@Timeout(120)
class IsolatedChatBackendTest {

    private static IsolatedChatEngine shared;

    @BeforeAll
    static void start() {
        shared = IsolatedChatEngine.open(spec());
    }

    @AfterAll
    static void stop() {
        if (shared != null) shared.close();
    }

    private static LoadSpec spec() {
        return LoadSpec.of("test-model").withFactory(TestEngineFactory.class, Map.of());
    }

    private static ChatEngine.Request request(int tokens, List<String> stops) {
        return ChatEngine.Request.builder(List.of(Message.user("hello")), Sampling.GREEDY)
                .maxOutputTokens(tokens)
                .timeout(Duration.ofSeconds(30))
                .stops(stops)
                .build();
    }

    @Test
    void describesTheModelAsTheChildReportsIt() {
        ChatBackend backend = shared;
        assertEquals("test-model", backend.modelName());
        assertEquals(40, backend.samplingDefaults().topK());
        assertEquals(ChatTemplate.ThinkingPolicy.NONE, backend.thinkingPolicy()); // no markers
        backend.requireThinkingRenderable(false); // the test model has a thinking switch
        assertSame(TestLanguageModel.TOKENIZER, backend.tokenizer()); // built in this process
        assertTrue(backend.plansMediaPositions()); // it has a template...
        UnsupportedOperationException noPlan =
                assertThrows(
                        UnsupportedOperationException.class,
                        () ->
                                backend.mediaPositions(
                                        new Media.Image(new float[] {0, 0, 0}, 1, 1, 3)));
        assertTrue(noPlan.getMessage().contains("media positions"), noPlan.getMessage());
    }

    @Test
    void preparesInTheChildThenCompletes() {
        try (ChatBackend.PreparedRequest p = shared.prepare(request(4, List.of("STOP")))) {
            assertTrue(p.promptTokens() > 0);
            assertEquals(Duration.ofSeconds(30), p.timeout());
            assertEquals(List.of("STOP"), p.stops());
            StringBuilder streamed = new StringBuilder();
            ChatEngine.Completion c =
                    shared.complete(p, ChatEngine.ReplySink.of(d -> streamed.append(d.text())));
            assertEquals("xxxx", c.reply().text());
            assertEquals("xxxx", streamed.toString());
            assertEquals(p.promptTokens(), c.promptTokens());
            // completed once only; closing afterwards is harmless
            assertThrows(
                    IllegalStateException.class,
                    () -> shared.complete(p, ChatEngine.ReplySink.NONE));
        }
    }

    @Test
    void aPreparedRequestClosedUncompletedIsReleasedAndRefused() {
        ChatBackend.PreparedRequest p = shared.prepare(request(2, List.of()));
        p.close();
        p.close();
        assertThrows(
                IllegalStateException.class, () -> shared.complete(p, ChatEngine.ReplySink.NONE));
    }

    @Test
    void requestErrorsAreThrownAtPrepare() {
        // a grammar needs an end-of-turn token, which the test model has not
        ChatEngine.Request constrained =
                ChatEngine.Request.builder(List.of(Message.user("hi")), Sampling.GREEDY)
                        .grammar("root ::= \"x\"")
                        .build();
        UnsupportedOperationException e =
                assertThrows(
                        UnsupportedOperationException.class, () -> shared.prepare(constrained));
        assertTrue(e.getMessage().contains("end-of-turn"), e.getMessage());
    }

    @Test
    void aForeignPreparedRequestIsRefused() {
        ChatBackend.PreparedRequest foreign =
                new ChatBackend.PreparedRequest() {
                    public int promptTokens() {
                        return 0;
                    }

                    public Duration timeout() {
                        return Duration.ZERO;
                    }

                    public List<String> stops() {
                        return List.of();
                    }

                    public void close() {}
                };
        assertThrows(
                IllegalArgumentException.class,
                () -> shared.complete(foreign, ChatEngine.ReplySink.NONE));
    }

    @Test
    void settingsAreCheckedByTheChildAndStreamRunsElsewhere() throws Exception {
        assertThrows(IllegalArgumentException.class, () -> shared.speculationDepth(9));
        assertSame(shared, shared.speculationDepth(0));
        shared.definePrompt(new Conversation(List.of(Message.system("be brief"))));
        CompletableFuture<String> thread = new CompletableFuture<>();
        shared.stream(() -> thread.complete(Thread.currentThread().getName()));
        assertEquals("isolated-chat-stream", thread.get(10, TimeUnit.SECONDS));
    }

    @Test
    void aRestartedChildGetsTheSettingsAgainButNotThePreparedRequests() throws Exception {
        try (IsolatedChatEngine engine = IsolatedChatEngine.open(spec())) {
            engine.speculationDepth(0);
            engine.definePrompt(new Conversation(List.of(Message.system("be brief"))));
            ChatBackend.PreparedRequest p = engine.prepare(request(2, List.of()));
            ProcessHandle child = ProcessHandle.of(engine.health().pid()).orElseThrow();
            child.destroyForcibly();
            child.onExit().get(10, TimeUnit.SECONDS);

            // the next call restarts the child; the hook replays the load and the settings
            assertEquals(
                    "xxx",
                    engine.complete(request(3, List.of()), ChatEngine.ReplySink.NONE)
                            .reply()
                            .text());
            assertEquals(2, engine.health().starts());
            IsolatedException lost =
                    assertThrows(
                            IsolatedException.class,
                            () -> engine.complete(p, ChatEngine.ReplySink.NONE));
            assertTrue(lost.getMessage().contains("prepare it again"), lost.getMessage());
            p.close();
        }
    }

    @Test
    void runsBehindTheLangChain4jProvider() throws Exception {
        IsolatedChatEngine engine = IsolatedChatEngine.open(spec());
        try (JinferChatModel model =
                JinferChatModel.builder()
                        .backend(engine)
                        .temperature(0.0)
                        .maxOutputTokens(5)
                        .build()) {
            assertEquals("xxxxx", model.chat("hello"));
            assertTrue(model.tokenCountEstimator().estimateTokenCountInText("hello") > 0);

            CountDownLatch done = new CountDownLatch(1);
            StringBuilder streamed = new StringBuilder();
            ChatResponse[] last = new ChatResponse[1];
            Throwable[] failure = new Throwable[1];
            model.streaming()
                    .chat(
                            "hello",
                            new StreamingChatResponseHandler() {
                                @Override
                                public void onPartialResponse(String partial) {
                                    streamed.append(partial);
                                }

                                @Override
                                public void onCompleteResponse(ChatResponse response) {
                                    last[0] = response;
                                    done.countDown();
                                }

                                @Override
                                public void onError(Throwable error) {
                                    failure[0] = error;
                                    done.countDown();
                                }
                            });
            assertTrue(done.await(30, TimeUnit.SECONDS));
            assertEquals(null, failure[0]);
            assertEquals("xxxxx", streamed.toString());
            assertEquals("xxxxx", last[0].aiMessage().text());

            assertThrows(
                    IllegalArgumentException.class,
                    () -> JinferChatModel.builder().backend(engine).contextCapacity(64).build());
        }
        // the provider owned the backend: closing it closed the engine
        assertThrows(
                IllegalStateException.class,
                () -> engine.complete(request(1, List.of()), ChatEngine.ReplySink.NONE));
        assertFalse(
                engine.health().state()
                        == com.qxotic.jota.runtime.isolated.IsolatedSupervisor.State.RUNNING);
    }
}
