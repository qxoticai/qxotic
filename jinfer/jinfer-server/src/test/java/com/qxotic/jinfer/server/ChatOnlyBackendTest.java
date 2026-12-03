package com.qxotic.jinfer.server;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatBackend;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.Conversation;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.ReplyParser;
import com.qxotic.jinfer.chat.ServingBackend;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.testkit.TestLanguageModel;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Tokenizer;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Path;
import java.util.Optional;
import java.util.Set;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

/**
 * A server over a {@link ChatBackend} that is not a {@link ServingBackend}: chat works, raw
 * completions are refused, and {@code /props}, {@code /metrics} and the model card leave out what
 * the backend does not report.
 */
class ChatOnlyBackendTest {

    private static ChatEngine engine;
    private static Server.Running server;
    private static final HttpClient CLIENT = HttpClient.newHttpClient();

    @BeforeAll
    static void start() throws Exception {
        Tokenizer tokenizer = TestLanguageModel.TOKENIZER;
        ChatTemplate template =
                (conversation, capacity, sink) -> {
                    for (var message : conversation.messages()) {
                        int[] ids = tokenizer.encodeToArray(message.text());
                        if (ids.length > 0) sink.accept(Batch.prefill(ids));
                    }
                    sink.accept(Batch.step(0));
                    return new ChatTemplate.ReplyState(
                            IntSequence.empty(), ReplyParser.spans(tokenizer));
                };
        var loaded =
                new LoadedModel<>(
                        new TestLanguageModel(),
                        tokenizer,
                        "",
                        Set.of(),
                        new ContentKey("chat-only-backend-test"),
                        Optional.of(template),
                        LoadedModel.SamplingDefaults.NONE);
        engine = new ChatEngine(loaded, "chat-only", PromptCache.Options.DEFAULTS);
        server = Server.start(new ChatOnly(engine), ServerConfig.local(0));
    }

    @AfterAll
    static void stop() {
        server.close();
        engine.close();
    }

    @Test
    void chatWorks() throws Exception {
        HttpResponse<String> chat =
                post(
                        "/v1/chat/completions",
                        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                                + "\"max_tokens\":2,\"temperature\":0}");
        assertEquals(200, chat.statusCode(), chat.body());
        assertTrue(chat.body().contains("\"content\":\"xx\""), chat.body());
    }

    @Test
    void rawCompletionsAreRefused() throws Exception {
        HttpResponse<String> raw = post("/v1/completions", "{\"prompt\":\"hi\",\"max_tokens\":2}");
        assertEquals(400, raw.statusCode(), raw.body());
        assertTrue(raw.body().contains("raw completions are not available"), raw.body());
    }

    @Test
    void propsLeaveOutWhatTheBackendDoesNotReport() throws Exception {
        HttpResponse<String> props = get("/props");
        assertEquals(200, props.statusCode(), props.body());
        assertTrue(props.body().contains("\"model\":\"chat-only\""), props.body());
        assertTrue(props.body().contains("\"sampling\""), props.body());
        assertFalse(props.body().contains("n_ctx"), props.body());
        assertFalse(props.body().contains("prompt_cache"), props.body());
        assertFalse(props.body().contains("speculation"), props.body());
    }

    @Test
    void metricsLeaveOutTheCacheGauges() throws Exception {
        HttpResponse<String> metrics = get("/metrics");
        assertEquals(200, metrics.statusCode(), metrics.body());
        assertTrue(metrics.body().contains("jinfer_queue_depth"), metrics.body());
        assertFalse(metrics.body().contains("jinfer_prompt_cache_session_count"), metrics.body());
        assertFalse(metrics.body().contains("jinfer_media_cache_entry_count"), metrics.body());
    }

    @Test
    void theModelCardIsTextOnlyAndTokenizingStillWorks() throws Exception {
        HttpResponse<String> card = get("/v1/models/chat-only");
        assertEquals(200, card.statusCode(), card.body());
        assertTrue(card.body().contains("\"input_modalities\":[\"text\"]"), card.body());
        HttpResponse<String> tokens = post("/tokenize", "{\"content\":\"hi\"}");
        assertEquals(200, tokens.statusCode(), tokens.body());
        assertTrue(tokens.body().contains("\"tokens\":["), tokens.body());
    }

    private static HttpResponse<String> get(String path) throws Exception {
        return CLIENT.send(
                HttpRequest.newBuilder(uri(path)).GET().build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private static HttpResponse<String> post(String path, String json) throws Exception {
        return CLIENT.send(
                HttpRequest.newBuilder(uri(path))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(json))
                        .build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private static URI uri(String path) {
        return URI.create("http://127.0.0.1:" + server.address().getPort() + path);
    }

    /** Only the {@link ChatBackend} part of an engine, as a third-party backend would be. */
    private record ChatOnly(ChatEngine engine) implements ChatBackend {
        @Override
        public String modelName() {
            return engine.modelName();
        }

        @Override
        public LoadedModel.SamplingDefaults samplingDefaults() {
            return engine.samplingDefaults();
        }

        @Override
        public ChatTemplate.ThinkingPolicy thinkingPolicy() {
            return engine.thinkingPolicy();
        }

        @Override
        public void requireThinkingRenderable(boolean thinking) {
            engine.requireThinkingRenderable(thinking);
        }

        @Override
        public PreparedRequest prepare(ChatEngine.Request request) {
            return engine.prepare(request);
        }

        @Override
        public ChatEngine.Completion complete(PreparedRequest prepared, ChatEngine.ReplySink out) {
            return engine.complete(prepared, out);
        }

        @Override
        public ChatEngine.Completion complete(
                ChatEngine.Request request, ChatEngine.ReplySink out) {
            return engine.complete(request, out);
        }

        @Override
        public void stream(Runnable generation) {
            engine.stream(generation);
        }

        @Override
        public void definePrompt(Conversation prefix) {
            engine.definePrompt(prefix);
        }

        @Override
        public void freezePrompts(Path out) {
            engine.freezePrompts(out);
        }

        @Override
        public ChatBackend speculationDepth(int depth) {
            engine.speculationDepth(depth);
            return this;
        }

        @Override
        public Tokenizer tokenizer() {
            return engine.tokenizer();
        }

        @Override
        public boolean plansMediaPositions() {
            return engine.plansMediaPositions();
        }

        @Override
        public int mediaPositions(Media media) {
            return engine.mediaPositions(media);
        }

        @Override
        public void close() {
            engine.close();
        }
    }
}
