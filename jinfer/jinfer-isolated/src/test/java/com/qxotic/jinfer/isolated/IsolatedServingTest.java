package com.qxotic.jinfer.isolated;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.chat.ChatBackend;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.ServingBackend;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jinfer.server.Server;
import com.qxotic.jinfer.server.ServerConfig;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

/**
 * {@link IsolatedChatEngine} as a {@link ServingBackend}: what the OpenAI-compatible server reads
 * beyond chat, alone and behind a real {@link Server}.
 */
@Timeout(120)
class IsolatedServingTest {

    private static final HttpClient CLIENT = HttpClient.newHttpClient();
    private static IsolatedChatEngine isolated;
    private static ChatEngine local; // the same model in this process, for comparison

    @BeforeAll
    static void start() {
        isolated = IsolatedChatEngine.open(spec());
        local = new TestEngineFactory().open(spec());
    }

    @AfterAll
    static void stop() {
        if (isolated != null) isolated.close();
        if (local != null) local.close();
    }

    private static LoadSpec spec() {
        return LoadSpec.of("test-model").withFactory(TestEngineFactory.class, Map.of());
    }

    @Test
    void reportsTheFactsOfTheChildsEngine() {
        assertEquals(local.facts(), isolated.facts());
    }

    @Test
    void preparesARawPromptInTheChild() {
        int[] prompt = local.tokenizer().encodeToArray("hello");
        try (ChatBackend.PreparedRequest remote =
                        isolated.prepareRaw(
                                prompt,
                                Sampling.GREEDY,
                                3,
                                Duration.ofSeconds(30),
                                null,
                                List.of("STOP"));
                ChatBackend.PreparedRequest here =
                        local.prepareRaw(
                                prompt,
                                Sampling.GREEDY,
                                3,
                                Duration.ofSeconds(30),
                                null,
                                List.of("STOP"))) {
            assertEquals(here.promptTokens(), remote.promptTokens());
            assertEquals(List.of("STOP"), remote.stops());
            assertEquals(Duration.ofSeconds(30), remote.timeout());
            assertEquals(
                    local.complete(here, ChatEngine.ReplySink.NONE).reply().text(),
                    isolated.complete(remote, ChatEngine.ReplySink.NONE).reply().text());
        }
    }

    @Test
    void rawPromptErrorsAreThrownAtPrepare() {
        // checked by the child's engine, rethrown with its type
        IllegalArgumentException empty =
                assertThrows(
                        IllegalArgumentException.class,
                        () ->
                                isolated.prepareRaw(
                                        new int[0],
                                        Sampling.GREEDY,
                                        3,
                                        Duration.ZERO,
                                        null,
                                        List.of()));
        assertTrue(empty.getMessage().contains("at least one token"), empty.getMessage());
        // checked here, as locally
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        isolated.prepareRaw(
                                new int[] {1},
                                Sampling.GREEDY,
                                3,
                                Duration.ZERO,
                                null,
                                List.of("")));
    }

    @Test
    void readsTheCachesAndSpeculationDepthOfTheChild() {
        isolated.complete(
                ChatEngine.Request.builder(
                                List.of(com.qxotic.jinfer.chat.Message.user("hi")), Sampling.GREEDY)
                        .maxOutputTokens(2)
                        .build());
        assertEquals(
                local.cacheSample().retainedSessionLimit(),
                isolated.cacheSample().retainedSessionLimit());
        assertTrue(
                isolated.cacheSample().retainedSessions() >= 1, isolated.cacheSample().toString());
        assertEquals(
                local.mediaCacheSample().budgetBytes(), isolated.mediaCacheSample().budgetBytes());
        try {
            isolated.speculationDepth(3);
            assertEquals(3, isolated.speculationDepth());
        } finally {
            isolated.speculationDepth(0);
        }
        assertEquals(0, isolated.speculationDepth());
    }

    @Test
    void servesOpenAiRequestsFromTheChild() throws Exception {
        try (Server.Running server = Server.start(isolated, ServerConfig.local(0))) {
            String base = "http://127.0.0.1:" + server.address().getPort();

            HttpResponse<String> props = get(base + "/props");
            assertEquals(200, props.statusCode(), props.body());
            assertTrue(
                    props.body().contains("\"n_ctx\":" + isolated.facts().contextCapacity()),
                    props.body());
            assertTrue(props.body().contains("\"prompt_cache\""), props.body());

            HttpResponse<String> raw =
                    post(
                            base + "/v1/completions",
                            "{\"prompt\":\"hello\",\"max_tokens\":3,\"temperature\":0}");
            assertEquals(200, raw.statusCode(), raw.body());
            assertTrue(raw.body().contains("\"text\":\"xxx\""), raw.body());

            HttpResponse<String> chat =
                    post(
                            base + "/v1/chat/completions",
                            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
                                    + "\"max_tokens\":2,\"temperature\":0}");
            assertEquals(200, chat.statusCode(), chat.body());
            assertTrue(chat.body().contains("\"content\":\"xx\""), chat.body());

            HttpResponse<String> metrics = get(base + "/metrics");
            assertEquals(200, metrics.statusCode(), metrics.body());
            assertTrue(
                    metrics.body().contains("jinfer_prompt_cache_session_count"), metrics.body());
        }
    }

    private static HttpResponse<String> get(String uri) throws Exception {
        return CLIENT.send(
                HttpRequest.newBuilder(URI.create(uri)).GET().build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private static HttpResponse<String> post(String uri, String json) throws Exception {
        return CLIENT.send(
                HttpRequest.newBuilder(URI.create(uri))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(json))
                        .build(),
                HttpResponse.BodyHandlers.ofString());
    }
}
