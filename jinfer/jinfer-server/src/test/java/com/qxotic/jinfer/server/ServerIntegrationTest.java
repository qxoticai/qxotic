package com.qxotic.jinfer.server;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.testkit.TestModels;
import java.lang.foreign.Arena;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.net.http.HttpResponse.BodyHandlers;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.TimeUnit;
import jdk.jfr.Recording;
import jdk.jfr.consumer.RecordedEvent;
import jdk.jfr.consumer.RecordingFile;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("integration")
class ServerIntegrationTest {

    private static final String MODEL = "hf.co/LiquidAI/LFM2.5-350M-GGUF/LFM2.5-350M-Q8_0.gguf";
    private static final String VISION_MODEL =
            "hf.co/LiquidAI/LFM2.5-VL-450M-GGUF/LFM2.5-VL-450M-Q8_0.gguf";
    private static final String VISION_PROJECTOR =
            "hf.co/LiquidAI/LFM2.5-VL-450M-GGUF/mmproj-LFM2.5-VL-450m-Q8_0.gguf";

    @Test
    void modelCardReportsTheAttachedVisionProjector() throws Exception {
        Path text = TestModels.require(VISION_MODEL);
        Path projector = TestModels.require(VISION_PROJECTOR);
        try (ChatEngine engine =
                        new ChatEngine(
                                text,
                                Map.of("media", projector),
                                PromptCache.Options.DEFAULTS.withContextCapacity(256));
                Server.Running server = Server.start(engine, ServerConfig.local(0))) {
            String models = get(HttpClient.newHttpClient(), base(server) + "/v1/models").body();
            assertTrue(models.contains("\"supports_image_input\":true"), models);
            assertTrue(models.contains("\"input_modalities\":[\"text\",\"image\"]"), models);
        }
    }

    @Test
    void openAiTransportRunsAgainstARealMemoryViewModel() throws Exception {
        Path path = TestModels.require(MODEL);
        try (ChatEngine engine =
                        new ChatEngine(
                                path,
                                Map.of(),
                                PromptCache.Options.DEFAULTS.withContextCapacity(256));
                Server.Running server = Server.start(engine, ServerConfig.local(0))) {
            String base = "http://127.0.0.1:" + server.address().getPort();
            HttpClient client = HttpClient.newHttpClient();

            assertEquals(200, get(client, base + "/health").statusCode());
            String models = get(client, base + "/v1/models").body();
            assertTrue(models.contains("\"supports_image_input\":false"), models);
            assertTrue(models.contains("\"input_modalities\":[\"text\"]"), models);
            String props = get(client, base + "/props").body();
            assertTrue(props.contains("\"speculation\""));
            assertTrue(props.contains("\"n_ctx\":256"), props);
            assertTrue(props.contains("\"retained_sessions\":"), props);
            assertTrue(props.contains("\"retained_session_limit\":4"), props);
            assertTrue(props.contains("\"state_allocations\":"), props);
            assertTrue(props.contains("\"block_hits\":"), props);
            assertFalse(props.contains("\"hot_sessions\":"), props);
            assertFalse(props.contains("\"hot_hits\":"), props);
            assertEquals(
                    200, post(client, base + "/tokenize", "{\"content\":\"hello\"}").statusCode());
            assertEquals(400, post(client, base + "/tokenize", "{}").statusCode());
            assertEquals(
                    400, post(client, base + "/detokenize", "{\"tokens\":[1.5]}").statusCode());

            HttpResponse<String> completion =
                    post(
                            client,
                            base + "/v1/completions",
                            "{\"prompt\":\"Once upon a time\",\"max_tokens\":2,"
                                    + "\"temperature\":0}");
            assertEquals(200, completion.statusCode(), completion.body());
            assertTrue(completion.body().contains("\"text_completion\""), completion.body());
            assertTrue(completion.body().contains("\"prompt_tokens\""), completion.body());

            HttpResponse<String> constrained =
                    post(
                            client,
                            base + "/v1/completions",
                            "{\"prompt\":\"Once\",\"max_tokens\":4,\"temperature\":0,"
                                    + "\"grammar\":\"root ::= \\\"OK\\\"\"}");
            assertEquals(200, constrained.statusCode(), constrained.body());
            assertTrue(constrained.body().contains("\"text\":\"OK\""), constrained.body());

            HttpResponse<String> stream =
                    post(
                            client,
                            base + "/v1/completions",
                            "{\"prompt\":\"Once upon a time\",\"max_tokens\":2,"
                                    + "\"temperature\":0,\"stream\":true}");
            assertEquals(200, stream.statusCode(), stream.body());
            assertTrue(stream.body().contains("data: [DONE]"), stream.body());

            HttpResponse<String> toolStream =
                    post(
                            client,
                            base + "/v1/responses",
                            "{\"input\":\"Use the weather tool for Zurich\",\"stream\":true,"
                                    + "\"temperature\":0,\"max_output_tokens\":32,"
                                    + "\"tools\":[{\"type\":\"function\",\"name\":\"weather\","
                                    + "\"parameters\":{\"type\":\"object\",\"properties\":{"
                                    + "\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}],"
                                    + "\"tool_choice\":{\"type\":\"function\","
                                    + "\"name\":\"weather\"}}");
            assertEquals(200, toolStream.statusCode(), toolStream.body());
            assertEquals(
                    eventItemIds(toolStream.body(), "response.output_item.added"),
                    eventItemIds(toolStream.body(), "response.output_item.done"),
                    toolStream.body());
            assertTrue(
                    toolStream.body().contains("event: response.function_call_arguments.done"),
                    toolStream.body());
            assertEquals(
                    eventResponseCreatedAt(toolStream.body(), "response.created"),
                    eventResponseCreatedAt(toolStream.body(), "response.completed"),
                    toolStream.body());

            HttpResponse<String> responseStream =
                    post(
                            client,
                            base + "/v1/responses",
                            "{\"input\":\"Say OK\",\"stream\":true,\"temperature\":0,"
                                    + "\"max_output_tokens\":4}");
            assertEquals(200, responseStream.statusCode(), responseStream.body());
            assertTrue(
                    responseStream.body().contains("event: response.content_part.added"),
                    responseStream.body());
            assertTrue(
                    responseStream.body().contains("event: response.content_part.done"),
                    responseStream.body());
            assertTrue(responseStream.body().contains("\"sequence_number\":0"));

            HttpResponse<String> failedResponseStream =
                    post(
                            client,
                            base + "/v1/responses",
                            JsonCodec.stringify(
                                    Map.of(
                                            "input",
                                            "x".repeat(10_000),
                                            "stream",
                                            true,
                                            "max_output_tokens",
                                            1)));
            assertEquals(200, failedResponseStream.statusCode(), failedResponseStream.body());
            assertTrue(
                    failedResponseStream.body().contains("event: error"),
                    failedResponseStream.body());
            assertTrue(
                    failedResponseStream.body().contains("\"type\":\"error\""),
                    failedResponseStream.body());

            String metrics = get(client, base + "/metrics").body();
            assertTrue(metrics.contains("jinfer_generations_completed_total 5"), metrics);
            assertTrue(metrics.contains("jinfer_generation_requests_invalid_total 1"), metrics);
            assertTrue(metrics.contains("jinfer_speculation_accepted_tokens_total 0"), metrics);
        }
    }

    @Test
    void structuredOutputAndTruncationAgreeAcrossBothApisAndStreams() throws Exception {
        Path path = TestModels.require(MODEL);
        Map<String, Object> schema =
                Map.of(
                        "type",
                        "object",
                        "properties",
                        Map.of(
                                "city",
                                Map.of("type", "string"),
                                "answer",
                                Map.of("type", "string")),
                        "required",
                        List.of("city", "answer"),
                        "additionalProperties",
                        false);
        try (ChatEngine engine =
                        new ChatEngine(
                                path,
                                Map.of(),
                                PromptCache.Options.DEFAULTS.withContextCapacity(768));
                Server.Running server = Server.start(engine, ServerConfig.local(0));
                HttpClient client = HttpClient.newHttpClient()) {
            for (boolean responses : List.of(false, true)) {
                for (boolean stream : List.of(false, true)) {
                    for (int budget : List.of(256, 1)) {
                        Map<String, Object> request = new LinkedHashMap<>();
                        request.put("temperature", 0);
                        request.put("reasoning_effort", "none");
                        request.put("stream", stream);
                        if (responses) {
                            request.put("input", "What is the capital of France?");
                            request.put("max_output_tokens", budget);
                            request.put(
                                    "text",
                                    Map.of(
                                            "format",
                                            Map.of(
                                                    "type",
                                                    "json_schema",
                                                    "name",
                                                    "answer",
                                                    "strict",
                                                    true,
                                                    "schema",
                                                    schema)));
                        } else {
                            request.put(
                                    "messages",
                                    List.of(
                                            Map.of(
                                                    "role",
                                                    "user",
                                                    "content",
                                                    "What is the capital of France?")));
                            request.put("max_tokens", budget);
                            request.put(
                                    "response_format",
                                    Map.of(
                                            "type",
                                            "json_schema",
                                            "json_schema",
                                            Map.of(
                                                    "name", "answer", "strict", true, "schema",
                                                    schema)));
                        }
                        String route = responses ? "/v1/responses" : "/v1/chat/completions";
                        HttpResponse<String> reply =
                                post(client, base(server) + route, JsonCodec.stringify(request));
                        assertEquals(200, reply.statusCode(), reply.body());
                        List<Map<String, Object>> chunks =
                                stream
                                        ? eventPayloads(reply.body())
                                        : List.of(
                                                Values.asObject(
                                                        JsonCodec.parse(reply.body()), "reply"));
                        String text;
                        if (responses) {
                            String status = budget == 1 ? "incomplete" : "completed";
                            Map<String, Object> body = chunks.getLast();
                            if (stream) {
                                assertEquals("response." + status, body.get("type"), reply.body());
                                body = Values.asObject(body.get("response"), "response");
                                assertFalse(
                                        reply.body()
                                                .contains(
                                                        "event: response."
                                                                + (budget == 1
                                                                        ? "completed"
                                                                        : "incomplete")
                                                                + "\n"));
                            }
                            assertEquals(status, body.get("status"), reply.body());
                            assertEquals(
                                    budget == 1 ? Map.of("reason", "max_output_tokens") : null,
                                    body.get("incomplete_details"));
                            Map<String, Object> item =
                                    Values.asObject(
                                            Values.asArray(body.get("output"), "output").getFirst(),
                                            "item");
                            assertEquals(status, item.get("status"));
                            text =
                                    Values.stringValue(
                                            Values.asObject(
                                                            Values.asArray(
                                                                            item.get("content"),
                                                                            "content")
                                                                    .getFirst(),
                                                            "part")
                                                    .get("text"),
                                            "");
                            if (stream) {
                                StringBuilder deltas = new StringBuilder();
                                for (Map<String, Object> chunk : chunks)
                                    if ("response.output_text.delta".equals(chunk.get("type")))
                                        deltas.append(chunk.get("delta"));
                                assertEquals(text, deltas.toString());
                            }
                        } else {
                            StringBuilder content = new StringBuilder();
                            String finish = null;
                            for (Map<String, Object> chunk : chunks) {
                                Map<String, Object> choice =
                                        Values.asObject(
                                                Values.asArray(chunk.get("choices"), "choices")
                                                        .getFirst(),
                                                "choice");
                                Map<String, Object> message =
                                        Values.asObject(
                                                choice.get(stream ? "delta" : "message"),
                                                "message");
                                content.append(Values.stringValue(message.get("content"), ""));
                                if (choice.get("finish_reason") != null)
                                    finish = choice.get("finish_reason").toString();
                            }
                            assertEquals(budget == 1 ? "length" : "stop", finish, reply.body());
                            text = content.toString();
                        }
                        if (budget != 1) {
                            Map<String, Object> answer =
                                    Values.asObject(JsonCodec.parse(text), "answer");
                            assertEquals(Set.of("city", "answer"), answer.keySet());
                            assertEquals("Paris", answer.get("city"));
                            // the schema's shape, not its wording: the 350M model's "answer" is a
                            // near-tie ("Paris" or "capital") that flips with suite order
                            assertTrue(
                                    answer.get("answer") instanceof String value
                                            && !value.isBlank(),
                                    text);
                        }
                    }
                }
            }
        }
    }

    private static List<Map<String, Object>> eventPayloads(String body) {
        List<Map<String, Object>> events = new ArrayList<>();
        for (String line : body.split("\n")) {
            if (line.startsWith("data: ") && !line.equals("data: [DONE]"))
                events.add(Values.asObject(JsonCodec.parse(line.substring(6)), "event"));
        }
        return events;
    }

    @Test
    void schemaInstructionsAllowAToolRoundBeforeTheFinalAnswer() throws Exception {
        Map<String, Object> request =
                Values.asObject(
                        JsonCodec.parse(
                                """
                                {
                                  "temperature": 0, "max_tokens": 256, "reasoning_effort": "none",
                                  "messages": [{"role": "user", "content": "Call get_weather with city Paris. Do not answer before getting its result."}],
                                  "tools": [{"type": "function", "function": {
                                    "name": "get_weather", "description": "Get current weather for a city.",
                                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}
                                  }}],
                                  "response_format": {"type": "json_schema", "json_schema": {
                                    "name": "weather", "strict": true,
                                    "schema": {"type": "object", "properties": {"city": {"type": "string"}, "answer": {"type": "string"}}, "required": ["city", "answer"], "additionalProperties": false}
                                  }}
                                }
                                """),
                        "request");
        try (ChatEngine engine =
                        new ChatEngine(
                                TestModels.require(MODEL),
                                Map.of(),
                                PromptCache.Options.DEFAULTS.withContextCapacity(768));
                Server.Running server = Server.start(engine, ServerConfig.local(0));
                HttpClient client = HttpClient.newHttpClient()) {
            String uri = base(server) + "/v1/chat/completions";
            HttpResponse<String> first = post(client, uri, JsonCodec.stringify(request));
            assertEquals(200, first.statusCode(), first.body());
            Map<String, Object> choice = chatChoice(first.body());
            assertEquals("tool_calls", choice.get("finish_reason"), first.body());
            Map<String, Object> message = Values.asObject(choice.get("message"), "message");
            List<Object> calls = Values.asArray(message.get("tool_calls"), "calls");
            assertEquals(1, calls.size());
            Map<String, Object> call = Values.asObject(calls.getFirst(), "call");
            Map<String, Object> function = Values.asObject(call.get("function"), "function");
            assertEquals("get_weather", function.get("name"));
            assertEquals(
                    Map.of("city", "Paris"), JsonCodec.parse(function.get("arguments").toString()));
            List<Object> messages =
                    new ArrayList<>(Values.asArray(request.get("messages"), "messages"));
            messages.add(message);
            messages.add(
                    Map.of(
                            "role",
                            "tool",
                            "tool_call_id",
                            call.get("id"),
                            "content",
                            "Paris is sunny, 18C."));
            request.put("messages", messages);
            HttpResponse<String> second = post(client, uri, JsonCodec.stringify(request));
            assertEquals(200, second.statusCode(), second.body());
            choice = chatChoice(second.body());
            assertEquals("stop", choice.get("finish_reason"), second.body());
            String text =
                    Values.asObject(choice.get("message"), "message").get("content").toString();
            Map<String, Object> answer = Values.asObject(JsonCodec.parse(text), "answer");
            assertEquals("Paris", answer.get("city"));
            assertTrue(
                    answer.get("answer").toString().toLowerCase(Locale.ROOT).contains("sunny"),
                    text);
        }
    }

    /** A schema keyword the grammar cannot enforce is a 400 naming it, before any decoding. */
    @Test
    void anUnenforceableSchemaKeywordIsABadRequest() throws Exception {
        try (ChatEngine engine = engine(TestModels.require(MODEL), PromptCache.Options.DEFAULTS);
                Server.Running server = Server.start(engine, ServerConfig.local(0));
                HttpClient client = HttpClient.newHttpClient()) {
            HttpResponse<String> reply =
                    post(
                            client,
                            base(server) + "/v1/chat/completions",
                            """
                            {"messages": [{"role": "user", "content": "How old?"}], "max_tokens": 8,
                             "response_format": {"type": "json_schema", "json_schema": {"name": "age",
                               "schema": {"type": "number", "minimum": 0}}}}
                            """);
            assertEquals(400, reply.statusCode(), reply.body());
            assertTrue(reply.body().contains("minimum"), reply.body());
        }
    }

    private static Map<String, Object> chatChoice(String body) {
        Map<String, Object> response = Values.asObject(JsonCodec.parse(body), "response");
        return Values.asObject(
                Values.asArray(response.get("choices"), "choices").getFirst(), "choice");
    }

    @Test
    void healthIsOpenWhenEverythingElseNeedsTheKey() throws Exception {
        // liveness probes carry no key; the inference routes still do
        Path path = TestModels.require(MODEL);
        try (ChatEngine engine = engine(path, PromptCache.Options.DEFAULTS);
                Server.Running server =
                        Server.start(
                                engine,
                                ServerConfig.local(0)
                                        .withAccess(
                                                new ServerConfig.Access("secret", Set.of("*"))))) {
            HttpClient client = HttpClient.newHttpClient();
            HttpResponse<String> health =
                    client.send(
                            HttpRequest.newBuilder(URI.create(base(server) + "/health")).build(),
                            BodyHandlers.ofString());
            assertEquals(200, health.statusCode(), health.body());
            HttpResponse<String> models =
                    client.send(
                            HttpRequest.newBuilder(URI.create(base(server) + "/v1/models")).build(),
                            BodyHandlers.ofString());
            assertEquals(401, models.statusCode());
        }
    }

    @Test
    void closeAnswersQueuedCallersBeforeStoppingHttp() throws Exception {
        // a caller queued behind the running generation must receive its 503 while the server
        // can still deliver it; stopping HTTP first parked it for the whole stop delay and then
        // reset the connection
        Path path = TestModels.require(MODEL);
        try (ChatEngine engine = engine(path, PromptCache.Options.DEFAULTS)) {
            Server.Running server = Server.start(engine, ServerConfig.local(0));
            HttpClient client = HttpClient.newHttpClient();
            String slow = "{\"prompt\":\"Once upon a time\",\"max_tokens\":300,\"temperature\":0}";
            String quick = "{\"prompt\":\"Once\",\"max_tokens\":1,\"temperature\":0}";
            var running = client.sendAsync(request(base(server), slow), BodyHandlers.ofString());
            Thread.sleep(500); // generating
            var queued = client.sendAsync(request(base(server), quick), BodyHandlers.ofString());
            Thread.sleep(300); // queued behind it
            Thread closer = new Thread(server::close, "closer");
            closer.start();
            HttpResponse<String> answer = queued.get(10, TimeUnit.SECONDS);
            assertEquals(503, answer.statusCode(), answer.body());
            closer.join();
            running.handle((r, t) -> null).get(30, TimeUnit.SECONDS); // either outcome is fine
        }
    }

    private static HttpRequest request(String base, String body) {
        return HttpRequest.newBuilder(URI.create(base + "/v1/completions"))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body))
                .build();
    }

    @Test
    void grammarRefusalAndTransportRestartAreRealLifecycleBoundaries() throws Exception {
        Path path = TestModels.require(MODEL);
        try (ChatEngine engine = engine(path, PromptCache.Options.DEFAULTS)) {
            ServerConfig local = ServerConfig.local(0);
            ServerConfig noGrammar = local.withLimits(local.limits().withGrammar(false));
            try (Server.Running first = Server.start(engine, noGrammar)) {
                HttpResponse<String> refused =
                        post(
                                HttpClient.newHttpClient(),
                                base(first) + "/v1/completions",
                                "{\"prompt\":\"x\",\"max_tokens\":1,"
                                        + "\"grammar\":\"root ::= \\\"x\\\"\"}");
                assertEquals(400, refused.statusCode(), refused.body());
            }
            // Running owns only the transport: the same engine starts a fresh listener and works.
            try (Server.Running second = Server.start(engine, ServerConfig.local(0))) {
                assertEquals(
                        200,
                        post(
                                        HttpClient.newHttpClient(),
                                        base(second) + "/v1/completions",
                                        "{\"prompt\":\"Once\",\"max_tokens\":1,"
                                                + "\"temperature\":0}")
                                .statusCode());
            }
        }
    }

    @Test
    void writableCatalogRestoresAfterRestart() throws Exception {
        Path path = TestModels.require(MODEL);
        Path catalog = Files.createTempDirectory("jinfer-server-cache").resolve("prompts.jkvf");
        PromptCache.Options options =
                PromptCache.Options.DEFAULTS.withContextCapacity(256).withCatalog(catalog, false);
        String body =
                "{\"messages\":[{\"role\":\"user\",\"content\":"
                        + "\"The capital of France is Paris. Reply with one word.\"}],"
                        + "\"max_tokens\":2,\"temperature\":0}";
        HttpClient client = HttpClient.newHttpClient();

        try (ChatEngine first = engine(path, options)) {
            try (Server.Running server = Server.start(first, ServerConfig.local(0))) {
                assertEquals(
                        200,
                        post(client, base(server) + "/v1/chat/completions", body).statusCode());
            }
            first.savePrompts();
        }
        assertTrue(Files.size(catalog) > 0, "writable catalog stayed empty");

        try (ChatEngine second = engine(path, options.withCatalog(catalog, true));
                Server.Running server = Server.start(second, ServerConfig.local(0))) {
            HttpResponse<String> response =
                    post(client, base(server) + "/v1/chat/completions", body);
            assertEquals(200, response.statusCode(), response.body());
            assertTrue(cachedTokens(response.body()) > 0, response.body());
        }
    }

    @Test
    void metricsArePerServerAndTelemetryIsEmittedOnce() throws Exception {
        Path path = TestModels.require(MODEL);
        Path recordingFile = Files.createTempFile("jinfer-server", ".jfr");
        try (ChatEngine engine = engine(path, PromptCache.Options.DEFAULTS);
                Server.Running busy = Server.start(engine, ServerConfig.local(0));
                Server.Running idle = Server.start(engine, ServerConfig.local(0));
                Recording recording = new Recording()) {
            recording.enable("jinfer.Inference");
            recording.start();
            assertEquals(
                    200,
                    post(
                                    HttpClient.newHttpClient(),
                                    base(busy) + "/v1/completions",
                                    "{\"prompt\":\"Once\",\"max_tokens\":1," + "\"temperature\":0}")
                            .statusCode());
            recording.stop();
            recording.dump(recordingFile);

            assertEquals(
                    1,
                    counter(
                            get(base(busy) + "/metrics").body(),
                            "jinfer_generations_completed_total"));
            assertEquals(
                    0,
                    counter(
                            get(base(idle) + "/metrics").body(),
                            "jinfer_generations_completed_total"));
        }
        List<RecordedEvent> events = new ArrayList<>();
        try (RecordingFile recording = new RecordingFile(recordingFile)) {
            while (recording.hasMoreEvents()) {
                RecordedEvent event = recording.readEvent();
                if (event.getEventType().getName().equals("jinfer.Inference")) events.add(event);
            }
        }
        assertEquals(1, events.size());
        RecordedEvent event = events.getFirst();
        assertTrue(event.getLong("timeToFirstToken") > 0);
        assertTrue(event.getLong("timeToFirstToken") <= event.getDuration().toNanos());
    }

    @Test
    void seedlessJinjaFallbackAnswers() throws Exception {
        Path path = TestModels.require(MODEL);
        try (Arena weights = Arena.ofShared()) {
            LoadedModel<?> nativeModel = Models.load(path, weights);
            LoadedModel<?> jinjaModel =
                    new LoadedModel<>(
                            nativeModel.model(),
                            nativeModel.tokenizer(),
                            nativeModel.chatTemplateSource(),
                            nativeModel.stopTokens(),
                            nativeModel.seed(),
                            Optional.empty(),
                            nativeModel.samplingDefaults());
            try (ChatEngine engine =
                            new ChatEngine(
                                    jinjaModel,
                                    path.getFileName().toString(),
                                    PromptCache.Options.DEFAULTS.withContextCapacity(256));
                    Server.Running server = Server.start(engine, ServerConfig.local(0))) {
                HttpResponse<String> response =
                        post(
                                HttpClient.newHttpClient(),
                                base(server) + "/v1/chat/completions",
                                "{\"messages\":[{\"role\":\"user\","
                                        + "\"content\":\"Say hi\"}],\"max_tokens\":2}");
                assertEquals(200, response.statusCode(), response.body());
                assertFalse(response.body().isBlank());
            }
        }
    }

    @Test
    void closingTheServerCutsTheReplyInFlight() throws Exception {
        Path path = TestModels.require(MODEL);
        try (ChatEngine engine =
                        new ChatEngine(
                                path,
                                Map.of(),
                                PromptCache.Options.DEFAULTS.withContextCapacity(2048));
                Server.Running server = Server.start(engine, ServerConfig.local(0));
                HttpClient client = HttpClient.newHttpClient()) {
            HttpResponse<java.util.stream.Stream<String>> response =
                    client.send(
                            HttpRequest.newBuilder(
                                            URI.create(base(server) + "/v1/chat/completions"))
                                    .header("Content-Type", "application/json")
                                    .POST(
                                            HttpRequest.BodyPublishers.ofString(
                                                    """
                                                    {"stream": true, "max_tokens": 1500, "messages": [
                                                      {"role": "user", "content": "Write a very long story."}]}
                                                    """))
                                    .build(),
                            BodyHandlers.ofLines());
            var lines = response.body().iterator();
            lines.next(); // the reply is in flight
            server.close();
            StringBuilder rest = new StringBuilder();
            lines.forEachRemaining(line -> rest.append(line).append('\n'));
            assertTrue(
                    rest.toString().contains("\"finish_reason\":\"cancelled\""), rest.toString());
        }
    }

    private static ChatEngine engine(Path path, PromptCache.Options options) {
        return new ChatEngine(path, Map.of(), options.withContextCapacity(256));
    }

    private static String base(Server.Running server) {
        return "http://127.0.0.1:" + server.address().getPort();
    }

    @SuppressWarnings("unchecked")
    private static long cachedTokens(String body) {
        Map<String, Object> usage =
                (Map<String, Object>) ((Map<String, Object>) JsonCodec.parse(body)).get("usage");
        return usage.get("prompt_tokens_details") instanceof Map<?, ?> details
                        && details.get("cached_tokens") instanceof Number cached
                ? cached.longValue()
                : 0;
    }

    private static long counter(String exposition, String name) {
        for (String line : exposition.split("\\n")) {
            if (line.startsWith(name + " ")) {
                return (long) Double.parseDouble(line.substring(name.length() + 1));
            }
        }
        throw new AssertionError("missing " + name + " in:\n" + exposition);
    }

    private static List<String> eventItemIds(String body, String event) {
        List<String> ids = new ArrayList<>();
        for (String frame : body.split("\\n\\n")) {
            if (!frame.startsWith("event: " + event + "\n")) continue;
            int data = frame.indexOf("data: ");
            Map<String, Object> payload =
                    Values.asObject(JsonCodec.parse(frame.substring(data + 6)), "event");
            Map<String, Object> item = Values.asObject(payload.get("item"), "event.item");
            ids.add(Values.stringValue(item.get("id"), ""));
        }
        return ids;
    }

    private static long eventResponseCreatedAt(String body, String event) {
        for (String frame : body.split("\\n\\n")) {
            if (!frame.startsWith("event: " + event + "\n")) continue;
            int data = frame.indexOf("data: ");
            Map<String, Object> payload =
                    Values.asObject(JsonCodec.parse(frame.substring(data + 6)), "event");
            Map<String, Object> response =
                    Values.asObject(payload.get("response"), "event.response");
            return Values.longValue(response.get("created_at"), "created_at", -1);
        }
        throw new AssertionError("Missing event " + event);
    }

    private static HttpResponse<String> get(HttpClient client, String uri) throws Exception {
        return client.send(
                HttpRequest.newBuilder(URI.create(uri)).GET().build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private static HttpResponse<String> get(String uri) throws Exception {
        return get(HttpClient.newHttpClient(), uri);
    }

    private static HttpResponse<String> post(HttpClient client, String uri, String body)
            throws Exception {
        return client.send(
                HttpRequest.newBuilder(URI.create(uri))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body))
                        .build(),
                HttpResponse.BodyHandlers.ofString());
    }

    /** The stalled-write reaper is per server and dies with it: no resident thread after close. */
    @Test
    void eachServerOwnsItsReaper() throws Exception {
        Path path = TestModels.require(MODEL);
        try (ChatEngine engine =
                new ChatEngine(
                        path, Map.of(), PromptCache.Options.DEFAULTS.withContextCapacity(64))) {
            Server.Running first = Server.start(engine, ServerConfig.local(0));
            Server.Running second = Server.start(engine, ServerConfig.local(0));
            assertEquals(2, reapers(), "one reaper per running server");
            first.close();
            waitUntilReapers(1);
            second.close();
            waitUntilReapers(0);
        }
    }

    private static int reapers() {
        int n = 0;
        for (Thread t : Thread.getAllStackTraces().keySet())
            if (t.getName().equals("sse-write-reaper") && t.isAlive()) n++;
        return n;
    }

    private static void waitUntilReapers(int expected) throws InterruptedException {
        long deadline = System.nanoTime() + 5_000_000_000L;
        while (reapers() != expected && System.nanoTime() < deadline) Thread.sleep(20);
        assertEquals(expected, reapers(), "reapers alive after close");
    }
}
