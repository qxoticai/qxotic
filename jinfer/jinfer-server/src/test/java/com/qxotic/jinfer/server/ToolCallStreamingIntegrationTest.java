package com.qxotic.jinfer.server;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.testkit.TestModels;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse.BodyHandlers;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/** Tool calls on the chat-completions stream, with a model that writes the function-tag syntax. */
@Tag("integration")
class ToolCallStreamingIntegrationTest {
    private static final String MODEL = "hf.co/unsloth/Qwen3.5-2B-GGUF/Qwen3.5-2B-Q8_0.gguf";

    private static final String TOOLS =
            """
            "tools": [{"type": "function", "function": {"name": "write",
              "description": "Write a file.", "parameters": {"type": "object", "properties": {
                "path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"]}}}]
            """;

    private static final String ASK =
            """
            "temperature": 0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": "Create the file notes/hello.txt containing \
            a four line poem about the sea. Use the write tool."}]
            """;

    private static ChatEngine engine;
    private static Server.Running streaming;
    private static Server.Running whole;
    private static final HttpClient client = HttpClient.newHttpClient();

    @BeforeAll
    static void start() throws Exception {
        engine =
                new ChatEngine(
                        TestModels.require(MODEL),
                        Map.of(),
                        PromptCache.Options.DEFAULTS.withContextCapacity(2048));
        ServerConfig config = ServerConfig.local(0);
        ServerConfig.Defaults d = config.defaults();
        assertTrue(d.streamToolCalls(), "tool calls stream unless switched off");
        streaming = Server.start(engine, config);
        whole =
                Server.start(
                        engine,
                        config.withDefaults(
                                new ServerConfig.Defaults(
                                        d.sampling(),
                                        d.maxOutputTokens(),
                                        d.think(),
                                        d.rawPrompt(),
                                        d.maxReasoningTokens(),
                                        d.reasoningCutoffMessage(),
                                        false)));
    }

    @AfterAll
    static void stop() {
        if (streaming != null) streaming.close();
        if (whole != null) whole.close();
        if (engine != null) engine.close();
    }

    /** One call as a client assembles it from a stream. */
    private record Call(String id, String name, StringBuilder arguments, int events) {
        Call more(String fragment) {
            arguments.append(fragment);
            return new Call(id, name, arguments, events + 1);
        }

        Map<String, Object> parsed() {
            return Values.asObject(JsonCodec.parse(arguments.toString()), "arguments");
        }
    }

    /** A stream as a client reads it: its events, its calls, and how it ended. */
    private record Stream(
            List<Map<String, Object>> events,
            List<Call> calls,
            String finishReason,
            boolean done) {}

    private static Stream stream(Server.Running server, String body) throws Exception {
        String sse = post(server, "{\"stream\": true, " + body + "}");
        List<Map<String, Object>> events = new ArrayList<>();
        List<Call> calls = new ArrayList<>();
        String finish = null;
        for (String line : sse.split("\n")) {
            if (!line.startsWith("data: {")) continue;
            Map<String, Object> event =
                    Values.asObject(JsonCodec.parse(line.substring(6)), "event");
            events.add(event);
            for (Object raw : Values.asArray(event.get("choices"), "choices")) {
                Map<String, Object> choice = Values.asObject(raw, "choice");
                if (choice.get("finish_reason") instanceof String reason) finish = reason;
                Map<String, Object> delta = Values.asObject(choice.get("delta"), "delta");
                if (delta.get("tool_calls") == null) continue;
                for (Object entry : Values.asArray(delta.get("tool_calls"), "tool_calls")) {
                    Map<String, Object> call = Values.asObject(entry, "call");
                    int index = ((Number) call.get("index")).intValue();
                    Map<String, Object> function = Values.asObject(call.get("function"), "f");
                    String fragment = (String) function.get("arguments");
                    if (index == calls.size()) {
                        assertEquals("function", call.get("type"), line);
                        assertFalse(
                                fragment.isEmpty(),
                                "a client reports a call from its first"
                                        + " argument text: "
                                        + line);
                        calls.add(
                                new Call(
                                        (String) call.get("id"),
                                        (String) function.get("name"),
                                        new StringBuilder(fragment),
                                        1));
                    } else {
                        assertEquals(calls.size() - 1, index, "calls arrive one after another");
                        assertNull(call.get("id"), "only a call's first event carries its id");
                        assertNull(function.get("name"), "and its name: " + line);
                        calls.set(index, calls.get(index).more(fragment));
                    }
                }
            }
        }
        return new Stream(events, calls, finish, sse.endsWith("data: [DONE]\n\n"));
    }

    private static String post(Server.Running server, String body) throws Exception {
        var response =
                client.send(
                        HttpRequest.newBuilder(
                                        URI.create(
                                                "http://127.0.0.1:"
                                                        + server.address().getPort()
                                                        + "/v1/chat/completions"))
                                .header("Content-Type", "application/json")
                                .POST(HttpRequest.BodyPublishers.ofString(body))
                                .build(),
                        BodyHandlers.ofString());
        assertEquals(200, response.statusCode(), response.body());
        return response.body();
    }

    private static void assertWritesTheFile(Call call) {
        assertEquals("write", call.name());
        assertTrue(call.id().startsWith("call_"), call.id());
        assertEquals("notes/hello.txt", call.parsed().get("path"));
        assertTrue(call.parsed().get("content") instanceof String poem && !poem.isBlank());
    }

    @Test
    void aCallStreamsItsNameThenItsArgumentsInFragments() throws Exception {
        Stream reply = stream(streaming, "\"max_tokens\": 400, " + ASK + ", " + TOOLS);

        assertEquals(1, reply.calls().size());
        Call call = reply.calls().get(0);
        assertWritesTheFile(call);
        assertTrue(call.events() > 5, "the arguments arrive as written: " + call.events());
        assertEquals("tool_calls", reply.finishReason());
        assertTrue(reply.done());
    }

    @Test
    void switchedOffACallArrivesWholeInOneEvent() throws Exception {
        Stream reply = stream(whole, "\"max_tokens\": 400, " + ASK + ", " + TOOLS);

        assertEquals(1, reply.calls().size());
        assertWritesTheFile(reply.calls().get(0));
        assertEquals(1, reply.calls().get(0).events());
        assertEquals("tool_calls", reply.finishReason());
        assertTrue(reply.done());
    }

    @Test
    void aForcedCallArrivesWholeEitherWay() throws Exception {
        String forced =
                "\"max_tokens\": 400, \"tool_choice\": {\"type\": \"function\", \"function\":"
                        + " {\"name\": \"write\"}}, "
                        + ASK
                        + ", "
                        + TOOLS;
        for (Server.Running server : List.of(streaming, whole)) {
            Stream reply = stream(server, forced);
            assertEquals(1, reply.calls().size());
            assertWritesTheFile(reply.calls().get(0));
            assertEquals(1, reply.calls().get(0).events());
            assertEquals("tool_calls", reply.finishReason());
        }
    }

    @Test
    void aReplyThatIsNotStreamedCarriesTheSameCall() throws Exception {
        for (Server.Running server : List.of(streaming, whole)) {
            Map<String, Object> reply =
                    Values.asObject(
                            JsonCodec.parse(
                                    post(
                                            server,
                                            "{\"max_tokens\": 400, " + ASK + ", " + TOOLS + "}")),
                            "reply");
            Map<String, Object> choice =
                    Values.asObject(Values.asArray(reply.get("choices"), "choices").get(0), "c");
            assertEquals("tool_calls", choice.get("finish_reason"));
            Map<String, Object> message = Values.asObject(choice.get("message"), "message");
            Map<String, Object> call =
                    Values.asObject(Values.asArray(message.get("tool_calls"), "calls").get(0), "c");
            Map<String, Object> function = Values.asObject(call.get("function"), "function");
            assertWritesTheFile(
                    new Call(
                            (String) call.get("id"),
                            (String) function.get("name"),
                            new StringBuilder((String) function.get("arguments")),
                            1));
        }
    }

    @Test
    void usageFollowsAStreamedCall() throws Exception {
        Stream reply =
                stream(
                        streaming,
                        "\"max_tokens\": 400, \"stream_options\": {\"include_usage\": true}, "
                                + ASK
                                + ", "
                                + TOOLS);

        assertWritesTheFile(reply.calls().get(0));
        Map<String, Object> last = reply.events().get(reply.events().size() - 1);
        assertEquals(List.of(), last.get("choices"));
        Map<String, Object> usage = Values.asObject(last.get("usage"), "usage");
        assertTrue(((Number) usage.get("completion_tokens")).intValue() > 0, usage.toString());
    }

    @Test
    void aCallCutByTheTokenBudgetLeavesJsonUnclosed() throws Exception {
        Stream reply = stream(streaming, "\"max_tokens\": 24, " + ASK + ", " + TOOLS);

        assertEquals("length", reply.finishReason());
        assertEquals(1, reply.calls().size(), "the call had begun when the budget ran out");
        Call call = reply.calls().get(0);
        assertEquals("write", call.name());
        assertTrue(
                call.arguments().toString().contains("notes/hello.txt"),
                call.arguments().toString());
        assertThrows(RuntimeException.class, call::parsed);
    }

    @Test
    void aStreamedCallAndItsResultContinueTheConversation() throws Exception {
        Call call = stream(streaming, "\"max_tokens\": 400, " + ASK + ", " + TOOLS).calls().get(0);

        Map<String, Object> function = new LinkedHashMap<>();
        function.put("name", call.name());
        function.put("arguments", call.arguments().toString());
        String turn =
                JsonCodec.stringify(
                        List.of(
                                JsonCodec.object(
                                        "role",
                                        "user",
                                        "content",
                                        "Create the file notes/hello.txt containing a four line"
                                                + " poem about the sea. Use the write tool."),
                                JsonCodec.object(
                                        "role",
                                        "assistant",
                                        "content",
                                        "",
                                        "tool_calls",
                                        List.of(
                                                JsonCodec.object(
                                                        "id",
                                                        call.id(),
                                                        "type",
                                                        "function",
                                                        "function",
                                                        function))),
                                JsonCodec.object(
                                        "role",
                                        "tool",
                                        "tool_call_id",
                                        call.id(),
                                        "content",
                                        "wrote notes/hello.txt")));
        Stream reply =
                stream(
                        streaming,
                        "\"max_tokens\": 200, \"temperature\": 0, \"reasoning_effort\": \"none\","
                                + " \"messages\": "
                                + turn
                                + ", "
                                + TOOLS);

        assertEquals("stop", reply.finishReason());
        assertEquals(List.of(), reply.calls());
    }

    @Test
    void anEditCallWithAnArrayParameterStreamsInFragments() throws Exception {
        String editTool =
                """
                "tools": [{"type": "function", "function": {"name": "edit",
                  "description": "Edit a file by exact text replacement.",
                  "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"},
                    "edits": {"type": "array", "items": {"type": "object", "properties": {
                      "oldText": {"type": "string"}, "newText": {"type": "string"}},
                      "required": ["oldText", "newText"]}}},
                    "required": ["path", "edits"]}}}]
                """;
        String askEdit =
                """
                "temperature": 0, "reasoning_effort": "none",
                "messages": [{"role": "user", "content": "Edit notes/hello.txt using the edit tool. \
                Replace:\\nOld waves roll gently to the shore\\nUnderneath a silver moonlit sky\\nWhite foam \
                dances forevermore\\nwith:\\nBright waves crash boldly on the rocks\\nBeneath a golden morning \
                sun\\nClear spray rises as ocean locks"}]
                """;
        Stream reply = stream(streaming, "\"max_tokens\": 400, " + askEdit + ", " + editTool);

        assertEquals(1, reply.calls().size());
        Call call = reply.calls().get(0);
        assertEquals("edit", call.name());
        assertTrue(call.events() > 5, "array edits should stream incrementally: " + call.events());
        Map<String, Object> parsed = call.parsed();
        assertEquals("notes/hello.txt", parsed.get("path"));
        assertTrue(
                parsed.get("edits") instanceof List<?> edits && !edits.isEmpty(),
                parsed.toString());
        Map<?, ?> first = Values.asObject(((List<?>) parsed.get("edits")).get(0), "edit[0]");
        assertTrue(first.get("oldText") instanceof String o && !o.isBlank(), first.toString());
        assertTrue(first.get("newText") instanceof String n && !n.isBlank(), first.toString());
        assertEquals("tool_calls", reply.finishReason());
        assertTrue(reply.done());
    }
}
