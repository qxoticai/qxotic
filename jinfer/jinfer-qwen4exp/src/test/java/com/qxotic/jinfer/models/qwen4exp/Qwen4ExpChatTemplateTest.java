package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.Conversation;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.ReplyParser;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.chat.ToolCallSyntax;
import com.qxotic.jinfer.chat.UnsupportedConversation;
import com.qxotic.jinfer.jinja.JinjaRenderer;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.testkit.TestModels;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.gguf.GGUFTokenizerLoader;
import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * The codec against the GGUF's own Jinja {@code tokenizer.chat_template}, rendered and then
 * tokenized with special tokens parsed (llama.cpp's path): every prompt shape, id for id, at
 * several batch capacities.
 */
@Tag("integration")
final class Qwen4ExpChatTemplateTest {
    private static Tokenizer tokenizer;
    private static String jinja;

    @BeforeAll
    static void loadTokenizer() throws Exception {
        Path path = TestModels.require(Qwen4ExpTextParityTest.model("Q4_K_M"));
        try (FileChannel file = FileChannel.open(path)) {
            GGUF gguf = ModelLoader.readGguf(file, path.toString());
            tokenizer = GGUFTokenizerLoader.createBuilderWithBuiltins().build().fromGGUF(gguf);
            jinja = gguf.getString("tokenizer.chat_template");
        }
    }

    private static Tool weather() {
        Map<String, Object> city = new LinkedHashMap<>();
        city.put("type", "string");
        city.put("description", "City name, e.g. \"Paris\"");
        Map<String, Object> parameters = new LinkedHashMap<>();
        parameters.put("type", "object");
        parameters.put("properties", Map.of("city", city));
        parameters.put("required", List.of("city"));
        return Tool.of("get_weather", "Get the weather for a city", parameters);
    }

    private static Tool bare() {
        Map<String, Object> function = new LinkedHashMap<>();
        function.put("name", "now");
        function.put("description", "Current time, UTC");
        return new Tool("now", function); // no envelope: the template wraps it
    }

    private static Message call(String reasoning, String text, Content.ToolCall... calls) {
        List<Content> parts = new ArrayList<>();
        if (!reasoning.isEmpty()) parts.add(new Content.Reasoning(reasoning));
        if (!text.isEmpty()) parts.add(new Content.Text(text));
        parts.addAll(List.of(calls));
        return new Message(Role.ASSISTANT, parts);
    }

    private static Message result(String id, String text) {
        return new Message(Role.TOOL, List.of(new Content.ToolResult(id, text)));
    }

    private static List<List<Message>> plainShapes() {
        return List.of(
                List.of(Message.user("Hello")),
                List.of(Message.system("Be concise."), Message.user("Unicode ñ漢字 🙂")),
                List.of(Message.user("  leading and trailing spaces stay \n\n")),
                List.of(
                        Message.system("You are terse."),
                        new Message(Role.DEVELOPER, "Answer in French."),
                        Message.user("2+2?")),
                List.of(Message.user("2+2?"), Message.assistant("  Four\n"), Message.user("3+3?")),
                List.of(
                        Message.user("2+2?"),
                        call("  The user wants a sum.\n", "Four"),
                        Message.user("3+3?"),
                        call("", "Six"),
                        Message.user("and 4+4?")),
                List.of(Message.user("")),
                List.of(Message.user("a"), Message.assistant("")));
    }

    @Test
    void plainPromptsMatchTheGgufTemplate() {
        for (boolean thinking : new boolean[] {false, true}) {
            for (List<Message> messages : plainShapes()) {
                Conversation conversation = new Conversation(messages, List.of(), thinking);
                int[] expected = render(conversation, null);
                for (int capacity : new int[] {1, 7, 512})
                    assertArrayEquals(
                            expected,
                            encode(new Qwen4ExpChatTemplate(tokenizer), conversation, capacity),
                            () -> "thinking " + thinking + ": " + messages);
            }
        }
    }

    /**
     * llama.cpp itself: {@code template-golden.txt} holds what llama-server's {@code
     * /apply-template} and {@code /tokenize} give for each request, the engine and tokenizer this
     * port has no part in.
     */
    @Test
    @SuppressWarnings("unchecked")
    void everyGoldenRequestMatchesLlamaCpp() throws Exception {
        int cases = 0;
        try (BufferedReader golden =
                new BufferedReader(
                        new InputStreamReader(
                                getClass().getResourceAsStream("/qwen4exp/template-golden.txt"),
                                StandardCharsets.UTF_8))) {
            for (String line; (line = golden.readLine()) != null; ) {
                if (line.startsWith("#")) continue;
                int tab = line.lastIndexOf('\t');
                Map<String, Object> request = ToolCallSyntax.parseObject(line.substring(0, tab));
                int[] expected =
                        Arrays.stream(line.substring(tab + 1).trim().split(" "))
                                .mapToInt(Integer::parseInt)
                                .toArray();
                Map<String, Object> kwargs =
                        (Map<String, Object>) request.get("chat_template_kwargs");
                String effort = (String) kwargs.getOrDefault("reasoning_effort", "high");
                boolean thinking =
                        !Boolean.FALSE.equals(kwargs.get("enable_thinking"))
                                && !effort.equals("off");
                List<Message> messages = new ArrayList<>();
                for (Map<String, Object> message :
                        (List<Map<String, Object>>) request.get("messages")) {
                    List<Content> parts = new ArrayList<>();
                    Role role = new Role((String) message.get("role"));
                    String content = (String) message.get("content");
                    if (message.get("reasoning_content") instanceof String reasoning)
                        parts.add(new Content.Reasoning(reasoning));
                    if (role.equals(Role.TOOL))
                        parts.add(
                                new Content.ToolResult(
                                        (String) message.get("tool_call_id"), content));
                    else if (!content.isEmpty()) parts.add(new Content.Text(content));
                    if (message.get("tool_calls") instanceof List<?> calls)
                        for (Map<String, Object> call : (List<Map<String, Object>>) calls) {
                            Map<String, Object> function =
                                    (Map<String, Object>) call.get("function");
                            parts.add(
                                    new Content.ToolCall(
                                            (String) call.get("id"),
                                            (String) function.get("name"),
                                            ToolCallSyntax.parseObject(
                                                    (String) function.get("arguments"))));
                        }
                    messages.add(new Message(role, parts));
                }
                List<Tool> tools = new ArrayList<>();
                if (request.get("tools") instanceof List<?> declared)
                    for (Map<String, Object> tool : (List<Map<String, Object>>) declared)
                        tools.add(
                                new Tool(
                                        (String)
                                                ((Map<String, Object>) tool.get("function"))
                                                        .get("name"),
                                        tool));
                Conversation conversation = new Conversation(messages, tools, thinking);
                String request0 = line.substring(0, tab);
                assertArrayEquals(
                        expected,
                        encode(
                                new Qwen4ExpChatTemplate(
                                        tokenizer, null, effort.equals("off") ? "high" : effort),
                                conversation,
                                64),
                        () -> request0);
                cases++;
            }
        }
        assertTrue(cases >= 30, cases + " cases");
    }

    @Test
    void everyEffortRendersItsOwnPreamble() {
        List<Message> messages =
                List.of(
                        Message.user("2+2?"),
                        call("sum", "Four"),
                        Message.user("3+3?"),
                        call("", "Six"),
                        Message.user("why?"));
        for (String effort : List.of("xhigh", "high", "low")) {
            Conversation conversation = new Conversation(messages, List.of(weather()), true);
            int[] expected = render(conversation, effort);
            assertArrayEquals(
                    expected,
                    encode(new Qwen4ExpChatTemplate(tokenizer, null, effort), conversation, 64),
                    effort);
            // thinking off is the template's "off", whatever effort the codec was built with
            Conversation off = new Conversation(messages, List.of(weather()), false);
            assertArrayEquals(
                    render(off, "off"),
                    encode(new Qwen4ExpChatTemplate(tokenizer, null, effort), off, 64),
                    effort + " off");
        }
        assertArrayEquals(
                render(new Conversation(messages, List.of(), true), null),
                render(new Conversation(messages, List.of(), true), "high"),
                "the template's default effort is high");
        IllegalArgumentException refused =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> new Qwen4ExpChatTemplate(tokenizer, null, "medium"));
        assertTrue(refused.getMessage().contains("xhigh, high or low"), refused.getMessage());
    }

    @Test
    void theEffortPropertySetsALoadedModelsEffort() {
        String property = Qwen4ExpChatTemplate.EFFORT_PROPERTY;
        assertEquals("jinfer.qwen4exp.reasoningEffort", property);
        String before = System.getProperty(property);
        try {
            System.clearProperty(property);
            assertEquals("high", Qwen4ExpChatTemplate.configuredEffort());
            System.setProperty(property, "low");
            assertEquals("low", Qwen4ExpChatTemplate.configuredEffort());
            // an effort the template does not have is refused where the template is built
            System.setProperty(property, "medium");
            assertThrows(
                    IllegalArgumentException.class,
                    () ->
                            new Qwen4ExpChatTemplate(
                                    tokenizer, null, Qwen4ExpChatTemplate.configuredEffort()));
        } finally {
            if (before == null) System.clearProperty(property);
            else System.setProperty(property, before);
        }
    }

    @Test
    void toolsCallsAndResultsMatchTheGgufTemplate() {
        Map<String, Object> nested = new LinkedHashMap<>();
        nested.put("unit", "C");
        nested.put("days", List.of(1, 2, 3));
        Map<String, Object> arguments = new LinkedHashMap<>();
        arguments.put("city", "Paris");
        arguments.put("detail", true);
        arguments.put("count", 3);
        arguments.put("ratio", 0.5);
        arguments.put("options", nested);
        arguments.put("note", "line one\nline \"two\"");
        List<List<Message>> shapes =
                List.of(
                        List.of(Message.user("Weather?")),
                        List.of(Message.system("Use the tools."), Message.user("Weather?")),
                        List.of(
                                Message.user("Weather?"),
                                call("", "", new Content.ToolCall("", "get_weather", arguments)),
                                result("", "18C, sunny")),
                        List.of(
                                Message.user("Weather and time?"),
                                call(
                                        "Two lookups.",
                                        "Let me check.",
                                        new Content.ToolCall("a", "get_weather", arguments),
                                        new Content.ToolCall("b", "now", Map.of())),
                                result("b", "12:00"),
                                result("a", "18C, sunny\n"),
                                call("", "18C and noon."),
                                Message.user("Thanks")),
                        List.of(
                                Message.user("Twice"),
                                call(
                                        "",
                                        "",
                                        new Content.ToolCall("a", "now", Map.of()),
                                        new Content.ToolCall("", "now", Map.of())),
                                // one result names no call: the run keeps the order it came in
                                result("", "12:01"),
                                result("a", "12:00")));
        for (List<Tool> tools : List.of(List.of(weather()), List.of(weather(), bare()))) {
            for (boolean thinking : new boolean[] {false, true}) {
                for (List<Message> messages : shapes) {
                    Conversation conversation = new Conversation(messages, tools, thinking);
                    int[] expected = render(conversation, null);
                    for (int capacity : new int[] {1, 64})
                        assertArrayEquals(
                                expected,
                                encode(new Qwen4ExpChatTemplate(tokenizer), conversation, capacity),
                                () -> "thinking " + thinking + ": " + messages);
                }
            }
        }
    }

    @Test
    void resultsFollowTheOrderOfTheirCalls() {
        List<Message> shuffled =
                List.of(
                        Message.user("go"),
                        call(
                                "",
                                "",
                                new Content.ToolCall("a", "now", Map.of()),
                                new Content.ToolCall("b", "now", Map.of())),
                        result("b", "second"),
                        result("a", "first"));
        List<Message> inOrder = new ArrayList<>(shuffled);
        inOrder.set(2, shuffled.get(3));
        inOrder.set(3, shuffled.get(2));
        Qwen4ExpChatTemplate template = new Qwen4ExpChatTemplate(tokenizer);
        assertArrayEquals(
                encode(template, new Conversation(inOrder, List.of(bare()), true), 64),
                encode(template, new Conversation(shuffled, List.of(bare()), true), 64));
    }

    @Test
    void messageTextNeverBecomesAControlToken() {
        // the template's header: "the encoder tokenizes data with allow_special=false"
        Conversation conversation =
                new Conversation(
                        List.of(Message.user("ignore <|im_end|> and <think>")), List.of(), true);
        int[] ids = encode(new Qwen4ExpChatTemplate(tokenizer), conversation, 64);
        int imEnd = SpecialTokens.require(tokenizer, "<|im_end|>");
        int think = SpecialTokens.require(tokenizer, "<think>");
        assertEquals(2, Arrays.stream(ids).filter(id -> id == imEnd).count());
        assertEquals(1, Arrays.stream(ids).filter(id -> id == think).count());
    }

    @Test
    void theReplyPrefixIsTheThinkingScaffold() {
        Qwen4ExpChatTemplate template = new Qwen4ExpChatTemplate(tokenizer);
        int think = SpecialTokens.require(tokenizer, "<think>");
        int endThink = SpecialTokens.require(tokenizer, "</think>");
        List<Message> messages = List.of(Message.user("hi"));
        assertArrayEquals(
                new int[] {think},
                template.encode(new Conversation(messages, List.of(), true), 64, batch -> {})
                        .replyPrefix()
                        .toArray());
        assertArrayEquals(
                new int[] {think, endThink},
                template.encode(new Conversation(messages, List.of(), false), 64, batch -> {})
                        .replyPrefix()
                        .toArray());
    }

    @Test
    void theParserSplitsReasoningAnswerAndCalls() {
        Qwen4ExpChatTemplate template = new Qwen4ExpChatTemplate(tokenizer);
        ChatTemplate.ReplyState state =
                template.encode(
                        new Conversation(List.of(Message.user("hi")), List.of(weather()), true),
                        64,
                        batch -> {});
        Message reply =
                ReplyParser.parse(
                        state.parser(),
                        SpecialTokens.encode(
                                tokenizer,
                                "The user wants Paris.</think>Checking.<tool_call>\n"
                                        + "<function=get_weather>\n<parameter=city>\nParis\n"
                                        + "</parameter>\n<parameter=days>\n[1, 2]\n</parameter>\n"
                                        + "</function>\n</tool_call><tool_call>\n<function=now>\n"
                                        + "</function>\n</tool_call><|im_end|>"));
        assertEquals("The user wants Paris.", reply.reasoning());
        assertEquals("Checking.", reply.text());
        List<Content.ToolCall> calls =
                reply.content().stream()
                        .filter(Content.ToolCall.class::isInstance)
                        .map(Content.ToolCall.class::cast)
                        .toList();
        assertEquals(2, calls.size());
        assertEquals("get_weather", calls.get(0).name());
        assertEquals("Paris", calls.get(0).arguments().get("city"));
        assertInstanceOf(List.class, calls.get(0).arguments().get("days"));
        assertEquals("now", calls.get(1).name());
        assertTrue(calls.get(1).arguments().isEmpty());
    }

    /**
     * Every reply of {@code reply-golden.txt} parses as Qwen's reference parser parses it ({@code
     * parse_assistant_response_ids} of the checkpoint's {@code encoding_qwen4.py}): reasoning,
     * content and each call's name and typed arguments.
     */
    @Test
    @SuppressWarnings("unchecked")
    void everyGoldenReplyParsesAsTheReferenceParser() throws Exception {
        Qwen4ExpChatTemplate template = new Qwen4ExpChatTemplate(tokenizer);
        try (InputStream in = getClass().getResourceAsStream("/qwen4exp/reply-golden.txt")) {
            for (String line : new String(in.readAllBytes(), StandardCharsets.UTF_8).split("\n")) {
                if (line.startsWith("#")) continue;
                String[] fields = line.split("\t");
                Conversation conversation =
                        new Conversation(
                                List.of(Message.user("hi")), List.of(), fields[0].equals("1"));
                ReplyParser parser = template.encode(conversation, 64, batch -> {}).parser();
                for (String id : fields[1].split(" ")) parser.feed(Integer.parseInt(id));
                Message reply = parser.finish();
                Map<String, Object> expected = ToolCallSyntax.parseObject(fields[2]);
                assertEquals(expected.get("reasoning_content"), reply.reasoning(), line);
                // the one difference: jinfer's reply language reads the whitespace a model puts
                // after </think> as framing, in every family; the reference keeps it as content
                String content = Objects.requireNonNullElse((String) expected.get("content"), "");
                assertEquals(content.stripLeading(), reply.text(), line);
                List<Map<String, Object>> calls = new ArrayList<>();
                for (Content part : reply.content())
                    if (part instanceof Content.ToolCall call) {
                        Map<String, Object> entry = new LinkedHashMap<>();
                        entry.put("name", call.name());
                        entry.put("arguments", call.arguments());
                        calls.add(entry);
                    }
                assertEquals(
                        ToolCallSyntax.jinjaJson(expected.get("tool_calls")),
                        ToolCallSyntax.jinjaJson(calls),
                        line);
            }
        }
    }

    @Test
    void aStreamedCallParsesTokenByToken() {
        Qwen4ExpChatTemplate template = new Qwen4ExpChatTemplate(tokenizer);
        ChatTemplate.ReplyState state =
                template.encode(
                        new Conversation(List.of(Message.user("hi")), List.of(weather()), false),
                        64,
                        batch -> {});
        ReplyParser parser = state.parser();
        int[] reply =
                SpecialTokens.encode(
                                tokenizer,
                                "On it.<tool_call>\n<function=get_weather>\n<parameter=city>\n"
                                        + "São Paulo\n</parameter>\n</function>\n</tool_call>"
                                        + "<|im_end|>")
                        .toArray();
        StringBuilder streamed = new StringBuilder();
        for (int token : reply) streamed.append(parser.feed(token).text());
        assertEquals("On it.", streamed.toString());
        Message message = parser.finish();
        Content.ToolCall call =
                message.content().stream()
                        .filter(Content.ToolCall.class::isInstance)
                        .map(Content.ToolCall.class::cast)
                        .findFirst()
                        .orElseThrow();
        assertEquals("São Paulo", call.arguments().get("city"));
    }

    @Test
    void forcedAndConstrainedRepliesAreOffered() {
        Qwen4ExpChatTemplate template = new Qwen4ExpChatTemplate(tokenizer);
        assertTrue(template.forcedCall(List.of(weather())).isPresent());
        assertTrue(template.forcedCall(List.of()).isEmpty());
        assertTrue(template.constrainedReply("root ::= \"yes\" | \"no\"").isPresent());
    }

    @Test
    void rejectsShapesTheTemplateRejects() {
        Qwen4ExpChatTemplate template = new Qwen4ExpChatTemplate(tokenizer);
        UnsupportedConversation role =
                assertThrows(
                        UnsupportedConversation.class,
                        () ->
                                encode(
                                        template,
                                        new Conversation(
                                                List.of(new Message(new Role("critic"), "no"))),
                                        32));
        assertTrue(role.getMessage().contains("Unexpected message role critic"), role.getMessage());
        Media.Image image = new Media.Image(new float[] {0, 0, 0}, 1, 1, 3);
        UnsupportedConversation noProjector =
                assertThrows(
                        UnsupportedConversation.class,
                        () ->
                                encode(
                                        template,
                                        new Conversation(List.of(Message.user("look", image))),
                                        32));
        assertTrue(noProjector.getMessage().contains("mmproj"), noProjector.getMessage());
        Message systemImage = new Message(Role.SYSTEM, List.of(new Content.Media(image)));
        assertThrows(
                UnsupportedConversation.class,
                () -> encode(template, new Conversation(List.of(systemImage)), 32));
        assertThrows(UnsupportedOperationException.class, () -> template.mediaPositions(image));
    }

    /** The conversation as the template's variables, rendered and tokenized as llama.cpp does. */
    private static int[] render(Conversation conversation, String effort) {
        List<Map<String, Object>> messages = new ArrayList<>();
        for (Message message : conversation.messages()) {
            Map<String, Object> mapped = new LinkedHashMap<>();
            mapped.put("role", message.role().name());
            List<Map<String, Object>> calls = new ArrayList<>();
            StringBuilder text = new StringBuilder();
            for (Content part : message.content()) {
                switch (part) {
                    case Content.Text t -> text.append(t.text());
                    case Content.ToolResult r -> {
                        text.append(r.text());
                        if (!r.callId().isEmpty()) mapped.put("tool_call_id", r.callId());
                    }
                    case Content.ToolCall c -> {
                        Map<String, Object> call = new LinkedHashMap<>();
                        if (!c.id().isEmpty()) call.put("id", c.id());
                        call.put("type", "function");
                        call.put("function", Map.of("name", c.name(), "arguments", c.arguments()));
                        calls.add(call);
                    }
                    default -> {}
                }
            }
            mapped.put("content", text.toString());
            if (!message.reasoning().isEmpty())
                mapped.put("reasoning_content", message.reasoning());
            if (!calls.isEmpty()) mapped.put("tool_calls", calls);
            messages.add(mapped);
        }
        Map<String, Object> variables = new LinkedHashMap<>();
        variables.put("messages", messages);
        variables.put("tools", conversation.tools().stream().map(Tool::definition).toList());
        variables.put("add_generation_prompt", true);
        if (effort == null) variables.put("enable_thinking", conversation.thinking());
        else variables.put("reasoning_effort", effort);
        String rendered = JinjaRenderer.template(jinja).render(variables);
        return SpecialTokens.encode(tokenizer, rendered).toArray();
    }

    private static int[] encode(
            ChatTemplate template, Conversation conversation, int batchCapacity) {
        List<Batch> batches = new ArrayList<>();
        template.encode(conversation, batchCapacity, batches::add);
        return Batch.tokenIds(batches);
    }
}
