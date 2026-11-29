package com.qxotic.jinfer.models.inkling2;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.Conversation;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.chat.ReplyLanguage;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.chat.UnsupportedConversation;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** Fast unit tests for {@link Inkling2ChatTemplate} over {@link TinyInkling2} (no 8B download). */
final class Inkling2ChatTemplateUnitTest {
    private static Arena arena;
    private static LoadedModel<?> loaded;
    private static Inkling2ChatTemplate template;

    @BeforeAll
    static void load(@TempDir Path dir) throws Exception {
        arena = Arena.ofShared();
        loaded = Models.load(TinyInkling2.write(dir.resolve("tiny.gguf")), arena);
        template = assertInstanceOf(Inkling2ChatTemplate.class, loaded.template().orElseThrow());
    }

    @AfterAll
    static void close() {
        arena.close();
    }

    @Test
    void sortsNestedToolCallArgumentsRecursively() {
        Map<String, Object> inner = new LinkedHashMap<>();
        inner.put("b", 1);
        inner.put("a", 2);
        Map<String, Object> elem = new LinkedHashMap<>();
        elem.put("d", 4);
        elem.put("c", 3);
        Map<String, Object> args = new LinkedHashMap<>();
        args.put("z", inner);
        args.put("a", List.of(elem));

        Conversation conv =
                new Conversation(
                        List.of(
                                new Message(Role.USER, List.of(new Content.Text("hi"))),
                                new Message(
                                        Role.ASSISTANT,
                                        List.of(new Content.ToolCall("c1", "lookup", args))),
                                new Message(
                                        Role.TOOL, List.of(new Content.ToolResult("c1", "ok")))));
        String rendered = render(conv);
        assertTrue(
                rendered.contains(
                        "<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"a\":[{\"c\":3,\"d\":4}],\"z\":{\"a\":2,\"b\":1}}}<|end_message|>"),
                rendered);
    }

    @Test
    void matchesToolResultsByFirstMatchingIdAndIdlessFallback() {
        Message assistant =
                new Message(
                        Role.ASSISTANT,
                        List.of(
                                new Content.ToolCall("id1", "first_tool", Map.of()),
                                new Content.ToolCall("id2", "second_tool", Map.of()),
                                new Content.ToolCall("", "third_tool", Map.of())));
        Message results =
                new Message(
                        Role.TOOL,
                        List.of(
                                new Content.ToolResult("id2", "r2"),
                                new Content.ToolResult("minted_99", "r3"),
                                new Content.ToolResult("", "r1")));
        String rendered =
                render(
                        new Conversation(
                                List.of(
                                        new Message(Role.USER, List.of(new Content.Text("go"))),
                                        assistant,
                                        results)));
        assertTrue(
                rendered.contains(
                        "<|message_tool|>second_tool<|content_text|>r2<|end_message|>"
                                + "<|message_tool|>third_tool<|content_text|>r3<|end_message|>"
                                + "<|message_tool|>first_tool<|content_text|>r1<|end_message|>"),
                rendered);
    }

    @Test
    void formatsThinkingOffAndForcedCallSelection() {
        Conversation conv =
                new Conversation(
                        List.of(new Message(Role.USER, List.of(new Content.Text("hi")))),
                        List.of(),
                        false);
        String rendered = render(conv);
        assertTrue(rendered.contains("Thinking effort level: 0<|end_message|>"), rendered);

        Tool tool =
                Tool.of(
                        "ping",
                        "Ping host",
                        Map.of(
                                "type",
                                "object",
                                "properties",
                                Map.of("host", Map.of("type", "string")),
                                "required",
                                List.of("host")));
        ReplyLanguage.Selection forced = template.forcedCall(List.of(tool)).orElseThrow();
        assertNotNull(forced.walk());

        List<Content.ToolCall> parsed =
                Inkling2ChatTemplate.parseCall(
                        "ping{\"name\":\"ping\",\"args\":{\"host\":\"127.0.0.1\"}}");
        assertEquals(1, parsed.size());
        assertEquals("ping", parsed.getFirst().name());
        assertEquals("127.0.0.1", parsed.getFirst().arguments().get("host"));

        assertThrows(
                UnsupportedConversation.class,
                () ->
                        template.encode(
                                new Conversation(
                                        List.of(
                                                new Message(
                                                        Role.SYSTEM,
                                                        List.of(new Content.Reasoning("nope"))))),
                                16,
                                batch -> {}));
    }

    private static String render(Conversation conv) {
        StringBuilder sb = new StringBuilder();
        ChatTemplate.ReplyState ignored =
                template.encode(
                        conv,
                        32,
                        batch -> {
                            Batch.Input.Tokens t =
                                    assertInstanceOf(Batch.Input.Tokens.class, batch.input());
                            for (int i = 0; i < batch.count(); i++) {
                                sb.append(loaded.tokenizer().vocabulary().token(t.ids()[i]));
                            }
                        });
        return sb.toString().replace('\u0120', ' ');
    }
}
