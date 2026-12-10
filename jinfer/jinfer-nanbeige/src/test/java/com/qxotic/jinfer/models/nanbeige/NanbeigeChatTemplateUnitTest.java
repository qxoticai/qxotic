package com.qxotic.jinfer.models.nanbeige;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.Builder;
import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.Conversation;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.ReplyParser;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.chat.UnsupportedConversation;
import com.qxotic.jinfer.chat.Verbatim;
import com.qxotic.jinfer.jinja.JinjaRenderer;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.StandardTokenType;
import com.qxotic.toknroll.Tokenizer;
import com.qxotic.toknroll.gguf.GGUFTokenizerLoader;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

final class NanbeigeChatTemplateUnitTest {

    private static final String JINJA_TEMPLATE =
            "{%- macro visible_text(content) -%}\n"
                    + "    {%- if content is string -%}\n"
                    + "        {{- content }}\n"
                    + "    {%- else -%}\n"
                    + "        {{- content }}\n"
                    + "    {%- endif -%}\n"
                    + "{%- endmacro -%}\n"
                    + "{%- set tool_call_format = tool_call_format if tool_call_format is defined"
                    + " else 'xml' %}\n"
                    + "{%- if tools %}\n"
                    + "    {{- '<|im_start|>system\\n' }}    \n"
                    + "    {%- if messages|length > 0 and messages[0].get('role', '') == 'system'"
                    + " %}\n"
                    + "        {{- visible_text(messages[0].content) + '\\n\\n' }}\n"
                    + "    {%- else %} \n"
                    + "        {{- '"
                    + NanbeigeChatTemplate.DEFAULT_TOOL_SYSTEM.replace("\n", "\\n")
                    + "' }} \n"
                    + "    {%- endif %}\n"
                    + "    {{- \"# Tools\\n\\nYou may call one or more functions to assist with"
                    + " the user query.\\n\\nYou are provided with function signatures within"
                    + " <tools></tools> XML tags:\\n<tools>\" }}\n"
                    + "    {%- for tool in tools %}\n"
                    + "        {{- \"\\n\" }}\n"
                    + "        {{- tool | tojson }}\n"
                    + "    {%- endfor %}\n"
                    + "    {{- \"\\n</tools>\\n\\nFor each function call, output the function name"
                    + " and arguments within the following XML format:\\n\" }}\n"
                    + "    {{- '<tool_call>\\n<function=example_function_name>\\n"
                    + "<parameter=example_parameter_1>\\nvalue_1\\n</parameter>\\n"
                    + "<parameter=example_parameter_2>\\nThis is the value for the second"
                    + " parameter\\nthat can span\\nmultiple"
                    + " lines\\n</parameter>\\n</function>\\n</tool_call><|im_end|>\\n' }}\n"
                    + "{%- else %}\n"
                    + "    {%- if messages|length > 0 and messages[0].get('role', '') == 'system'"
                    + " %}\n"
                    + "        {{- '<|im_start|>system\\n' + visible_text(messages[0].content) +"
                    + " '<|im_end|>\\n' }}\n"
                    + "    {%- else %} \n"
                    + "        {{- '<|im_start|>system\\n"
                    + NanbeigeChatTemplate.DEFAULT_SYSTEM
                    + "<|im_end|>\\n"
                    + "' }} \n"
                    + "    {%- endif %}\n"
                    + "{%- endif %}\n"
                    + "{%- for message in messages %}\n"
                    + "    {%- set content = visible_text(message.content) %}\n"
                    + "    {%- if message.get('role', '') == \"system\" %}\n"
                    + "        {%- if not loop.first %}\n"
                    + "            {{- raise_exception('System message must be at the beginning.')"
                    + " }}\n"
                    + "        {%- endif %}\n"
                    + "    {%- elif message.get('role', '') == \"assistant\" %}\n"
                    + "        {%- set reasoning_content = '' %}\n"
                    + "        {%- if message.reasoning_content is string %}\n"
                    + "            {%- set reasoning_content = message.reasoning_content %}\n"
                    + "        {%- else %}\n"
                    + "            {%- if '</think>' in content %}\n"
                    + "                {%- set reasoning_content ="
                    + " content.split('</think>')[0].rstrip('\\n"
                    + "').split('<think>')[-1].lstrip('\\n"
                    + "') %}\n"
                    + "                {%- set content = content.split('</think>')[-1].lstrip('\\n"
                    + "').rstrip('\\n"
                    + "') %}\n"
                    + "            {%- endif %}\n"
                    + "        {%- endif %}\n"
                    + "        {%- set content = content|trim %}\n"
                    + "        {%- set reasoning_content = reasoning_content|trim %}\n"
                    + "        {{- '<|im_start|>' + message.get('role', '') + '\\n"
                    + "<think>\\n"
                    + "' + reasoning_content + '\\n"
                    + "</think>\\n"
                    + "\\n"
                    + "' + content }}\n"
                    + "        {%- if message.tool_calls and message.tool_calls is iterable and"
                    + " message.tool_calls is not mapping %}\n"
                    + "            {%- for tool_call in message.tool_calls %}\n"
                    + "                {%- if tool_call.function is defined %}\n"
                    + "                    {%- set tool_call = tool_call.function %}\n"
                    + "                {%- endif %}\n"
                    + "                {%- if loop.first %}\n"
                    + "                    {%- if content|trim %}\n"
                    + "                        {{- '\\n"
                    + "\\n"
                    + "<tool_call>\\n"
                    + "<function=' + tool_call.name + '>\\n"
                    + "' }}\n"
                    + "                    {%- else %}\n"
                    + "                        {{- '<tool_call>\\n"
                    + "<function=' + tool_call.name + '>\\n"
                    + "' }}\n"
                    + "                    {%- endif %}\n"
                    + "                {%- else %}\n"
                    + "                    {{- '\\n"
                    + "<tool_call>\\n"
                    + "<function=' + tool_call.name + '>\\n"
                    + "' }}\n"
                    + "                {%- endif %}\n"
                    + "                {%- if tool_call.arguments is defined %}\n"
                    + "                    {%- for args_name, args_value in"
                    + " tool_call.arguments|items %}\n"
                    + "                        {{- '<parameter=' + args_name + '>\\n"
                    + "' }}\n"
                    + "                        {%- set args_value = args_value | string if"
                    + " args_value is string else args_value | tojson | safe %}\n"
                    + "                        {{- args_value }}\n"
                    + "                        {{- '\\n"
                    + "</parameter>\\n"
                    + "' }}\n"
                    + "                    {%- endfor %}\n"
                    + "                {%- endif %}\n"
                    + "                {{- '</function>\\n"
                    + "</tool_call>' }}\n"
                    + "            {%- endfor %}\n"
                    + "        {%- endif %}\n"
                    + "        {{- '<|im_end|>\\n"
                    + "' }}\n"
                    + "    {%- elif message.get('role', '') == \"tool\" %}\n"
                    + "        {%- if loop.previtem and loop.previtem.get('role', '') != \"tool\""
                    + " %}\n"
                    + "            {{- '<|im_start|>user' }}\n"
                    + "        {%- endif %}\n"
                    + "        {{- '\\n"
                    + "<tool_response>\\n"
                    + "' + content + '\\n"
                    + "</tool_response>' }}\n"
                    + "        {%- if loop.last or loop.nextitem.get('role', '') != \"tool\" %}\n"
                    + "            {{- '<|im_end|>\\n"
                    + "' }}\n"
                    + "        {%- endif %}\n"
                    + "    {%- elif message.get('role', '') != '' %}\n"
                    + "        {{- '<|im_start|>' + message.get('role', '') + '\\n"
                    + "' + content + '<|im_end|>\\n"
                    + "' }}\n"
                    + "    {%- endif %}\n"
                    + "{%- endfor %}\n"
                    + "{%- if add_generation_prompt %}\n"
                    + "    {{- '<|im_start|>assistant\\n"
                    + "' }}\n"
                    + "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
                    + "        {{- '<think>\\n"
                    + "\\n"
                    + "</think>\\n"
                    + "\\n"
                    + "' }}\n"
                    + "    {%- else %}\n"
                    + "        {{- '<think>\\n"
                    + "' }}\n"
                    + "    {%- endif %}\n"
                    + "{%- endif %}\n";

    private static Tokenizer tokenizer;
    private static NanbeigeChatTemplate template;

    @BeforeAll
    static void setUp() {
        List<String> tokens = new ArrayList<>();
        List<Float> scores = new ArrayList<>();
        List<Integer> types = new ArrayList<>();
        for (int b = 0; b < 256; b++) {
            tokens.add(String.format("<0x%02X>", b));
            scores.add(0f);
            types.add(StandardTokenType.BYTE.getId());
        }
        add(tokens, scores, types, "<|im_start|>", -1000f, StandardTokenType.CONTROL);
        add(tokens, scores, types, "<|im_end|>", -1000f, StandardTokenType.CONTROL);
        add(tokens, scores, types, "<|endoftext|>", -1000f, StandardTokenType.CONTROL);
        add(tokens, scores, types, "<think>", -1000f, StandardTokenType.USER_DEFINED);
        add(tokens, scores, types, "</think>", -1000f, StandardTokenType.USER_DEFINED);
        add(tokens, scores, types, "<tool_call>", -1000f, StandardTokenType.USER_DEFINED);
        add(tokens, scores, types, "</tool_call>", -1000f, StandardTokenType.USER_DEFINED);
        add(tokens, scores, types, "▁", -1f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "system", 5f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "user", 4f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "assistant", 9f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "▁the", 5f, StandardTokenType.NORMAL);
        add(tokens, scores, types, "▁is", 4f, StandardTokenType.NORMAL);

        GGUF gguf =
                Builder.newBuilder()
                        .putString("tokenizer.ggml.model", "llama")
                        .putString("tokenizer.ggml.pre", "default")
                        .putBoolean("tokenizer.ggml.add_space_prefix", true)
                        .putString("tokenizer.ggml.metaspace.prepend_scheme", "first")
                        .putArrayOfString("tokenizer.ggml.tokens", tokens.toArray(String[]::new))
                        .putArrayOfFloat("tokenizer.ggml.scores", toFloatArray(scores))
                        .putArrayOfInteger(
                                "tokenizer.ggml.token_type",
                                types.stream().mapToInt(Integer::intValue).toArray())
                        .build();
        tokenizer = GGUFTokenizerLoader.createBuilderWithBuiltins().build().fromGGUF(gguf);
        template = new NanbeigeChatTemplate(tokenizer, true);
    }

    private static void add(
            List<String> tokens,
            List<Float> scores,
            List<Integer> types,
            String token,
            float score,
            StandardTokenType type) {
        tokens.add(token);
        scores.add(score);
        types.add(type.getId());
    }

    private static float[] toFloatArray(List<Float> list) {
        float[] out = new float[list.size()];
        for (int i = 0; i < list.size(); i++) out[i] = list.get(i);
        return out;
    }

    @Test
    void matchesJinjaForDefaultAndCustomSystemAndThinkingToggle() {
        assertEquals(
                IntSequence.of(SpecialTokens.require(tokenizer, "<|im_start|>")),
                template.promptStart());
        assertEquals(ChatTemplate.ThinkingPolicy.OPTIONAL, template.thinkingPolicy());

        List<List<Message>> cases =
                List.of(
                        List.of(Message.user("Which is bigger, 9.11 or 9.8?")),
                        List.of(Message.system("Be concise."), Message.user("Hello world")),
                        List.of(
                                Message.user("2+2?"),
                                new Message(
                                        Role.ASSISTANT,
                                        List.of(
                                                new Content.Reasoning("  Step 1. "),
                                                new Content.Text(" 4 "))),
                                Message.user("And 3+3?")),
                        List.of(
                                Message.user("2+2?"),
                                Message.assistant("<think>\nhmm\n</think>\n\n4"),
                                Message.user("Sure?"),
                                Message.assistant("Yes")));

        for (List<Message> msgs : cases) {
            for (boolean thinking : new boolean[] {true, false}) {
                assertArrayEquals(
                        renderJinja(msgs, List.of(), thinking),
                        encode(new Conversation(msgs, List.of(), thinking)),
                        "thinking=" + thinking + " msgs=" + msgs);
            }
        }

        List<Message> single = List.of(Message.user("Hi"));
        int[] on = encode(new Conversation(single, List.of(), true));
        int[] off = encode(new Conversation(single, List.of(), false));
        ChatTemplate.ReplyState onState =
                template.encode(new Conversation(single, List.of(), true), 32, b -> {});
        ChatTemplate.ReplyState offState =
                template.encode(new Conversation(single, List.of(), false), 32, b -> {});
        assertEquals("<think>\n", tokenizer.decode(onState.replyPrefix()));
        assertEquals("<think>\n\n</think>\n\n", tokenizer.decode(offState.replyPrefix()));
        assertFalse(tokenizer.decode(onState.replyPrefix()).contains("▁"));
        assertArrayEquals(
                onState.replyPrefix().toArray(),
                Arrays.copyOfRange(on, on.length - onState.replyPrefix().length(), on.length));
        assertArrayEquals(
                offState.replyPrefix().toArray(),
                Arrays.copyOfRange(off, off.length - offState.replyPrefix().length(), off.length));
    }

    @Test
    void matchesJinjaForXmlToolsAndMultiToolRounds() {
        Map<String, Object> weatherDef = new LinkedHashMap<>();
        weatherDef.put("type", "function");
        Map<String, Object> fn = new LinkedHashMap<>();
        fn.put("name", "get_weather");
        fn.put("description", "Get weather");
        weatherDef.put("function", fn);
        Tool weather = new Tool("get_weather", weatherDef);

        Map<String, Object> args1 = new LinkedHashMap<>();
        args1.put("city", "Paris");
        args1.put("days", 2);
        Map<String, Object> args2 = new LinkedHashMap<>();
        args2.put("city", "Tokyo");
        args2.put("metric", true);
        args2.put("tags", List.of("a", "b"));

        Message callWithoutText =
                new Message(
                        Role.ASSISTANT,
                        List.of(
                                new Content.Reasoning("Check both cities."),
                                new Content.ToolCall("c1", "get_weather", args1),
                                new Content.ToolCall("c2", "get_weather", args2)));
        Message callWithText =
                new Message(
                        Role.ASSISTANT,
                        List.of(
                                new Content.Text("Checking now."),
                                new Content.ToolCall("c3", "get_weather", args1)));
        Message tool1 = new Message(Role.TOOL, List.of(new Content.ToolResult("c1", "18C")));
        Message tool2 = new Message(Role.TOOL, List.of(new Content.ToolResult("c2", "22C")));
        Message tool3 = new Message(Role.TOOL, List.of(new Content.ToolResult("c3", "18C")));

        List<List<Message>> cases =
                List.of(
                        List.of(Message.user("Weather?")),
                        List.of(
                                Message.system("You help with weather."),
                                Message.user("Paris & Tokyo?"),
                                callWithoutText,
                                tool1,
                                tool2),
                        List.of(Message.user("Paris?"), callWithText, tool3));

        for (List<Message> msgs : cases) {
            for (boolean thinking : new boolean[] {true, false}) {
                assertArrayEquals(
                        renderJinja(msgs, List.of(weather), thinking),
                        encode(new Conversation(msgs, List.of(weather), thinking)),
                        "tools thinking=" + thinking);
            }
        }
    }

    @Test
    void rejectsNonInitialSystemMessageAndSupportsVerbatimAndReplyParsing() {
        assertThrows(
                UnsupportedConversation.class,
                () ->
                        encode(
                                new Conversation(
                                        List.of(Message.user("hi"), Message.system("late")),
                                        List.of(),
                                        true)));

        Message generated =
                new Message(
                        Role.ASSISTANT,
                        List.of(new Content.Text("ignored")),
                        new Verbatim(
                                new ContentKey("nanbeige"),
                                SpecialTokens.encode(
                                        tokenizer, "<think>\nreason\n</think>\n\nanswer"),
                                IntSequence.empty()));
        int[] replayed =
                encode(new Conversation(List.of(Message.user("q"), generated), List.of(), true));
        int[] expected =
                encode(
                        new Conversation(
                                List.of(
                                        Message.user("q"),
                                        new Message(
                                                Role.ASSISTANT,
                                                List.of(
                                                        new Content.Reasoning("reason"),
                                                        new Content.Text("answer")))),
                                List.of(),
                                true));
        assertArrayEquals(expected, replayed);

        ReplyParser parser = template.parser(tokenizer);
        IntSequence prefix =
                template.encode(
                                new Conversation(List.of(Message.user("q")), List.of(), true),
                                32,
                                b -> {})
                        .replyPrefix();
        parser.seed(prefix);
        IntSequence full =
                SpecialTokens.encode(
                        tokenizer,
                        "<think>\n"
                                + "thinking step</think>\n\n"
                                + "Hello\n\n"
                                + "<tool_call>\n"
                                + "<function=get_weather>\n"
                                + "<parameter=city>\n"
                                + "Paris\n"
                                + "</parameter>\n"
                                + "</function>\n"
                                + "</tool_call>");
        for (int i = prefix.length(); i < full.length(); i++) {
            parser.feed(full.intAt(i));
        }
        Message parsed = parser.finish();
        assertEquals("thinking step", parsed.reasoning());
        assertEquals("Hello\n\n", parsed.text());
        List<Content.ToolCall> calls =
                parsed.content().stream()
                        .filter(Content.ToolCall.class::isInstance)
                        .map(Content.ToolCall.class::cast)
                        .toList();
        assertEquals(1, calls.size());
        assertEquals("get_weather", calls.getFirst().name());
        assertEquals("Paris", calls.getFirst().arguments().get("city"));

        assertTrue(template.constrainedReply("root ::= \"ok\"").isPresent());
        assertTrue(template.constrainedReply("root ::= \"ok\"", true).isPresent());
        assertTrue(
                template.forcedCall(
                                List.of(
                                        new Tool(
                                                "get_weather",
                                                Map.of(
                                                        "type",
                                                        "function",
                                                        "function",
                                                        Map.of("name", "get_weather")))))
                        .isPresent());
    }

    private static int[] encode(Conversation conversation) {
        List<Batch> batches = new ArrayList<>();
        template.encode(conversation, 13, batches::add);
        return Batch.tokenIds(batches);
    }

    private static int[] renderJinja(List<Message> messages, List<Tool> tools, boolean thinking) {
        List<Map<String, Object>> mapped = new ArrayList<>();
        for (Message m : messages) {
            if (m.role().equals(Role.ASSISTANT)) {
                Map<String, Object> entry = new LinkedHashMap<>();
                entry.put("role", "assistant");
                StringBuilder content = new StringBuilder();
                List<Map<String, Object>> calls = new ArrayList<>();
                boolean hasReasoning = false;
                StringBuilder reasoning = new StringBuilder();
                for (Content part : m.content()) {
                    if (part instanceof Content.Text t) content.append(t.text());
                    else if (part instanceof Content.Reasoning r) {
                        hasReasoning = true;
                        reasoning.append(r.text());
                    } else if (part instanceof Content.ToolCall c) {
                        calls.add(
                                Map.of(
                                        "type",
                                        "function",
                                        "function",
                                        Map.of("name", c.name(), "arguments", c.arguments())));
                    }
                }
                entry.put("content", content.toString());
                if (hasReasoning) entry.put("reasoning_content", reasoning.toString());
                if (!calls.isEmpty()) entry.put("tool_calls", calls);
                mapped.add(entry);
            } else {
                StringBuilder content = new StringBuilder();
                for (Content part : m.content()) {
                    if (part instanceof Content.Text t) content.append(t.text());
                    else if (part instanceof Content.ToolResult r) content.append(r.text());
                }
                mapped.add(Map.of("role", m.role().name(), "content", content.toString()));
            }
        }
        List<Map<String, Object>> toolDefs = tools.stream().map(Tool::definition).toList();
        String rendered =
                JinjaRenderer.template(JINJA_TEMPLATE)
                        .render(
                                Map.of(
                                        "messages",
                                        mapped,
                                        "tools",
                                        toolDefs,
                                        "add_generation_prompt",
                                        true,
                                        "enable_thinking",
                                        thinking));
        return SpecialTokens.encode(tokenizer, rendered).toArray();
    }
}
