package com.qxotic.jinfer.models.nanbeige;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.Conversation;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.PromptWriter;
import com.qxotic.jinfer.chat.ReplyLanguage;
import com.qxotic.jinfer.chat.ReplyParser;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.chat.ToolCallSyntax;
import com.qxotic.jinfer.chat.UnsupportedConversation;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Tokenizer;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Consumer;

/**
 * Nanbeige 4.x chat framing (ChatML with {@code <think>} reasoning spans and XML tool calls),
 * token-exact with the GGUF's Jinja {@code tokenizer.chat_template}.
 */
final class NanbeigeChatTemplate implements ChatTemplate {

    static final String DEFAULT_SYSTEM = "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。";

    static final String DEFAULT_TOOL_SYSTEM =
            "你是一位工具函数调用专家，你会得到一个问题和一组可能的工具函数。根据问题，你需要进行一个或多个函数/工具调用以实现目的，请尽量尝试探索通过工具解决问题。\n"
                    + "如果没有一个函数可以使用，请直接使用自然语言回复用户。\n"
                    + "如果给定的问题缺少函数所需的参数，请使用自然语言进行提问，向用户询问必要信息。\n"
                    + "如果调用结果已经足够回答用户问题，请对历史结果进行总结，使用自然语言回复用户。";

    static final String TOOLS_HEAD =
            "# Tools\n\n"
                    + "You may call one or more functions to assist with the user query.\n\n"
                    + "You are provided with function signatures within <tools></tools> XML"
                    + " tags:\n<tools>";

    static final String TOOLS_TAIL =
            "\n</tools>\n\n"
                    + "For each function call, output the function name and arguments within the"
                    + " following XML format:\n"
                    + "<tool_call>\n"
                    + "<function=example_function_name>\n"
                    + "<parameter=example_parameter_1>\n"
                    + "value_1\n"
                    + "</parameter>\n"
                    + "<parameter=example_parameter_2>\n"
                    + "This is the value for the second parameter\n"
                    + "that can span\n"
                    + "multiple lines\n"
                    + "</parameter>\n"
                    + "</function>\n"
                    + "</tool_call>";

    private final Tokenizer tokenizer;
    private final IntSequence promptStart;
    private final int imStart;
    private final int imEnd;
    private final int think;
    private final int endThink;
    private final IntSequence thinkPrefix;
    private final IntSequence closedThinkPrefix;
    private final ReplyLanguage.Spans spans;

    NanbeigeChatTemplate(Tokenizer tokenizer, boolean addBos) {
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
        imStart = SpecialTokens.require(tokenizer, "<|im_start|>");
        imEnd = SpecialTokens.require(tokenizer, "<|im_end|>");
        think = SpecialTokens.require(tokenizer, "<think>");
        endThink = SpecialTokens.require(tokenizer, "</think>");
        promptStart = addBos ? IntSequence.of(imStart) : IntSequence.empty();

        IntSequence nl = encodeAfterToken(tokenizer, "\n");
        IntSequence nl2 = encodeAfterToken(tokenizer, "\n\n");
        thinkPrefix = IntSequence.newBuilder().add(think).addAll(nl).build();
        closedThinkPrefix =
                IntSequence.newBuilder().add(think).addAll(nl2).add(endThink).addAll(nl2).build();
        spans =
                new ReplyLanguage.Spans(
                        "<think>",
                        "</think>",
                        "<tool_call>",
                        "</tool_call>",
                        ToolCallSyntax::parseFunctionXml,
                        ReplyLanguage.mark("<|im_end|>"),
                        tokenizer);
    }

    private static IntSequence encodeAfterToken(Tokenizer tokenizer, String text) {
        // Non-zero start prevents MetaspaceTokenizer("first") from prepending a space after
        // <think>.
        String shifted = "\0" + text;
        IntSequence.Builder out = IntSequence.newBuilder();
        tokenizer.encodeInto(shifted, 1, shifted.length(), out);
        return out.build();
    }

    @Override
    public IntSequence promptStart() {
        return promptStart;
    }

    @Override
    public ReplyState encode(Conversation conversation, int batchCapacity, Consumer<Batch> sink) {
        Objects.requireNonNull(conversation, "conversation");
        List<Message> msgs = conversation.messages();
        ToolCallSyntax.requireTextToolShapes(msgs);
        for (int i = 1; i < msgs.size(); i++) {
            if (msgs.get(i).role().equals(Role.SYSTEM)) {
                throw new UnsupportedConversation("System message must be at the beginning.");
            }
        }

        PromptWriter out = new PromptWriter(tokenizer, batchCapacity, sink);
        Message system =
                !msgs.isEmpty() && msgs.getFirst().role().equals(Role.SYSTEM)
                        ? msgs.getFirst()
                        : null;
        if (!conversation.tools().isEmpty()) {
            SpecialTokens.require(tokenizer, "<tool_call>");
            SpecialTokens.require(tokenizer, "</tool_call>");
            out.id(imStart).text("system\n");
            if (system != null) {
                out.text(text(system)).text("\n\n");
            } else {
                out.text(DEFAULT_TOOL_SYSTEM);
            }
            out.text(TOOLS_HEAD);
            for (Tool tool : conversation.tools()) {
                out.text("\n").text(ToolCallSyntax.jinjaJson(tool.definition()));
            }
            out.trusted(TOOLS_TAIL);
            out.id(imEnd).text("\n").flush();
        } else {
            out.id(imStart)
                    .text("system\n")
                    .text(system != null ? text(system) : DEFAULT_SYSTEM)
                    .id(imEnd)
                    .text("\n")
                    .flush();
        }

        for (int i = 0; i < msgs.size(); i++) {
            Message m = msgs.get(i);
            if (m == system) continue;
            if (m.role().equals(Role.TOOL)) {
                boolean opens = i == 0 || !msgs.get(i - 1).role().equals(Role.TOOL);
                boolean closes = i + 1 == msgs.size() || !msgs.get(i + 1).role().equals(Role.TOOL);
                if (opens) out.id(imStart).text("user");
                out.trusted("\n<tool_response>\n").text(text(m)).trusted("\n</tool_response>");
                if (closes) out.id(imEnd).text("\n").flush();
            } else if (m.role().equals(Role.ASSISTANT)) {
                writeAssistant(out, m);
                out.flush();
            } else if (!m.role().name().isEmpty()) {
                out.id(imStart).text(m.role().name() + "\n" + text(m)).id(imEnd).text("\n").flush();
            }
        }

        out.id(imStart).text("assistant\n");
        IntSequence replyPrefix = conversation.thinking() ? thinkPrefix : closedThinkPrefix;
        out.ids(replyPrefix);
        out.finish();
        return new ReplyState(replyPrefix, spans.parser());
    }

    private void writeAssistant(PromptWriter out, Message m) {
        out.id(imStart).text("assistant\n");
        if (!out.replay(m)) {
            String content = text(m);
            String reasoning = m.reasoning();
            boolean hasReasoningPart =
                    m.content().stream().anyMatch(Content.Reasoning.class::isInstance);
            if (!hasReasoningPart) {
                int close = content.indexOf("</think>");
                if (close >= 0) {
                    String head = content.substring(0, close);
                    int open = head.lastIndexOf("<think>");
                    reasoning = open < 0 ? head : head.substring(open + "<think>".length());
                    int lastClose = content.lastIndexOf("</think>");
                    content = content.substring(lastClose + "</think>".length());
                }
            }
            content = content.strip();
            reasoning = reasoning.strip();

            out.id(think).text("\n" + reasoning + "\n").id(endThink).text("\n\n" + content);

            boolean first = true;
            for (Content part : m.content()) {
                if (!(part instanceof Content.ToolCall call)) continue;
                if (!first) {
                    out.text("\n");
                } else if (!content.isEmpty()) {
                    out.text("\n\n");
                }
                out.trusted("<tool_call>\n").text("<function=" + call.name() + ">\n");
                for (Map.Entry<String, Object> arg : call.arguments().entrySet()) {
                    Object value = arg.getValue();
                    out.text("<parameter=" + arg.getKey() + ">\n")
                            .text(value instanceof String s ? s : ToolCallSyntax.jinjaJson(value))
                            .text("\n</parameter>\n");
                }
                out.text("</function>\n").trusted("</tool_call>");
                first = false;
            }
        }
        out.id(imEnd).text("\n");
    }

    private static String text(Message m) {
        StringBuilder sb = new StringBuilder();
        for (Content part : m.content()) {
            if (part instanceof Content.Text value) sb.append(value.text());
            else if (part instanceof Content.ToolResult value) sb.append(value.text());
        }
        return sb.toString();
    }

    @Override
    public ReplyParser parser(Tokenizer tokenizer) {
        return spans.parser();
    }

    @Override
    public Optional<ReplyLanguage.Selection> constrainedReply(String grammar) {
        return Optional.of(spans.constrained(grammar));
    }

    @Override
    public Optional<ReplyLanguage.Selection> constrainedReply(String grammar, boolean calls) {
        return Optional.of(spans.constrained(grammar, calls));
    }

    @Override
    public Optional<ReplyLanguage.Selection> forcedCall(List<Tool> callableTools) {
        if (callableTools.isEmpty()) return Optional.empty();
        return Optional.of(spans.forcedCall(callableTools, tool -> "\n<function=" + tool.name()));
    }
}
