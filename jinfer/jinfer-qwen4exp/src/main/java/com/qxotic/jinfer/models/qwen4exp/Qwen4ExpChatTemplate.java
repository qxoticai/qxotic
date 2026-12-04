package com.qxotic.jinfer.models.qwen4exp;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.chat.ChatTemplate;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.Conversation;
import com.qxotic.jinfer.chat.MediaEncodingCache;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.PromptWriter;
import com.qxotic.jinfer.chat.ReplyLanguage;
import com.qxotic.jinfer.chat.ReplyParser;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.chat.ToolCallSyntax;
import com.qxotic.jinfer.chat.UnsupportedConversation;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.media.Multimodal;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Tokenizer;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.Consumer;

/**
 * Qwen4 chat framing, token-exact with the GGUF's Jinja {@code tokenizer.chat_template}.
 *
 * <p>Every prompt opens with a system turn the template writes itself, {@code Reasoning effort is
 * set to <effort>.}, followed inside the same turn by the tool declarations when tools are offered.
 * The conversation's own turns follow as {@code <|im_start|>role\ncontent<|im_end|>\n}: system (a
 * developer turn is one) and user content verbatim, a tool result as a {@code tool} turn with a
 * newline before its end, an assistant turn as {@code <think>reasoning</think>content} and then its
 * calls, each {@code
 * <tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>}.
 * The generation prompt is {@code <|im_start|>assistant\n<think>}, closed at once with {@code
 * </think>} when the effort is {@code off}.
 *
 * <p>A conversation states thinking as on or off, which is the template's {@code enable_thinking}:
 * on renders the effort this codec was built with ({@code high}, the template's default, unless
 * {@code xhigh} or {@code low} was asked for), off renders {@code off}. Reasoning is kept on every
 * assistant turn, the template's {@code preserve_thinking} default.
 *
 * <p>Message text is tokenized as text: a special token's spelling inside it stays characters, as
 * the template's own header says the reference encoder does. llama.cpp renders the template to a
 * string and parses special tokens out of all of it, so the two agree wherever the data spells no
 * special token.
 */
final class Qwen4ExpChatTemplate implements ChatTemplate {

    /** The efforts the template accepts for a thinking reply. */
    static final Set<String> EFFORTS = Set.of("xhigh", "high", "low");

    private static final String TOOLS_OPEN =
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    + "You are provided with function signatures within <tools></tools> XML tags:\n"
                    + "<tools>\n";
    private static final String TOOLS_CLOSE =
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                    + "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                    + "{parameter-value}\n</parameter>\n</function>\n</tool_call>";

    private final Tokenizer tokenizer;
    private final Multimodal media;
    private final String effort;
    private final int imStart, imEnd, think, endThink, visionOpen, visionClose;
    private final IntSequence seedThinking; // <think>
    private final IntSequence seedDirect; // <think></think>

    /** The reasoning effort a thinking reply states: {@code xhigh}, {@code high} or {@code low}. */
    static final String EFFORT_PROPERTY = "jinfer.qwen4exp.reasoningEffort";

    /** A loaded model's template: the effort is {@link #EFFORT_PROPERTY}'s, {@code high} unset. */
    Qwen4ExpChatTemplate(Qwen4Exp model) {
        this(model.tokenizer(), model, configuredEffort());
    }

    static String configuredEffort() {
        return System.getProperty(EFFORT_PROPERTY, "high");
    }

    Qwen4ExpChatTemplate(Tokenizer tokenizer) {
        this(tokenizer, null, "high");
    }

    /**
     * @param effort what a thinking reply states as its reasoning effort: {@code xhigh}, {@code
     *     high} or {@code low}
     */
    Qwen4ExpChatTemplate(Tokenizer tokenizer, Multimodal media, String effort) {
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
        this.media = media;
        if (!EFFORTS.contains(effort))
            throw new IllegalArgumentException(
                    "Unexpected reasoning effort "
                            + effort
                            + ". A thinking reply takes xhigh, high or low; a conversation with"
                            + " thinking off renders off");
        this.effort = effort;
        imStart = SpecialTokens.require(tokenizer, "<|im_start|>");
        imEnd = SpecialTokens.require(tokenizer, "<|im_end|>");
        think = SpecialTokens.require(tokenizer, "<think>");
        endThink = SpecialTokens.require(tokenizer, "</think>");
        visionOpen = SpecialTokens.require(tokenizer, "<|vision_start|>");
        visionClose = SpecialTokens.require(tokenizer, "<|vision_end|>");
        seedThinking = IntSequence.newBuilder().add(think).build();
        seedDirect = IntSequence.newBuilder().add(think).add(endThink).build();
    }

    @Override
    public ReplyState encode(Conversation conversation, int batchCapacity, Consumer<Batch> sink) {
        return encode(conversation, batchCapacity, null, sink);
    }

    @Override
    public ReplyState encode(
            Conversation conversation,
            int batchCapacity,
            MediaEncodingCache mediaCache,
            Consumer<Batch> sink) {
        Objects.requireNonNull(conversation, "conversation");
        List<Message> messages = ordered(conversation.messages());
        for (Message message : messages) requireShape(message);
        boolean thinking = conversation.thinking();
        PromptWriter out = new PromptWriter(tokenizer, batchCapacity, mediaCache, sink);

        out.id(imStart)
                .text("system\nReasoning effort is set to " + (thinking ? effort : "off") + ".");
        if (!conversation.tools().isEmpty()) {
            SpecialTokens.require(tokenizer, "<tool_call>");
            SpecialTokens.require(tokenizer, "</tool_call>");
            out.trusted(TOOLS_OPEN);
            for (Tool tool : conversation.tools())
                out.text(ToolCallSyntax.jinjaJson(declaration(tool))).text("\n");
            out.trusted(TOOLS_CLOSE);
        }
        out.id(imEnd).text("\n").flush();

        for (Message message : messages) {
            Role role = message.role();
            if (role.equals(Role.ASSISTANT)) writeAssistant(out, message);
            else if (role.equals(Role.TOOL)) {
                out.id(imStart).text("tool\n").text(resultText(message)).text("\n");
                out.id(imEnd).text("\n");
            } else {
                // the template renders a developer turn as a system turn
                out.id(imStart).text(role.equals(Role.USER) ? "user\n" : "system\n");
                for (Content part : message.content()) {
                    switch (part) {
                        case Content.Text text -> out.text(text.text());
                        case Content.Media value when value.media() instanceof Media.Image image ->
                                writeImage(out, image, value.key());
                        default -> throw new AssertionError(part); // requireShape
                    }
                }
                out.id(imEnd).text("\n");
            }
            out.flush();
        }

        out.id(imStart).text("assistant\n").id(think);
        if (!thinking) out.id(endThink);
        out.finish();
        return new ReplyState(thinking ? seedThinking : seedDirect, spans().parser());
    }

    /**
     * {@code <think>} + reasoning + {@code </think>} + content + calls. With the effort off and no
     * reasoning the template writes the pair as its own prefix, which is the same tokens.
     */
    private void writeAssistant(PromptWriter out, Message message) {
        out.id(imStart).text("assistant\n");
        if (!out.replay(message)) {
            out.id(think).text(message.reasoning().strip()).id(endThink);
            out.text(message.text().strip());
            for (Content part : message.content()) {
                if (!(part instanceof Content.ToolCall call)) continue;
                out.trusted("<tool_call>\n").text("<function=" + call.name() + ">\n");
                for (Map.Entry<String, Object> argument : call.arguments().entrySet()) {
                    Object value = argument.getValue();
                    out.text("<parameter=" + argument.getKey() + ">\n")
                            .text(value instanceof String s ? s : ToolCallSyntax.jinjaJson(value))
                            .text("\n</parameter>\n");
                }
                out.text("</function>\n").trusted("</tool_call>");
            }
        }
        out.id(imEnd).text("\n");
    }

    private void writeImage(PromptWriter out, Media.Image image, ContentKey key) {
        MediaProjector<Media.Image> projector = imageProjector();
        if (projector == null)
            throw new UnsupportedConversation(
                    "image input needs the model's mmproj companion, which was not loaded");
        out.cachedMedia(
                image,
                key,
                encoded ->
                        encoded.id(visionOpen).media(image, key, projector, false).id(visionClose));
    }

    private MediaProjector<Media.Image> imageProjector() {
        return media == null ? null : media.projector(Media.Image.class).orElse(null);
    }

    @Override
    public int mediaPositions(Media source) {
        MediaProjector<Media.Image> projector = imageProjector();
        if (projector == null)
            throw new UnsupportedOperationException(
                    "image input needs the model's mmproj companion, which was not loaded");
        if (source instanceof Media.Image image) return projector.positions(image);
        throw new UnsupportedOperationException("Qwen4 takes images only");
    }

    /** What the template's {@code render_tools} serializes: always the function envelope. */
    private static Map<String, Object> declaration(Tool tool) {
        Map<String, Object> definition = tool.definition();
        if ("function".equals(definition.get("type")) && definition.containsKey("function"))
            return definition;
        Map<String, Object> envelope = new LinkedHashMap<>();
        envelope.put("type", "function");
        envelope.put("function", ToolCallSyntax.functionObject(tool));
        return envelope;
    }

    private static String resultText(Message message) {
        StringBuilder text = new StringBuilder();
        for (Content part : message.content()) {
            switch (part) {
                case Content.ToolResult result -> text.append(result.text());
                case Content.Text plain -> text.append(plain.text());
                default -> throw new AssertionError(part); // requireShape
            }
        }
        return text.toString();
    }

    private static void requireShape(Message message) {
        Role role = message.role();
        boolean assistant = role.equals(Role.ASSISTANT), tool = role.equals(Role.TOOL);
        if (!assistant
                && !tool
                && !role.equals(Role.USER)
                && !role.equals(Role.SYSTEM)
                && !role.equals(Role.DEVELOPER))
            throw new UnsupportedConversation(
                    "Unexpected message role "
                            + role.name()
                            + ". Supported roles are system, developer, user, assistant and tool.");
        for (Content part : message.content()) {
            boolean ok =
                    switch (part) {
                        case Content.Text ignored -> true;
                        case Content.Reasoning ignored -> assistant;
                        case Content.ToolCall ignored -> assistant;
                        case Content.ToolResult ignored -> tool;
                        case Content.Media value ->
                                role.equals(Role.USER) && value.media() instanceof Media.Image;
                    };
            if (!ok)
                throw new UnsupportedConversation(
                        "a Qwen4 "
                                + role.name()
                                + " turn cannot carry "
                                + (part instanceof Content.Media
                                        ? "this media: images go in user turns, and Qwen4 takes"
                                                + " images only"
                                        : part.getClass().getSimpleName()));
        }
    }

    /**
     * The template's tool-result ordering: a run of results after an assistant turn is put in the
     * order of that turn's calls when every result names one of them by id; a run with a result
     * that names none keeps the order it came in.
     */
    private static List<Message> ordered(List<Message> messages) {
        List<Message> out = new ArrayList<>(messages.size());
        List<String> callIds = List.of();
        for (int i = 0; i < messages.size(); ) {
            Message message = messages.get(i);
            if (!message.role().equals(Role.TOOL)) {
                if (message.role().equals(Role.ASSISTANT)) {
                    callIds = new ArrayList<>();
                    for (Content part : message.content())
                        if (part instanceof Content.ToolCall call && !call.id().isEmpty())
                            callIds.add(call.id());
                }
                out.add(message);
                i++;
                continue;
            }
            int end = i;
            while (end < messages.size() && messages.get(end).role().equals(Role.TOOL)) end++;
            List<Message> run = new ArrayList<>(messages.subList(i, end));
            Map<Message, Integer> position = new IdentityHashMap<>();
            boolean resolved = true;
            for (Message result : run) {
                int at = -1;
                for (Content part : result.content())
                    if (part instanceof Content.ToolResult r && at < 0 && !r.callId().isEmpty())
                        at = callIds.indexOf(r.callId());
                resolved &= at >= 0;
                position.put(result, at);
            }
            if (resolved) run.sort(Comparator.comparingInt(position::get));
            out.addAll(run);
            i = end;
        }
        return out;
    }

    @Override
    public ReplyParser parser(Tokenizer tokenizer) {
        return spans().parser();
    }

    @Override
    public Optional<ReplyLanguage.Selection> constrainedReply(String grammar) {
        return Optional.of(spans().constrained(grammar));
    }

    @Override
    public Optional<ReplyLanguage.Selection> constrainedReply(String grammar, boolean calls) {
        return Optional.of(spans().constrained(grammar, calls));
    }

    /** Forced calls: the header carries an offered name, the arguments stay the model's own. */
    @Override
    public Optional<ReplyLanguage.Selection> forcedCall(List<Tool> callableTools) {
        if (callableTools.isEmpty()) return Optional.empty();
        return Optional.of(spans().forcedCall(callableTools, tool -> "\n<function=" + tool.name()));
    }

    private ReplyLanguage.Spans spans; // the family's derived faces, markers written once

    private ReplyLanguage.Spans spans() {
        if (spans == null)
            spans =
                    new ReplyLanguage.Spans(
                            "<think>",
                            "</think>",
                            "<tool_call>",
                            "</tool_call>",
                            ToolCallSyntax::parseFunctionXml,
                            ReplyLanguage.mark("<|im_end|>"),
                            tokenizer);
        return spans;
    }
}
