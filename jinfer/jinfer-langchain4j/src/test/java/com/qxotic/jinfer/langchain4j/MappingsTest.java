package com.qxotic.jinfer.langchain4j;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.chat.Verbatim;
import com.qxotic.jinfer.codecs.AudioCodec;
import com.qxotic.jinfer.codecs.VideoSampler;
import com.qxotic.jinfer.llm.Generator;
import com.qxotic.jinfer.media.Media;
import com.qxotic.toknroll.IntSequence;
import dev.langchain4j.agent.tool.ToolExecutionRequest;
import dev.langchain4j.agent.tool.ToolSpecification;
import dev.langchain4j.data.audio.Audio;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.data.message.AudioContent;
import dev.langchain4j.data.message.ChatMessage;
import dev.langchain4j.data.message.ChatMessageDeserializer;
import dev.langchain4j.data.message.ChatMessageSerializer;
import dev.langchain4j.data.message.CustomMessage;
import dev.langchain4j.data.message.ImageContent;
import dev.langchain4j.data.message.SystemMessage;
import dev.langchain4j.data.message.ToolExecutionResultMessage;
import dev.langchain4j.data.message.UserMessage;
import dev.langchain4j.exception.UnsupportedFeatureException;
import dev.langchain4j.model.chat.request.json.JsonAnyOfSchema;
import dev.langchain4j.model.chat.request.json.JsonArraySchema;
import dev.langchain4j.model.chat.request.json.JsonNullSchema;
import dev.langchain4j.model.chat.request.json.JsonObjectSchema;
import dev.langchain4j.model.chat.request.json.JsonReferenceSchema;
import dev.langchain4j.model.chat.request.json.JsonStringSchema;
import dev.langchain4j.model.output.FinishReason;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.UncheckedIOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The mapping seam, model-free: typed messages, fallback maps, tools, replies, finish reasons. */
class MappingsTest {

    @Test
    void customMessageIsRefusedLoudly() {
        // the Ollama custom-role passthrough (a "context" role for guardian models) has no
        // jinfer equivalent: no family template has a slot for caller-invented roles, so a
        // CustomMessage must refuse loudly instead of being silently dropped from the prompt
        UnsupportedFeatureException e =
                assertThrows(
                        UnsupportedFeatureException.class,
                        () ->
                                Mappings.toMessages(
                                        List.of(
                                                UserMessage.from("hi"),
                                                CustomMessage.from(
                                                        Map.of("role", "context", "content", "x"))),
                                        VideoSampler.UNIFORM,
                                        new Replies()));
        assertTrue(e.getMessage().contains("CUSTOM"), e.getMessage());
    }

    @Test
    void conversationRoundTrip() {
        List<ChatMessage> in =
                List.of(
                        SystemMessage.from("be brief"),
                        UserMessage.from("hi"),
                        AiMessage.from("hello"),
                        ToolExecutionResultMessage.from("call1", "get_weather", "18C"));
        List<Message> out = Mappings.toMessages(in, VideoSampler.UNIFORM, new Replies());
        assertEquals(Role.SYSTEM, out.get(0).role());
        assertEquals("be brief", out.get(0).text());
        assertEquals(Role.USER, out.get(1).role());
        assertEquals(Role.ASSISTANT, out.get(2).role());
        assertEquals(Role.TOOL, out.get(3).role());
        Content.ToolResult r =
                assertInstanceOf(Content.ToolResult.class, out.get(3).content().get(0));
        assertEquals("call1", r.callId());
        assertEquals("18C", r.text());
    }

    @Test
    void assistantToolCallsBothDirections() {
        AiMessage withCall =
                AiMessage.builder()
                        .toolExecutionRequests(
                                List.of(
                                        ToolExecutionRequest.builder()
                                                .id("c1")
                                                .name("get_weather")
                                                .arguments("{\"city\": \"Paris\"}")
                                                .build()))
                        .build();
        Message m =
                Mappings.toMessages(List.of(withCall), VideoSampler.UNIFORM, new Replies()).get(0);
        Content.ToolCall call = assertInstanceOf(Content.ToolCall.class, m.content().get(0));
        assertEquals("get_weather", call.name());
        assertEquals(Map.of("city", "Paris"), call.arguments());

        AiMessage back = Mappings.toAiMessage(m);
        assertTrue(back.hasToolExecutionRequests());
        assertEquals("get_weather", back.toolExecutionRequests().get(0).name());
        assertEquals("{\"city\":\"Paris\"}", back.toolExecutionRequests().get(0).arguments());
    }

    @Test
    void toolSpecCanonicalJson() {
        ToolSpecification spec =
                ToolSpecification.builder()
                        .name("get_weather")
                        .description("Get current weather for a city")
                        .parameters(
                                JsonObjectSchema.builder()
                                        .addStringProperty("city")
                                        .required("city")
                                        .build())
                        .build();
        Tool tool = Mappings.toTools(List.of(spec)).get(0);
        assertEquals("get_weather", tool.name());
        // the OpenAI-shaped function definition the templates weld into the prompt
        assertEquals(
                Map.of(
                        "type",
                        "function",
                        "function",
                        Map.of(
                                "name", "get_weather",
                                "description", "Get current weather for a city",
                                "parameters",
                                        Map.of(
                                                "type", "object",
                                                "properties",
                                                        Map.of("city", Map.of("type", "string")),
                                                "required", List.of("city")))),
                tool.definition());
        // the cached-prompt hit test hangs on this: a REBUILT but identical spec renders equal,
        // so a request re-stating a view's welded tools compares equal by value, not identity
        ToolSpecification rebuilt =
                ToolSpecification.builder()
                        .name("get_weather")
                        .description("Get current weather for a city")
                        .parameters(
                                JsonObjectSchema.builder()
                                        .addStringProperty("city")
                                        .required("city")
                                        .build())
                        .build();
        assertEquals(Mappings.toTools(List.of(spec)), Mappings.toTools(List.of(rebuilt)));
    }

    @Test
    void cyclicRefSchemaDoesNotStackOverflow() {
        JsonObjectSchema tree =
                JsonObjectSchema.builder()
                        .addProperty("value", JsonStringSchema.builder().build())
                        .addProperty(
                                "children",
                                JsonArraySchema.builder()
                                        .items(
                                                JsonReferenceSchema.builder()
                                                        .reference("Node")
                                                        .build())
                                        .build())
                        .definitions(
                                Map.of(
                                        "Node",
                                        JsonObjectSchema.builder()
                                                .addProperty(
                                                        "next",
                                                        JsonReferenceSchema.builder()
                                                                .reference("Node")
                                                                .build())
                                                .build()))
                        .build();
        ToolSpecification spec =
                ToolSpecification.builder().name("walk_tree").parameters(tree).build();
        List<Tool> tools = Mappings.toTools(List.of(spec));
        assertEquals(1, tools.size());
    }

    @Test
    void reasoningSplitsIntoThinking() {
        Message reply =
                new Message(
                        Role.ASSISTANT,
                        List.of(new Content.Reasoning("pondering"), new Content.Text("answer")));
        AiMessage ai = Mappings.toAiMessage(reply);
        assertEquals("pondering", ai.thinking());
        assertEquals("answer", ai.text());
    }

    /**
     * A spoken reply's speech is the AiMessage's audio, one WAV clip beside the transcript, and its
     * echo replays the record the speech is said from.
     */
    @Test
    void aSpokenReplyIsTheAiMessagesAudioAndEchoesWhole() {
        Media.Audio clip = new Media.Audio(new float[480], 24_000, 1);
        Verbatim record =
                new Verbatim(
                        new ContentKey("test-model"),
                        IntSequence.of(5, Verbatim.FRAME, 6, Verbatim.FRAME),
                        IntSequence.of(new int[24]));
        Message spoken =
                new Message(
                        Role.ASSISTANT,
                        List.of(
                                new Content.Text("Paris."),
                                new Content.Media(clip, null, Optional.of("Paris."))),
                        record);
        AiMessage ai = Mappings.toAiMessage(spoken);
        assertEquals("Paris.", ai.text(), "the transcript is the text");
        assertEquals(1, ai.audios().size(), "one clip");
        assertEquals("audio/wav", ai.audios().get(0).mimeType());
        assertArrayEquals(AudioCodec.wav(clip), ai.audios().get(0).binaryData());
        Replies replies = new Replies();
        replies.remember(ai, record);
        assertEquals(
                record,
                Mappings.toMessages(List.of(ai), VideoSampler.UNIFORM, replies).get(0).verbatim(),
                "the echo replays the record");
        assertTrue(
                Mappings.toAiMessage(Message.assistant("Paris.")).audios().isEmpty(),
                "a text reply has no audio");
    }

    /**
     * A reply survives langchain4j's JSON chat memory (the JDBC, Redis, ... stores): the message
     * carries langchain4j's fields only, and its stored echo still replays the record. An edited
     * echo, or one this model never produced, renders from its parts.
     */
    @Test
    void aStoredEchoReplaysItsRecord() {
        Verbatim record =
                new Verbatim(
                        new ContentKey("test-model"), IntSequence.of(7, 8, 9), IntSequence.empty());
        Message reply =
                new Message(
                        Role.ASSISTANT,
                        List.of(
                                new Content.Reasoning("checking"),
                                new Content.Text("Sunny."),
                                new Content.ToolCall("c1", "weather", Map.of("city", "Rome"))),
                        record);
        AiMessage delivered = Mappings.toAiMessage(reply);
        assertTrue(delivered.attributes().isEmpty(), "nothing of jinfer's rides on the message");
        Replies replies = new Replies();
        replies.remember(delivered, record);

        AiMessage stored =
                (AiMessage)
                        ChatMessageDeserializer.messageFromJson(
                                ChatMessageSerializer.messageToJson(delivered));
        Message echo = Mappings.toMessages(List.of(stored), VideoSampler.UNIFORM, replies).get(0);
        assertEquals(record, echo.verbatim());
        assertEquals(reply.content(), echo.content());

        AiMessage edited = stored.toBuilder().text("Rainy.").build();
        assertEquals(
                Verbatim.NONE,
                Mappings.toMessages(List.of(edited), VideoSampler.UNIFORM, replies)
                        .get(0)
                        .verbatim());
        assertEquals(
                Verbatim.NONE,
                Mappings.toMessages(List.of(stored), VideoSampler.UNIFORM, new Replies())
                        .get(0)
                        .verbatim(),
                "another model's table, or this one after a restart");
    }

    @Test
    void theSplitPreservesWhitespaceVerbatim() {
        // the GPULlama3 splitter laws at jinfer's structural boundary: NOTHING is trimmed or
        // re-spaced crossing the reasoning/content seam - downstream code (AiServices parsers,
        // user output) sees exactly the model's bytes
        Message reply =
                new Message(
                        Role.ASSISTANT,
                        List.of(
                                new Content.Reasoning("  r\n\n r2  "),
                                new Content.Text("line1\nline2\n\n  indented")));
        AiMessage ai = Mappings.toAiMessage(reply);
        assertEquals("  r\n\n r2  ", ai.thinking(), "thinking keeps its exact whitespace");
        assertEquals(
                "line1\nline2\n\n  indented",
                ai.text(),
                "text after a thinking block is not trimmed");

        // no reasoning: the text passes through byte-identical, padding included
        AiMessage plain =
                Mappings.toAiMessage(
                        new Message(Role.ASSISTANT, List.of(new Content.Text("  padded  "))));
        assertEquals("  padded  ", plain.text());
        assertNull(plain.thinking(), "no reasoning lane, no thinking field");

        // reasoning only: text stays absent (never an empty string inventing content)
        AiMessage thoughtsOnly =
                Mappings.toAiMessage(
                        new Message(Role.ASSISTANT, List.of(new Content.Reasoning("hmm"))));
        assertNull(thoughtsOnly.text());
        assertEquals("hmm", thoughtsOnly.thinking());
    }

    @Test
    void finishReasons() {
        assertEquals(
                FinishReason.STOP, Mappings.toFinishReason(Generator.FinishReason.STOP, false));
        assertEquals(
                FinishReason.TOOL_EXECUTION,
                Mappings.toFinishReason(Generator.FinishReason.STOP, true));
        assertEquals(
                FinishReason.LENGTH, Mappings.toFinishReason(Generator.FinishReason.LENGTH, false));
        assertEquals(
                FinishReason.OTHER, Mappings.toFinishReason(Generator.FinishReason.ABORT, false));
    }

    @Test
    void imageContentDecodesToMediaBlob() throws Exception {
        var img = new BufferedImage(4, 3, BufferedImage.TYPE_INT_RGB);
        var png = new ByteArrayOutputStream();
        ImageIO.write(img, "png", png);
        String base64 = Base64.getEncoder().encodeToString(png.toByteArray());

        Message m =
                Mappings.toMessages(
                                List.of(UserMessage.from(ImageContent.from(base64, "image/png"))),
                                VideoSampler.UNIFORM,
                                new Replies())
                        .get(0);
        Content.Media blob = assertInstanceOf(Content.Media.class, m.content().get(0));
        var decoded = assertInstanceOf(Media.Image.class, blob.media());
        assertEquals(4, decoded.width());
        assertEquals(3, decoded.height());
    }

    /** An Audio carries bytes, base64 or a file; a reply's own clip sent back carries bytes. */
    @Test
    void audioContentDecodesFromBytesAsFromBase64() {
        byte[] wav = AudioCodec.wav(new Media.Audio(new float[1600], 16_000, 1));
        Content.Media fromBytes =
                Mappings.media(
                        AudioContent.from(
                                Audio.builder().binaryData(wav).mimeType("audio/wav").build()),
                        VideoSampler.UNIFORM);
        Content.Media fromBase64 =
                Mappings.media(
                        AudioContent.from(Base64.getEncoder().encodeToString(wav), "audio/wav"),
                        VideoSampler.UNIFORM);
        Media.Audio decoded = assertInstanceOf(Media.Audio.class, fromBytes.media());
        assertEquals(16_000, decoded.sampleRate());
        assertEquals(1600, decoded.pcm().length);
        assertEquals(fromBase64.key(), fromBytes.key(), "the same bytes, the same cache key");
    }

    @Test
    void badMediaRejectedLoudly() {
        assertThrows(
                UncheckedIOException.class,
                () ->
                        Mappings.toMessages(
                                List.of(UserMessage.from(ImageContent.from("aGk=", "image/png"))),
                                VideoSampler.UNIFORM,
                                new Replies()));
        assertThrows(
                UnsupportedFeatureException.class,
                () ->
                        Mappings.toMessages(
                                List.of(
                                        UserMessage.from(
                                                ImageContent.from(
                                                        URI.create("https://example.com/a.png")))),
                                VideoSampler.UNIFORM,
                                new Replies()));
    }

    /** A decode failure names the input, inline or a file, and keeps the codec's reason. */
    @Test
    void undecodableMediaNamesTheInputAndTheReason(@TempDir Path dir) throws Exception {
        UncheckedIOException inline =
                assertThrows(
                        UncheckedIOException.class,
                        () ->
                                Mappings.media(
                                        ImageContent.from("aGk=", "image/png"),
                                        VideoSampler.UNIFORM));
        assertTrue(
                inline.getMessage()
                        .startsWith("image inline image/png, 2 bytes could not be decoded: "),
                inline.getMessage());
        assertTrue(inline.getMessage().endsWith(inline.getCause().getMessage()));

        Path file = Files.write(dir.resolve("cat.wav"), new byte[] {'h', 'i'});
        UncheckedIOException fromFile =
                assertThrows(
                        UncheckedIOException.class,
                        () ->
                                Mappings.media(
                                        AudioContent.from(file.toUri()), VideoSampler.UNIFORM));
        assertTrue(
                fromFile.getMessage().startsWith("audio " + file + " could not be decoded: "),
                fromFile.getMessage());
        assertTrue(fromFile.getMessage().endsWith(fromFile.getCause().getMessage()));
    }

    // ---- the schema line: what the grammar cannot tell the model ----

    @Test
    void describeSchemaSketchesEveryShapeInOneLine() {
        JsonObjectSchema item =
                JsonObjectSchema.builder()
                        .addStringProperty("sku")
                        .addIntegerProperty("qty")
                        .build();
        JsonObjectSchema root =
                JsonObjectSchema.builder()
                        .addStringProperty("name", "full name")
                        .addIntegerProperty("year")
                        .addEnumProperty("genre", List.of("comedy", "drama"))
                        .addProperty(
                                "address",
                                JsonObjectSchema.builder().addStringProperty("city").build())
                        .addProperty("items", JsonArraySchema.builder().items(item).build())
                        .addProperty(
                                "nickname",
                                JsonAnyOfSchema.builder()
                                        .anyOf(new JsonStringSchema(), new JsonNullSchema())
                                        .build())
                        .addProperty("ref", JsonReferenceSchema.builder().reference("Item").build())
                        .definitions(Map.of("Item", item))
                        .required("name", "year")
                        .build();
        assertEquals(
                "Reply with JSON of this shape: {\"name\": string (full name), \"year\": integer,"
                        + " \"genre\": \"comedy\"|\"drama\", \"address\": {\"city\": string},"
                        + " \"items\": [{\"sku\": string, \"qty\": integer}], \"nickname\":"
                        + " string|null, \"ref\": {\"sku\": string, \"qty\": integer}} Leave out a"
                        + " field the text does not give.",
                Mappings.describeSchema(Mappings.toSchemaMap(root)));
    }

    @Test
    void theSchemaLineLandsOnTheLastUserMessageOnly() {
        List<Message> messages =
                new ArrayList<>(
                        List.of(
                                Message.system("Be terse."),
                                Message.user("first"),
                                Message.assistant("ok"),
                                Message.user("Extract the person from: Ada, 1815.")));
        JinferChatModel.describeSchemaOnTheLastUserMessage(
                messages,
                Mappings.toSchemaMap(
                        JsonObjectSchema.builder()
                                .addStringProperty("name")
                                .addIntegerProperty("year")
                                .build()));
        assertEquals("first", messages.get(1).text(), "earlier user turns are untouched");
        assertEquals(
                "Extract the person from: Ada, 1815.\n\nReply with JSON of this shape: {\"name\":"
                        + " string, \"year\": integer} Leave out a field the text does not give.",
                messages.get(3).text());
        assertEquals(Role.USER, messages.get(3).role());
    }

    /** A model may send a null argument; the adapter forwards JSON null instead of failing. */
    @Test
    void aNullToolArgumentIsForwardedAsJsonNull() {
        Map<String, Object> args = new LinkedHashMap<>();
        args.put("origin", "Zurich");
        args.put("flexible", null);
        Message reply =
                new Message(
                        Role.ASSISTANT, List.of(new Content.ToolCall("c1", "book_flight", args)));
        AiMessage ai = Mappings.toAiMessage(reply);
        assertEquals(
                "{\"origin\":\"Zurich\",\"flexible\":null}",
                ai.toolExecutionRequests().get(0).arguments());
    }

    /** With tools offered, the line waits for a tool result: round one is the tool decision. */
    @Test
    void theSchemaLineWaitsForTheToolRound() {
        List<Message> roundOne = List.of(Message.user("Report the weather in Lisbon."));
        assertFalse(JinferChatModel.afterAToolRound(roundOne));
        List<Message> roundTwo =
                List.of(
                        Message.user("Report the weather in Lisbon."),
                        new Message(
                                Role.ASSISTANT,
                                List.of(
                                        new Content.ToolCall(
                                                "c1", "temperature", Map.of("city", "Lisbon")))),
                        new Message(Role.TOOL, List.of(new Content.ToolResult("c1", "21.5"))));
        assertTrue(JinferChatModel.afterAToolRound(roundTwo));
    }

    /** A stringified array or object is unwrapped only where the tool declares that shape. */
    @Test
    void stringifiedArgumentsUnwrapWhereTheToolDeclaresAnArrayOrObject() {
        Tool tag =
                new Tool(
                        "tag_ticket",
                        Map.of(
                                "type",
                                "function",
                                "function",
                                Map.of(
                                        "name",
                                        "tag_ticket",
                                        "parameters",
                                        Map.of(
                                                "type",
                                                "object",
                                                "properties",
                                                Map.of(
                                                        "priorities", Map.of("type", "array"),
                                                        "amounts", Map.of("type", "object"),
                                                        "note", Map.of("type", "string"))))));
        AiMessage sent =
                AiMessage.builder()
                        .toolExecutionRequests(
                                List.of(
                                        ToolExecutionRequest.builder()
                                                .id("c1")
                                                .name("tag_ticket")
                                                .arguments(
                                                        "{\"priorities\":\"[\\\"high\\\"]\",\"amounts\":\"{\\\"a\\\":1}\",\"note\":\"[keep]\"}")
                                                .build()))
                        .build();
        AiMessage fixed = Mappings.unwrapStringifiedArguments(sent, List.of(tag));
        assertEquals(
                "{\"priorities\":[\"high\"],\"amounts\":{\"a\":1},\"note\":\"[keep]\"}",
                fixed.toolExecutionRequests().get(0).arguments());
        assertEquals("c1", fixed.toolExecutionRequests().get(0).id());
        // a well-formed call, or an unknown tool, passes through untouched (same instance)
        AiMessage fine =
                AiMessage.builder()
                        .toolExecutionRequests(
                                List.of(
                                        ToolExecutionRequest.builder()
                                                .name("tag_ticket")
                                                .arguments("{\"priorities\":[\"low\"]}")
                                                .build()))
                        .build();
        assertTrue(Mappings.unwrapStringifiedArguments(fine, List.of(tag)) == fine);
        assertTrue(Mappings.unwrapStringifiedArguments(sent, List.of()) == sent);
        // the pythonic spelling a 1B model falls into is unwrapped too
        AiMessage pythonic =
                AiMessage.builder()
                        .toolExecutionRequests(
                                List.of(
                                        ToolExecutionRequest.builder()
                                                .name("tag_ticket")
                                                .arguments(
                                                        "{\"amounts\":\"{'travel': 120.5, 'meals':"
                                                                + " 42}\"}")
                                                .build()))
                        .build();
        assertEquals(
                "{\"amounts\":{\"travel\":120.5,\"meals\":42}}",
                Mappings.unwrapStringifiedArguments(pythonic, List.of(tag))
                        .toolExecutionRequests()
                        .get(0)
                        .arguments());
    }
}
