package com.qxotic.jinfer.isolated;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;

import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.Channel;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.Modality;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.chat.Verbatim;
import com.qxotic.jinfer.llm.Generator;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jinfer.llm.SpeculativeDecoding;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jota.runtime.isolated.wire.Wire;
import com.qxotic.toknroll.IntSequence;
import java.time.Duration;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import org.junit.jupiter.api.Test;

class ChatWireTest {

    private static final Media.Image IMAGE =
            new Media.Image(new float[] {0f, 0.25f, 0.5f, 1f, 0.75f, 0.125f}, 1, 2, 3);

    @Test
    void requestRoundTrips() {
        Map<String, Object> kwargs = new LinkedHashMap<>();
        kwargs.put("enable_thinking", true);
        kwargs.put("none", null);
        Message assistant =
                new Message(
                        Role.ASSISTANT,
                        List.of(
                                new Content.Reasoning("hm"),
                                new Content.ToolCall("c1", "lookup", Map.of("q", "cats"))),
                        new Verbatim(
                                new ContentKey("m"), IntSequence.of(1, 2, 3), IntSequence.empty()));
        Content audio =
                new Content.Media(
                        new Media.Audio(new float[] {-1f, 0f, 1f, 0.5f}, 16000, 2),
                        new ContentKey("k"),
                        Optional.of("hello"));
        Content video =
                new Content.Media(
                        new Media.Video(
                                List.of(new Media.Video.Frame(IMAGE, Duration.ofMillis(40)))));
        List<Message> messages =
                List.of(
                        Message.system("be brief"),
                        Message.user("look", IMAGE),
                        assistant,
                        new Message(Role.TOOL, List.of(new Content.ToolResult("c1", "ok"))),
                        new Message(Role.USER, List.of(audio, video)));
        ChatEngine.Request request =
                new ChatEngine.Request(
                        messages,
                        List.of(Tool.of("lookup", "finds", Map.of("type", "object"))),
                        false,
                        64,
                        -1,
                        "enough",
                        Duration.ofSeconds(3, 5),
                        new Sampling(0.5f, 0.9f, 20, 0.05f, 42L),
                        null,
                        new ChatEngine.ForcedTool.Named("lookup"),
                        List.of("STOP"),
                        kwargs,
                        Set.of(Modality.TEXT));

        Wire.Writer w = Wire.writer();
        ChatWire.writeRequest(w, request);
        ChatEngine.Request back = ChatWire.readRequest(Wire.reader(w.toByteArray()));

        assertEquals(request.tools(), back.tools());
        assertEquals(request.thinking(), back.thinking()); // true, lowered from the kwargs
        assertEquals(request.maxOutputTokens(), back.maxOutputTokens());
        assertEquals(request.maxReasoningTokens(), back.maxReasoningTokens());
        assertEquals(request.reasoningCutoffMessage(), back.reasoningCutoffMessage());
        assertEquals(request.timeout(), back.timeout());
        assertEquals(request.sampling(), back.sampling());
        assertEquals(request.forcedTool(), back.forcedTool());
        assertEquals(request.stops(), back.stops());
        assertEquals(request.templateKwargs(), back.templateKwargs());
        assertEquals(request.output(), back.output());
        assertEquals(request.messages().size(), back.messages().size());
        for (int i = 0; i < request.messages().size(); i++) {
            assertSameMessage(request.messages().get(i), back.messages().get(i));
        }
        // callers compare roles with ==
        assertSame(Role.SYSTEM, back.messages().get(0).role());
        assertSame(Verbatim.NONE, back.messages().get(0).verbatim());
    }

    @Test
    void simpleForcedToolsAndDefaultsRoundTrip() {
        ChatEngine.Request request =
                ChatEngine.Request.builder(List.of(Message.user("hi")), Sampling.GREEDY)
                        .tools(List.of(Tool.of("t", null, null)))
                        .forcedTool(ChatEngine.ForcedTool.ANY)
                        .build();
        Wire.Writer w = Wire.writer();
        ChatWire.writeRequest(w, request);
        ChatEngine.Request back = ChatWire.readRequest(Wire.reader(w.toByteArray()));
        assertSame(ChatEngine.ForcedTool.ANY, back.forcedTool());
        assertEquals(Sampling.GREEDY, back.sampling());
        assertNull(back.templateKwargs());
        assertNull(back.grammar());
    }

    @Test
    void completionRoundTrips() {
        ChatEngine.Completion completion =
                new ChatEngine.Completion(
                        Message.assistant("hi"),
                        new Generator.GenerationResult(
                                new int[] {5, 6},
                                OptionalInt.of(7),
                                Generator.FinishReason.STOP,
                                Duration.ofMillis(3),
                                Duration.ofMillis(9)),
                        true,
                        11,
                        4,
                        1,
                        PromptCache.Tier.SESSION,
                        new SpeculativeDecoding.SpeculationResult(
                                IntSequence.of(5, 6),
                                IntSequence.of(5, 6, 7),
                                OptionalInt.empty(),
                                Generator.FinishReason.LENGTH,
                                Duration.ofMillis(8),
                                3,
                                2,
                                1));
        Wire.Writer w = Wire.writer();
        ChatWire.writeCompletion(w, completion);
        ChatEngine.Completion back = ChatWire.readCompletion(Wire.reader(w.toByteArray()));
        assertSameMessage(completion.reply(), back.reply());
        assertArrayEquals(completion.result().tokens(), back.result().tokens());
        assertEquals(completion.result().stopToken(), back.result().stopToken());
        assertEquals(completion.result().finishReason(), back.result().finishReason());
        assertEquals(completion.result().promptTime(), back.result().promptTime());
        assertEquals(completion.result().decodeTime(), back.result().decodeTime());
        assertEquals(completion.stopped(), back.stopped());
        assertEquals(completion.promptTokens(), back.promptTokens());
        assertEquals(completion.restoredTokens(), back.restoredTokens());
        assertEquals(completion.reasoningTokens(), back.reasoningTokens());
        assertEquals(completion.tier(), back.tier());
        assertEquals(completion.speculation(), back.speculation());

        ChatEngine.Completion cancelled =
                new ChatEngine.Completion(null, null, false, 3, 0, 0, null, null);
        w = Wire.writer();
        ChatWire.writeCompletion(w, cancelled);
        assertEquals(cancelled, ChatWire.readCompletion(Wire.reader(w.toByteArray())));
    }

    @Test
    void streamItemsReachTheSinkWithTheSharedChannels() {
        List<ChatEngine.Delta> deltas = new ArrayList<>();
        List<Media> media = new ArrayList<>();
        ChatEngine.ReplySink sink =
                new ChatEngine.ReplySink() {
                    @Override
                    public void on(ChatEngine.Delta delta) {
                        deltas.add(delta);
                    }

                    @Override
                    public void onMedia(Media part) {
                        media.add(part);
                    }
                };
        ChatWire.deliver(
                ChatWire.delta(
                        new ChatEngine.Delta(Channel.REASONING, "think", IntSequence.of(1, 2))),
                sink);
        ChatWire.deliver(
                ChatWire.delta(new ChatEngine.Delta(new Channel("other"), "x", IntSequence.of())),
                sink);
        ChatWire.deliver(ChatWire.media(new Media.Audio(new float[] {0.5f}, 24000, 1)), sink);
        assertSame(Channel.REASONING, deltas.get(0).channel());
        assertEquals("think", deltas.get(0).text());
        assertEquals(IntSequence.of(1, 2), deltas.get(0).tokens());
        assertEquals("other", deltas.get(1).channel().name());
        Media.Audio audio = (Media.Audio) media.get(0);
        assertArrayEquals(new float[] {0.5f}, audio.pcm());
        assertEquals(24000, audio.sampleRate());
    }

    @Test
    void specRoundTrips() {
        LoadSpec spec =
                LoadSpec.of("model.gguf")
                        .withCompanion("mmproj", java.nio.file.Path.of("p.gguf"))
                        .withCache(2, 8192, 0L)
                        .withCatalog(java.nio.file.Path.of("c.jkvf"), true)
                        .withSpeculationDepth(3)
                        .withFactory(TestEngineFactory.class, Map.of("a", "b"));
        Wire.Writer w = Wire.writer();
        ChatWire.writeSpec(w, spec);
        assertEquals(spec, ChatWire.readSpec(Wire.reader(w.toByteArray())));
        LoadSpec plain = LoadSpec.of("m.gguf");
        w = Wire.writer();
        ChatWire.writeSpec(w, plain);
        assertEquals(plain, ChatWire.readSpec(Wire.reader(w.toByteArray())));
    }

    private static void assertSameMessage(Message expected, Message actual) {
        assertEquals(expected.role(), actual.role());
        assertEquals(expected.verbatim(), actual.verbatim());
        assertEquals(expected.content().size(), actual.content().size());
        for (int i = 0; i < expected.content().size(); i++) {
            Content e = expected.content().get(i);
            Content a = actual.content().get(i);
            if (e instanceof Content.Media em && a instanceof Content.Media am) {
                assertEquals(em.key(), am.key());
                assertEquals(em.caption(), am.caption());
                assertSameMedia(em.media(), am.media());
            } else {
                assertEquals(e, a);
            }
        }
    }

    private static void assertSameMedia(Media expected, Media actual) {
        switch (expected) {
            case Media.Image e -> {
                Media.Image a = (Media.Image) actual;
                assertArrayEquals(e.values(), a.values());
                assertEquals(e.height(), a.height());
                assertEquals(e.width(), a.width());
                assertEquals(e.channels(), a.channels());
            }
            case Media.Audio e -> {
                Media.Audio a = (Media.Audio) actual;
                assertArrayEquals(e.pcm(), a.pcm());
                assertEquals(e.sampleRate(), a.sampleRate());
                assertEquals(e.channels(), a.channels());
            }
            case Media.Video e -> {
                Media.Video a = (Media.Video) actual;
                assertEquals(e.frames().size(), a.frames().size());
                for (int i = 0; i < e.frames().size(); i++) {
                    assertSameMedia(e.frames().get(i).image(), a.frames().get(i).image());
                    assertEquals(e.frames().get(i).timestamp(), a.frames().get(i).timestamp());
                }
            }
        }
    }
}
