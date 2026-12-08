package com.qxotic.jinfer.server;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.ContentKey;
import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.Verbatim;
import com.qxotic.jinfer.llm.Generator;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jinfer.media.Media;
import com.qxotic.toknroll.IntSequence;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;

class OpenAiChatTest {

    /**
     * A spoken reply comes back in history by its {@code audio.id}: the kept turn is its words and
     * its exact record, the speech itself not kept; an id the server does not hold is refused.
     */
    @Test
    void assistantAudioReplaysTheKeptTurn() {
        SpokenTurns turns = new SpokenTurns();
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
                                new Content.Media(
                                        new Media.Audio(new float[480], 24_000, 1),
                                        null,
                                        Optional.of("Paris."))),
                        record);
        String id = SpokenTurns.newId();
        assertTrue(turns.put(id, spoken) > System.currentTimeMillis() / 1000);
        List<Message> messages =
                OpenAiChat.messages(
                        List.of(
                                Map.of("role", "user", "content", "Capital of France?"),
                                Map.of("role", "assistant", "audio", Map.of("id", id))),
                        turns);
        Message replayed = messages.get(1);
        assertEquals(Role.ASSISTANT, replayed.role());
        assertEquals("Paris.", replayed.text());
        assertTrue(replayed.speech().isEmpty(), "the speech is not kept: the record replays it");
        assertTrue(replayed.verbatim() == record, "the record replays");
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        OpenAiChat.messages(
                                List.of(
                                        Map.of(
                                                "role",
                                                "assistant",
                                                "audio",
                                                Map.of("id", "audio_x"))),
                                turns));
    }

    @Test
    void schemaInstructionsPreserveTheSchemaAndStayStableAcrossTurns() {
        Map<String, Object> schema =
                Map.of(
                        "$defs",
                        Map.of("answer", Map.of("enum", List.of("yes", "no"))),
                        "$ref",
                        "#/$defs/answer");
        Message system = Message.system("Be concise.");
        Message user =
                new Message(
                        Role.USER, List.of(new Content.Text("Question"), new Content.Text("?")));
        List<Message> messages = new ArrayList<>(List.of(system, user));
        OpenAiChat.describeSchema(messages, "Answer", schema);
        assertEquals("Be concise.", system.text(), "the caller's message is immutable");
        assertEquals(user, messages.getLast());
        assertEquals(
                "Be concise.\n\nYour final answer must be JSON matching this schema (Answer): "
                        + JsonCodec.stringify(schema),
                messages.getFirst().text());
        List<Message> next =
                new ArrayList<>(
                        List.of(system, user, Message.assistant("yes"), Message.user("Next?")));
        OpenAiChat.describeSchema(next, "Answer", schema);
        assertEquals(messages.getFirst(), next.getFirst());

        List<Message> noSystem = new ArrayList<>(List.of(user));
        OpenAiChat.describeSchema(noSystem, null, schema);
        assertEquals(
                "Your final answer must be JSON matching this schema: "
                        + JsonCodec.stringify(schema),
                noSystem.getFirst().text(),
                "a schema without a name keeps the plain line");
        assertEquals(Role.SYSTEM, noSystem.getFirst().role());
        assertEquals(user, noSystem.getLast());
    }

    @Test
    void aCancelledPassKeepsTheWordsItProduced() {
        // the engine drops a cancelled reply; the words a streaming caller saw come back through
        // `produced`, with the finish reason still "cancelled" and the tokens still counted
        Generator.GenerationResult result =
                new Generator.GenerationResult(
                        new int[] {1, 2, 3},
                        OptionalInt.empty(),
                        Generator.FinishReason.ABORT,
                        Duration.ofMillis(5),
                        Duration.ofMillis(7));
        ChatEngine.Completion cancelled =
                new ChatEngine.Completion(
                        null, result, false, 10, 0, 0, PromptCache.Tier.FRESH, null);
        Reply kept =
                OpenAiChat.reply(cancelled, Message.assistant("Once upon a"), List.of(), false);
        assertEquals("cancelled", kept.finishReason());
        assertEquals("Once upon a", kept.text());
        assertEquals(3, kept.completionTokens());
        Reply silent = OpenAiChat.reply(cancelled, null, List.of(), false);
        assertEquals("cancelled", silent.finishReason());
        assertEquals("", silent.text());
        // a finished pass answers for itself, whatever the caller saw streamed
        ChatEngine.Completion done =
                new ChatEngine.Completion(
                        Message.assistant("Paris"),
                        result,
                        true,
                        10,
                        0,
                        0,
                        PromptCache.Tier.FRESH,
                        null);
        assertEquals(
                "Paris",
                OpenAiChat.reply(done, Message.assistant("ignored"), List.of(), false).text());
    }

    /**
     * A forced call keeps the request's thinking: the engine unthinks the call it seeds, and an
     * always-reasoning model refuses an explicit thinking off, so forcing it here broke {@code
     * tool_choice: required} there.
     */
    @Test
    void aForcedCallLeavesThinkingToTheEngine() {
        Map<String, Object> request =
                Map.of(
                        "messages",
                        List.of(Map.of("role", "user", "content", "What time is it?")),
                        "tools",
                        List.of(Map.of("type", "function", "function", Map.of("name", "get_time"))),
                        "tool_choice",
                        "required",
                        "chat_template_kwargs",
                        Map.of("enable_thinking", true));
        ChatEngine.Request lowered =
                OpenAiChat.lower(
                                request,
                                Values.asArray(request.get("messages"), "messages"),
                                ServerConfig.local(0),
                                Sampling.GREEDY,
                                null)
                        .request();
        assertTrue(lowered.thinking());
        assertEquals(ChatEngine.ForcedTool.ANY, lowered.forcedTool());
    }

    @Test
    void anOmittedSeedStaysUnseeded() {
        Sampling defaults = new Sampling(0.8f, 0.95f, 40, 0.05f, null);
        assertNull(OpenAiChat.sampling(Map.of(), defaults).seed());
        assertEquals(42L, OpenAiChat.sampling(Map.of("seed", 42), defaults).seed());
    }

    @Test
    void reasoningKnobsAreNullUnlessGiven() {
        assertNull(OpenAiChat.reasoningMax(Map.of()));
        assertNull(OpenAiChat.reasoningCutoffMessage(Map.of()));
        assertEquals(64, OpenAiChat.reasoningMax(Map.of("max_reasoning_tokens", 64)));
        assertEquals(
                "... Let me wrap up.",
                OpenAiChat.reasoningCutoffMessage(
                        Map.of("reasoning_cutoff_message", "... Let me wrap up.")));
    }

    @Test
    void malformedEchoedArgumentsAreTheClientsFault() {
        // an assistant turn echoed with a model's broken JSON: a 400 through the worker's
        // IllegalArgumentException mapping, never a 500 with a stack trace
        IllegalArgumentException e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> OpenAiChat.parseArguments("{\"city\": Paris"));
        assertTrue(e.getMessage().contains("arguments"), e.getMessage());
    }

    @Test
    void reasoningEffortIsTheOpenAiSpellingOfThinking() {
        assertEquals(false, OpenAiChat.thinking(Map.of("reasoning_effort", "none"), true));
        assertEquals(true, OpenAiChat.thinking(Map.of("reasoning_effort", "low"), false));
        assertEquals(
                false,
                OpenAiChat.thinking(
                        Map.of(
                                "reasoning_effort",
                                "high",
                                "chat_template_kwargs",
                                Map.of("enable_thinking", false)),
                        true),
                "the explicit kwarg wins");
        assertEquals(true, OpenAiChat.thinking(Map.of(), true));
    }

    @Test
    void finishReasonSaysWhatEndedTheReply() {
        assertEquals(
                "tool_calls", OpenAiChat.finishReason(Generator.FinishReason.STOP, true, false));
        assertEquals("stop", OpenAiChat.finishReason(Generator.FinishReason.LENGTH, false, true));
        assertEquals("stop", OpenAiChat.finishReason(Generator.FinishReason.STOP, false, false));
        assertEquals(
                "length", OpenAiChat.finishReason(Generator.FinishReason.LENGTH, false, false));
        // a reply cut short is "length", OpenAI's value for it; never "stop", never outside the set
        assertEquals(
                "length", OpenAiChat.finishReason(Generator.FinishReason.TIMEOUT, false, false));
        assertEquals("length", OpenAiChat.finishReason(Generator.FinishReason.ABORT, false, false));
        assertEquals("length", OpenAiChat.finishReason(Generator.FinishReason.LENGTH, true, false));
        assertEquals(
                "length", OpenAiChat.finishReason(Generator.FinishReason.TIMEOUT, true, false));
    }
}
