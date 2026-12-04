package com.qxotic.jinfer.spring.ai;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.testkit.TestModels;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.ChatClientRequest;
import org.springframework.ai.chat.client.ChatClientResponse;
import org.springframework.ai.chat.client.advisor.MessageChatMemoryAdvisor;
import org.springframework.ai.chat.client.advisor.SafeGuardAdvisor;
import org.springframework.ai.chat.client.advisor.SimpleLoggerAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisor;
import org.springframework.ai.chat.client.advisor.api.CallAdvisorChain;
import org.springframework.ai.chat.client.advisor.api.StreamAdvisor;
import org.springframework.ai.chat.client.advisor.api.StreamAdvisorChain;
import org.springframework.ai.chat.memory.ChatMemory;
import org.springframework.ai.chat.memory.InMemoryChatMemoryRepository;
import org.springframework.ai.chat.memory.MessageWindowChatMemory;
import org.springframework.ai.chat.messages.AssistantMessage;
import org.springframework.ai.chat.messages.Message;
import org.springframework.ai.chat.messages.MessageType;
import org.springframework.ai.chat.messages.UserMessage;
import org.springframework.ai.chat.metadata.Usage;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.ChatOptions;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.tool.function.FunctionToolCallback;
import reactor.core.publisher.Flux;

/**
 * A Spring application's shapes, end to end: the ChatClient fluent API, bean structured output,
 * streaming with usage metadata, the option surface (sampling, reasoning, timeout), a
 * FunctionToolCallback executed BY the advisor chain, conversation memory through {@link
 * MessageChatMemoryAdvisor}, and the advisor chain itself. The generic batteries ({@link
 * AbstractCapabilityIT}, Spring's {@code AbstractToolCallingAdvisorIT}) pin the mapping and advisor
 * contracts; this one is the "does a real Spring app work" pass.
 *
 * <p>Parameterized by model: each subclass names one GGUF; the class skips when it is absent.
 */
@Tag("integration")
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
abstract class AbstractSpringClientIT {

    /** The GGUF ref this subclass runs against. */
    abstract String modelRef();

    /**
     * The reply budget: a family that reasons by default needs room for the span AND the answer.
     */
    int maxTokens() {
        return 256;
    }

    record City(String city, double population_millions) {}

    JinferChatModel model;
    ChatClient client;

    @BeforeAll
    void load() {
        model =
                JinferChatModel.builder()
                        .modelPath(TestModels.require(modelRef()))
                        .contextCapacity(8192)
                        .options(
                                JinferChatOptions.builder()
                                        .maxTokens(maxTokens())
                                        .temperature(0.0)
                                        .build())
                        .build();
        client = ChatClient.builder(model).build();
    }

    @AfterAll
    void unload() {
        if (model != null) model.close();
    }

    @Test
    void fluentCallAndPromptCallAgree() {
        String fluent =
                client.prompt()
                        .user("What is the capital of France? Answer in one word.")
                        .call()
                        .content();
        assertNotNull(fluent);
        assertTrue(fluent.toLowerCase(Locale.ROOT).contains("paris"), fluent);

        ChatResponse response =
                model.call(
                        new Prompt(
                                new UserMessage(
                                        "What is the capital of Japan? Answer in one word."),
                                JinferChatOptions.builder()
                                        .maxTokens(maxTokens())
                                        .temperature(0.0)
                                        .build()));
        String text = response.getResult().getOutput().getText();
        assertTrue(text.toLowerCase(Locale.ROOT).contains("tokyo"), text);

        Usage usage = response.getMetadata().getUsage();
        assertNotNull(usage);
        assertTrue(usage.getPromptTokens() > 0, "prompt tokens billed: " + usage);
        assertTrue(usage.getCompletionTokens() > 0, "completion tokens billed: " + usage);
        assertEquals(usage.getPromptTokens() + usage.getCompletionTokens(), usage.getTotalTokens());
        assertNotNull(response.getResult().getMetadata().getFinishReason());
    }

    @Test
    void beanStructuredOutputBindsTheReply() {
        City city =
                client.prompt()
                        .user(
                                "What is the capital of France and roughly how many million people"
                                        + " live in the city?")
                        .call()
                        .entity(City.class);
        assertNotNull(city);
        assertTrue(city.city().toLowerCase(Locale.ROOT).contains("paris"), city.toString());
        assertTrue(city.population_millions() > 0, city.toString());
    }

    @Test
    void structuredOutputThroughAdvisorChain() {
        City city =
                client.prompt()
                        .advisors(new SimpleLoggerAdvisor())
                        .user("Name the capital of Italy and its population in millions.")
                        .call()
                        .entity(City.class);
        assertNotNull(city);
        assertTrue(city.city().toLowerCase(Locale.ROOT).contains("rome"), city.toString());
    }

    @Test
    void streamingDeliversContentAndAFinishedResponse() {
        List<String> deltas = new ArrayList<>();
        AtomicReference<ChatResponse> finished = new AtomicReference<>();
        Flux<ChatResponse> flux =
                client
                        .prompt()
                        .user("Count from one to five in words, separated by commas.")
                        .stream()
                        .chatResponse();
        flux.doOnNext(
                        response -> {
                            if (response.getResult() != null) {
                                String delta = response.getResult().getOutput().getText();
                                if (delta != null && !delta.isEmpty()) deltas.add(delta);
                            }
                        })
                .doOnComplete(() -> finished.set(finished.get()))
                .blockLast(Duration.ofMinutes(10));

        assertFalse(deltas.isEmpty(), "no streamed deltas");
        String joined = String.join("", deltas);
        assertTrue(joined.toLowerCase(Locale.ROOT).contains("one"), joined);
        assertTrue(joined.toLowerCase(Locale.ROOT).contains("five"), joined);
    }

    @Test
    void reasoningArrivesSeparatedWhenAsked() {
        ChatResponse response =
                model.call(
                        new Prompt(
                                new UserMessage("What is 17 * 23? Think, then answer."),
                                JinferChatOptions.builder()
                                        .maxTokens(320)
                                        .thinking(true)
                                        .maxReasoningTokens(128)
                                        .temperature(0.0)
                                        .build()));
        String text = response.getResult().getOutput().getText();
        assertNotNull(text);
        assertTrue(text.contains("391"), text);
        // the reply must not carry the family's span or block markers into visible text
        assertFalse(text.contains("<|"), text);
        assertFalse(text.contains("think>"), text);
    }

    @Test
    void samplingOptionsAreHonouredWithoutBreaking() {
        String seededA =
                client.prompt()
                        .user("Name a fruit.")
                        .options(
                                JinferChatOptions.builder()
                                        .temperature(0.7)
                                        .topP(0.9)
                                        .topK(40)
                                        .minP(0.05)
                                        .seed(11L)
                                        .maxTokens(maxTokens()))
                        .call()
                        .content();
        String seededB =
                client.prompt()
                        .user("Name a fruit.")
                        .options(
                                JinferChatOptions.builder()
                                        .temperature(0.7)
                                        .topP(0.9)
                                        .topK(40)
                                        .minP(0.05)
                                        .seed(11L)
                                        .maxTokens(maxTokens()))
                        .call()
                        .content();
        assertNotNull(seededA);
        assertEquals(seededA, seededB, "a fixed seed reproduces the reply");
    }

    @Test
    void functionToolIsExecutedByTheAdvisorChain() {
        AtomicReference<String> seen = new AtomicReference<>();
        var weather = weatherTool(seen);

        String answer =
                client.prompt()
                        .user("What is the weather in Paris? Use the get_weather tool.")
                        .toolCallbacks(weather)
                        .call()
                        .content();
        assertNotNull(answer);
        assertNotNull(seen.get(), "the tool callback was never invoked: " + answer);
        assertTrue(
                seen.get().toLowerCase(Locale.ROOT).contains("paris"),
                "tool called with " + seen.get());
        assertTrue(answer.contains("18"), "the answer uses the tool result: " + answer);
    }

    /** A weather tool that records the city it was asked about and answers "18C and sunny". */
    static FunctionToolCallback<?, ?> weatherTool(AtomicReference<String> seen) {
        return FunctionToolCallback.builder(
                        "get_weather",
                        (Map<String, Object> input) -> {
                            seen.set(String.valueOf(input.get("city")));
                            return "18C and sunny";
                        })
                .description("Get the current weather for a city")
                .inputType(Map.class)
                .inputSchema(
                        "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}")
                .build();
    }

    @Test
    void conversationMemoryCarriesAnEarlierTurn() {
        List<org.springframework.ai.chat.messages.Message> messages = new ArrayList<>();
        messages.add(new UserMessage("My name is Mira and my favourite colour is teal."));
        ChatResponse first = model.call(new Prompt(messages));
        messages.add(first.getResult().getOutput());
        messages.add(new UserMessage("What is 2 + 2?"));
        ChatResponse second = model.call(new Prompt(messages));
        messages.add(second.getResult().getOutput());
        messages.add(new UserMessage("What is my name and my favourite colour?"));

        String recall = model.call(new Prompt(messages)).getResult().getOutput().getText();
        String lower = recall.toLowerCase(Locale.ROOT);
        assertTrue(lower.contains("mira"), recall);
        assertTrue(lower.contains("teal"), recall);
    }

    @Test
    void systemMessageIsHonoured() {
        String reply =
                client.prompt()
                        .system("You are terse. Answer with at most three words.")
                        .user("Describe the ocean.")
                        .call()
                        .content();
        assertNotNull(reply);
        assertTrue(reply.strip().split("\\s+").length <= 8, "reply was not terse: " + reply);
    }

    @Test
    void anAssistantTurnReplaysThroughTheTemplate() {
        List<org.springframework.ai.chat.messages.Message> messages = new ArrayList<>();
        messages.add(new UserMessage("Name one primary color."));
        messages.add(new AssistantMessage("Blue."));
        messages.add(new UserMessage("Name another one."));
        String reply = model.call(new Prompt(messages)).getResult().getOutput().getText();
        assertNotNull(reply);
        assertFalse(reply.isBlank(), "the replayed assistant turn broke the conversation framing");
    }

    // ---- conversation memory through MessageChatMemoryAdvisor -------------------------------

    static ChatMemory memory(int maxMessages) {
        return MessageWindowChatMemory.builder()
                .chatMemoryRepository(new InMemoryChatMemoryRepository())
                .maxMessages(maxMessages)
                .build();
    }

    /** One turn of conversation {@code id}, remembered in {@code memory}. */
    String turn(ChatMemory memory, String id, String user) {
        return client.prompt()
                .advisors(MessageChatMemoryAdvisor.builder(memory).build())
                .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, id))
                .user(user)
                .call()
                .content();
    }

    @Test
    void memoryAdvisorRecallsAnEarlierTurn() {
        ChatMemory memory = memory(20);
        // a neutral fact: MiniCPM5 declines to repeat anything that reads as a credential (a
        // "locker code"), which would test its policy, not the memory
        turn(memory, "a", "Remember this: my boat is called Saltwren.");
        String recall = turn(memory, "a", "What is my boat called? One word.");
        assertTrue(recall.contains("Saltwren"), recall + "\nmemory: " + memory.get("a"));
        assertEquals(4, memory.get("a").size(), "two turns, user and assistant each");
    }

    @Test
    void conversationsAreIsolated() {
        ChatMemory memory = memory(20);
        turn(memory, "alice", "Remember this: my pet's name is Quillon.");
        turn(memory, "bob", "Remember this: my pet's name is Brindle.");
        String alice = turn(memory, "alice", "What is my pet's name? One word.");
        assertTrue(alice.contains("Quillon"), alice);
        assertFalse(alice.contains("Brindle"), "bob's turn leaked into alice's: " + alice);
        assertEquals(4, memory.get("alice").size());
        assertEquals(2, memory.get("bob").size());
    }

    /**
     * Memory stores the reply's CONTENT: reasoning that landed in stored text would be replayed
     * into every later prompt as if the model had said it.
     */
    @Test
    void storedAssistantTurnsCarryNoReasoning() {
        ChatMemory memory = memory(20);
        String reply =
                client.prompt()
                        .advisors(MessageChatMemoryAdvisor.builder(memory).build())
                        .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, "r"))
                        .options(
                                JinferChatOptions.builder()
                                        .thinking(true)
                                        .maxTokens(maxTokens())
                                        .temperature(0.0))
                        .user("What is 17 * 23? Think, then answer.")
                        .call()
                        .content();
        assertTrue(reply.contains("391"), reply);
        Message stored = memory.get("r").get(1);
        assertEquals(MessageType.ASSISTANT, stored.getMessageType());
        assertEquals(reply, stored.getText(), "memory holds exactly the reply's content");
        assertFalse(stored.getText().contains("<|"), stored.getText());
        assertFalse(stored.getText().contains("think>"), stored.getText());
        String next = turn(memory, "r", "Add 9 to that. Answer with the number only.");
        assertTrue(next.contains("400"), "the stored turn replays as a turn: " + next);
    }

    @Test
    void streamedTurnIsStoredOnce() {
        ChatMemory memory = memory(20);
        String streamed =
                String.join(
                        "",
                        client
                                .prompt()
                                .advisors(MessageChatMemoryAdvisor.builder(memory).build())
                                .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, "s"))
                                .user("Name the largest planet in the solar system. One word.")
                                .stream()
                                .content()
                                .collectList()
                                .block(Duration.ofMinutes(10)));
        assertTrue(streamed.toLowerCase(Locale.ROOT).contains("jupiter"), streamed);
        List<Message> stored = memory.get("s");
        assertEquals(2, stored.size(), "one user and one assistant message: " + stored);
        assertEquals(streamed.strip(), stored.get(1).getText().strip());
    }

    @Test
    void toolTurnThroughMemoryReplays() {
        ChatMemory memory = memory(20);
        AtomicReference<String> seen = new AtomicReference<>();
        String first =
                client.prompt()
                        .advisors(MessageChatMemoryAdvisor.builder(memory).build())
                        .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, "t"))
                        .user("What is the weather in Paris? Use the get_weather tool.")
                        .toolCallbacks(weatherTool(seen))
                        .call()
                        .content();
        assertNotNull(seen.get(), "the tool was never invoked: " + first);
        String next =
                turn(
                        memory,
                        "t",
                        "What temperature in Celsius did you just report for Paris? The number"
                                + " only.");
        assertTrue(next.contains("18"), "the tool turn replays from memory: " + next);
    }

    @Test
    void windowEvictsOldestMessages() {
        ChatMemory memory = memory(4);
        turn(memory, "w", "Say the word alpha.");
        turn(memory, "w", "Say the word bravo.");
        turn(memory, "w", "Say the word charlie.");
        List<Message> stored = memory.get("w");
        assertEquals(4, stored.size(), "the window keeps the last four messages");
        assertEquals("Say the word bravo.", stored.get(0).getText(), "the oldest turn is gone");
    }

    // ---- the advisor chain ----------------------------------------------------------------

    /** Records what crosses the chain at its position: the request options and the reply. */
    static final class Recorder implements CallAdvisor, StreamAdvisor {
        final int order;
        final AtomicInteger calls = new AtomicInteger();
        volatile ChatOptions options;
        volatile ChatResponse lastResponse;

        Recorder(int order) {
            this.order = order;
        }

        @Override
        public String getName() {
            return "recorder";
        }

        @Override
        public int getOrder() {
            return order;
        }

        @Override
        public ChatClientResponse adviseCall(ChatClientRequest request, CallAdvisorChain chain) {
            calls.incrementAndGet();
            options = request.prompt().getOptions();
            ChatClientResponse response = chain.nextCall(request);
            lastResponse = response.chatResponse();
            return response;
        }

        @Override
        public Flux<ChatClientResponse> adviseStream(
                ChatClientRequest request, StreamAdvisorChain chain) {
            calls.incrementAndGet();
            options = request.prompt().getOptions();
            return chain.nextStream(request)
                    .doOnNext(
                            r -> {
                                if (r.chatResponse() != null) lastResponse = r.chatResponse();
                            });
        }
    }

    @Test
    void customAdvisorSeesOptionsAndReply() {
        for (boolean stream : new boolean[] {false, true}) {
            Recorder recorder = new Recorder(0);
            var spec =
                    client.prompt()
                            .advisors(recorder)
                            .options(
                                    JinferChatOptions.builder()
                                            .temperature(0.0)
                                            .seed(5L)
                                            .maxTokens(maxTokens()))
                            .user("What is the capital of Spain? One word.");
            String content =
                    stream
                            ? String.join(
                                    "",
                                    spec.stream()
                                            .content()
                                            .collectList()
                                            .block(Duration.ofMinutes(10)))
                            : spec.call().content();
            assertTrue(content.toLowerCase(Locale.ROOT).contains("madrid"), content);
            assertEquals(1, recorder.calls.get(), "the advisor ran once (stream=" + stream + ")");
            assertTrue(
                    recorder.options instanceof JinferChatOptions,
                    "the provider's options type survives the chain: " + recorder.options);
            assertEquals(0.0, recorder.options.getTemperature());
            assertEquals(maxTokens(), recorder.options.getMaxTokens());
            assertNotNull(recorder.lastResponse, "the advisor saw the reply");
            Usage usage = recorder.lastResponse.getMetadata().getUsage();
            assertTrue(usage.getCompletionTokens() > 0, "usage reaches the advisor: " + usage);
        }
    }

    @Test
    void safeGuardAdvisorShortCircuitsBeforeTheModel() {
        Recorder nearModel = new Recorder(Integer.MAX_VALUE - 1000); // runs after the guard
        String reply =
                client.prompt()
                        .advisors(
                                SafeGuardAdvisor.builder()
                                        .sensitiveWords(List.of("zebracorn"))
                                        .failureResponse("blocked")
                                        .order(0)
                                        .build(),
                                nearModel)
                        .user("Tell me about the zebracorn.")
                        .call()
                        .content();
        assertEquals("blocked", reply);
        assertEquals(0, nearModel.calls.get(), "the request never reached the model");
    }
}
