package com.qxotic.jinfer.models.nanbeige;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.Content;
import com.qxotic.jinfer.chat.Conversation;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.chat.Role;
import com.qxotic.jinfer.chat.Tool;
import com.qxotic.jinfer.jinja.JinjaRenderer;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jinfer.llm.SpecialTokens;
import com.qxotic.jinfer.testkit.TestModels;
import com.qxotic.toknroll.IntSequence;
import com.qxotic.toknroll.Tokenizer;
import java.lang.foreign.Arena;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

@Tag("integration")
final class NanbeigeIntegrationTest {

    static final String MODEL_REF = "Nanbeige/Nanbeige4.3-3B-GGUF:Q4_K_M";

    private static final int IM_START = 166_100;
    private static final int IM_END = 166_101;
    private static final int ENDOFTEXT = 166_102;

    @Test
    void loadsThroughProviderWithCardsSettings() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            LoadedModel<?> loaded = Models.load(model(), arena);
            Nanbeige model = assertInstanceOf(Nanbeige.class, loaded.model());
            assertInstanceOf(NanbeigeChatTemplate.class, loaded.template().orElseThrow());
            assertEquals(0.6f, loaded.samplingDefaults().temperature());
            assertEquals(0.95f, loaded.samplingDefaults().topP());
            assertEquals(20, loaded.samplingDefaults().topK());
            assertEquals(List.of(IM_END, ENDOFTEXT), List.copyOf(loaded.stopTokens()));

            Nanbeige.Configuration config = model.configuration();
            assertEquals(22, config.physicalLayers());
            assertEquals(2, config.numLoops());
            assertEquals(44, config.numberOfLayers());
            assertFalse(config.skipLoopFinalNorm());
            assertEquals(3_072, config.embeddingLength());
            assertEquals(10_752, config.feedForwardLength());
            assertEquals(166_144, config.vocabularySize());
            assertEquals(524_288, config.maxContextLength());
            assertEquals(48, config.numberOfHeads());
            assertEquals(8, config.numberOfKeyValueHeads());
            assertEquals(128, config.headSize());
            assertEquals(6_144, config.queryDim());
            assertEquals(1_024, config.kvDim());
            assertEquals(120_000_000d, config.ropeTheta());
        }
    }

    @Test
    void tokenizerMatchesLlamaCpp() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            Nanbeige model = Nanbeige.loadModel(model(), arena);
            Tokenizer tok = model.tokenizer();

            // Pinned against llama.cpp (llama_tokenize with add_special=false, parse_special=true)
            int[] plain = tok.encodeToArray("The capital of France is");
            assertArrayEquals(new int[] {363, 5463, 290, 7914, 322}, plain);
            assertEquals("The capital of France is", tok.decode(IntSequence.wrap(plain)));

            int[] space = tok.encodeToArray(" hello world");
            assertArrayEquals(new int[] {32349, 1427}, space);
            assertEquals("hello world", tok.decode(IntSequence.wrap(space)));

            int[] cjk = tok.encodeToArray("你好世界！");
            assertArrayEquals(new int[] {52338, 1716, 152956}, cjk);
            assertEquals("你好世界！", tok.decode(IntSequence.wrap(cjk)));
        }
    }

    @Test
    void chatTemplateMatchesGgufJinjaAndLlamaCpp() throws Exception {
        Path path = model();
        try (Arena arena = Arena.ofShared();
                FileChannel fc = FileChannel.open(path)) {
            GGUF gguf = ModelLoader.readGguf(fc, path.toString());
            Nanbeige model = Nanbeige.loadModel(path, gguf, arena, null);
            Tokenizer tok = model.tokenizer();
            String jinja = gguf.getString("tokenizer.chat_template");
            NanbeigeChatTemplate template = new NanbeigeChatTemplate(tok, true);

            // Compare against llama.cpp's pinned tokens for the thinking-on 9.11 vs 9.8 prompt
            List<Message> thinkOn = List.of(Message.user("Which number is bigger, 9.11 or 9.8?"));
            int[] encodedThinkOn = encode(template, new Conversation(thinkOn, List.of(), true));
            assertArrayEquals(
                    new int[] {
                        166100, 8481, 13, 18215, 19433, 154675, 152372, 21863, 152672, 57437,
                        162001, 46372, 152590, 5004, 15825, 152435, 3237, 3942, 152389, 166101, 13,
                        166100, 2714, 13, 21301, 1053, 322, 12259, 152363, 152343, 152398, 152361,
                        152367, 152367, 404, 152343, 152398, 152361, 152411, 152470, 166101, 13,
                        166100, 66354, 13, 166103, 13
                    },
                    encodedThinkOn);

            List<Message> thinkOff = List.of(Message.user("Name the three primary colors."));
            int[] encodedThinkOff = encode(template, new Conversation(thinkOff, List.of(), false));
            assertArrayEquals(
                    new int[] {
                        166100, 8481, 13, 18215, 19433, 154675, 152372, 21863, 152672, 57437,
                        162001, 46372, 152590, 5004, 15825, 152435, 3237, 3942, 152389, 166101, 13,
                        166100, 2714, 13, 1651, 269, 1358, 3737, 10434, 152361, 166101, 13, 166100,
                        66354, 13, 166103, 13, 13, 166104, 13, 13
                    },
                    encodedThinkOff);

            // Compare against GGUF's embedded Jinja template across cases
            Tool weather = weatherTool();
            List<Message> multiTurn =
                    List.of(
                            Message.system("Be brief."),
                            Message.user("2+2?"),
                            new Message(
                                    Role.ASSISTANT,
                                    List.of(
                                            new Content.Reasoning("add two and two"),
                                            new Content.Text("4"))),
                            Message.user("And 3+3?"));
            List<Message> toolRound =
                    List.of(
                            Message.user("What is the weather in Paris right now?"),
                            new Message(
                                    Role.ASSISTANT,
                                    List.of(
                                            new Content.Reasoning("Check Paris weather."),
                                            new Content.ToolCall(
                                                    "c1", "get_weather", Map.of("city", "Paris")))),
                            new Message(Role.TOOL, List.of(new Content.ToolResult("c1", "18C"))));

            for (boolean thinking : new boolean[] {true, false}) {
                assertArrayEquals(
                        renderJinja(tok, jinja, thinkOn, List.of(), thinking),
                        encode(template, new Conversation(thinkOn, List.of(), thinking)));
                assertArrayEquals(
                        renderJinja(tok, jinja, multiTurn, List.of(), thinking),
                        encode(template, new Conversation(multiTurn, List.of(), thinking)));
                assertArrayEquals(
                        renderJinja(tok, jinja, toolRound, List.of(weather), thinking),
                        encode(template, new Conversation(toolRound, List.of(weather), thinking)));
            }
        }
    }

    @Test
    void batchedAndIncrementalAgreeAndResetReplays() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            Nanbeige model = Nanbeige.loadModel(model(), arena);
            int[] tokens = model.tokenizer().encodeToArray("The capital of France is");

            float[] batched;
            try (Nanbeige.State state = model.newState(64, tokens.length)) {
                model.ingest(state, Batch.prefill(tokens));
                batched = logits(model, state);
            }

            try (Nanbeige.State state = model.newState(64, 1)) {
                for (int token : tokens) model.ingest(state, Batch.step(token));
                float[] incremental = logits(model, state);
                double cosine = cosineSimilarity(batched, incremental);
                assertEquals(argmax(batched), argmax(incremental));
                assertTrue(cosine > 0.9999, "cosine " + cosine);

                state.reset();
                for (int token : tokens) model.ingest(state, Batch.step(token));
                float[] replayed = logits(model, state);
                assertEquals(argmax(incremental), argmax(replayed));
                // JIT warm-up FMA rounding differs slightly across 44 layers on cold vs warm replay
                assertArrayEquals(incremental, replayed, 1e-2f);
            }
        }
    }

    @Test
    void promptCacheRestoresAllLoopedLayers() throws Exception {
        Path path = model();
        try (Arena arena = Arena.ofShared()) {
            Nanbeige model = Nanbeige.loadModel(path, arena);
            int[] tokens =
                    model.tokenizer()
                            .encodeToArray(
                                    "The quick brown fox jumps over the lazy dog near the river");
            List<Batch> prompt =
                    List.of(
                            Batch.prefill(Arrays.copyOfRange(tokens, 0, tokens.length - 1)),
                            Batch.step(tokens[tokens.length - 1]));
            PromptCache.Options options =
                    PromptCache.Options.DEFAULTS
                            .withRetainedSessions(0)
                            .withContextCapacity(128)
                            .withBlockBudget(64L << 20);
            try (PromptCache<Nanbeige.State> cache =
                    PromptCache.of(model, Models.modelSeed(path), options)) {
                float[] fresh =
                        cache.serve(
                                prompt,
                                (state, serving) -> {
                                    assertEquals(PromptCache.Tier.FRESH, serving.tier());
                                    return logits(model, state);
                                });
                float[] restored =
                        cache.serve(
                                prompt,
                                (state, serving) -> {
                                    assertEquals(PromptCache.Tier.BLOCKS, serving.tier());
                                    assertEquals(tokens.length - 1, serving.restored());
                                    return logits(model, state);
                                });
                assertArrayEquals(fresh, restored, 1e-4f);
            }
        }
    }

    @Test
    void greedyGenerationMatchesLlamaCpp() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            LoadedModel<?> loaded = Models.load(model(), arena);
            Nanbeige model = assertInstanceOf(Nanbeige.class, loaded.model());
            NanbeigeChatTemplate template =
                    assertInstanceOf(NanbeigeChatTemplate.class, loaded.template().orElseThrow());

            // Exact llama.cpp Q4_K_M greedy prefix (step 8 has a ~0.05 logit tie between
            // 20083 "between" and llama.cpp's 152382 ":")
            int[] expectedThinkOnPrefix = {2359, 825, 3324, 2921, 152361, 14650, 341, 13700};
            int[] actualThinkOn =
                    greedyTokens(
                            model,
                            encode(
                                    template,
                                    new Conversation(
                                            List.of(
                                                    Message.user(
                                                            "Which number is bigger, 9.11 or"
                                                                    + " 9.8?")),
                                            List.of(),
                                            true)),
                            expectedThinkOnPrefix.length);
            assertArrayEquals(expectedThinkOnPrefix, actualThinkOn);

            // Step-0 argmax matches llama.cpp on non-thinking and tool prompts
            int[] thinkOffFirst =
                    greedyTokens(
                            model,
                            encode(
                                    template,
                                    new Conversation(
                                            List.of(Message.user("Name the three primary colors.")),
                                            List.of(),
                                            false)),
                            1);
            assertArrayEquals(new int[] {764}, thinkOffFirst);

            // End-to-end XML tool call via ChatEngine (greedy)
            try (ChatEngine engine =
                    new ChatEngine(
                            loaded,
                            "nanbeige",
                            PromptCache.Options.DEFAULTS.withContextCapacity(512))) {
                Message toolReply =
                        engine.complete(
                                        ChatEngine.Request.builder(
                                                        List.of(
                                                                Message.user(
                                                                        "What is the weather in"
                                                                                + " Paris right"
                                                                                + " now?")),
                                                        Sampling.GREEDY)
                                                .tools(List.of(weatherTool()))
                                                .thinking(true)
                                                .maxOutputTokens(128)
                                                .build())
                                .reply();
                List<Content.ToolCall> calls =
                        toolReply.content().stream()
                                .filter(Content.ToolCall.class::isInstance)
                                .map(Content.ToolCall.class::cast)
                                .toList();
                assertEquals(1, calls.size(), "reply=" + toolReply);
                assertEquals("get_weather", calls.getFirst().name());
                assertEquals("Paris", calls.getFirst().arguments().get("city"));
            }
        }
    }

    private static int[] greedyTokens(Nanbeige model, int[] prompt, int steps) {
        int[] out = new int[steps];
        try (Nanbeige.State state = model.newState(prompt.length + steps + 8, prompt.length)) {
            model.ingest(state, Batch.prefill(prompt));
            for (int i = 0; i < steps; i++) {
                int next = argmax(logits(model, state));
                out[i] = next;
                if (i + 1 < steps) model.ingest(state, Batch.step(next));
            }
        }
        return out;
    }

    private static Tool weatherTool() {
        Map<String, Object> cityProp = new LinkedHashMap<>();
        cityProp.put("type", "string");
        Map<String, Object> props = new LinkedHashMap<>();
        props.put("city", cityProp);
        Map<String, Object> params = new LinkedHashMap<>();
        params.put("type", "object");
        params.put("properties", props);
        params.put("required", List.of("city"));
        Map<String, Object> fn = new LinkedHashMap<>();
        fn.put("name", "get_weather");
        fn.put("description", "Get the current weather for a city");
        fn.put("parameters", params);
        Map<String, Object> def = new LinkedHashMap<>();
        def.put("type", "function");
        def.put("function", fn);
        return new Tool("get_weather", def);
    }

    private static Path model() {
        return TestModels.require(MODEL_REF);
    }

    private static int[] encode(NanbeigeChatTemplate template, Conversation conversation) {
        List<Batch> batches = new ArrayList<>();
        template.encode(conversation, 512, batches::add);
        return Batch.tokenIds(batches);
    }

    private static int[] renderJinja(
            Tokenizer tok,
            String jinja,
            List<Message> messages,
            List<Tool> tools,
            boolean thinking) {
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
        String rendered =
                JinjaRenderer.template(jinja)
                        .render(
                                Map.of(
                                        "messages",
                                        mapped,
                                        "tools",
                                        tools.stream().map(Tool::definition).toList(),
                                        "add_generation_prompt",
                                        true,
                                        "enable_thinking",
                                        thinking));
        return SpecialTokens.encode(tok, rendered).toArray();
    }

    private static float[] logits(Nanbeige model, Nanbeige.State state) {
        return Views.toFloatArray(
                Views.castToSegmentBacked(model.logits(state), "logits"), "logits");
    }

    private static int argmax(float[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
        return best;
    }

    private static double cosineSimilarity(float[] left, float[] right) {
        double dot = 0, leftSquareSum = 0, rightSquareSum = 0;
        for (int i = 0; i < left.length; i++) {
            dot += (double) left[i] * right[i];
            leftSquareSum += (double) left[i] * left[i];
            rightSquareSum += (double) right[i] * right[i];
        }
        return dot / Math.sqrt(leftSquareSum * rightSquareSum);
    }
}
