package com.qxotic.jinfer.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.cache.PromptCache;
import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.hub.ModelStore;
import com.qxotic.jinfer.server.Server;
import com.qxotic.jinfer.server.ServerConfig;
import com.qxotic.jinfer.testkit.TestModels;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Base64;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Qwen 4 through the shipped entry points: the commands, and the server with the vision tower and
 * the draft block attached. Greedy, and every question has one answer a working model gives.
 */
@Tag("integration")
class Qwen4ExpEndToEndIT {
    private static final String REPO = "hf.co/ggml-org/Qwen4-35B-A3B-GGUF-old/";
    private static final String VISION = REPO + "mmproj-Qwen4-35B-A3B-BF16.gguf";

    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void instructAnswersWithAndWithoutThinkingAndWithSpeculation(String quant, @TempDir Path dir) {
        String model = TestModels.require(REPO + "Qwen4-35B-A3B-" + quant + ".gguf").toString();
        var store = ModelStore.of(dir);
        String question = "What is the capital of France? Answer in one sentence.";

        var direct = new CliFixtures.Capture("");
        assertEquals(
                0,
                Main.run(
                        new String[] {
                            "instruct",
                            "-m",
                            model,
                            "--temp",
                            "0",
                            "-n",
                            "64",
                            "--think",
                            "off",
                            question
                        },
                        direct.io,
                        store),
                direct.err());
        assertTrue(direct.out().contains("Paris"), direct.out());
        assertTrue(!direct.err().contains("[Start thinking]"), direct.err());

        var thinking = new CliFixtures.Capture("");
        assertEquals(
                0,
                Main.run(
                        new String[] {
                            "instruct",
                            "-m",
                            model,
                            "--temp",
                            "0",
                            "-n",
                            "300",
                            "--think",
                            "on",
                            question
                        },
                        thinking.io,
                        store),
                thinking.err());
        assertTrue(thinking.out().contains("Paris"), thinking.out());
        assertTrue(thinking.err().contains("[Start thinking]"), thinking.err());

        var drafted = new CliFixtures.Capture("");
        assertEquals(
                0,
                Main.run(
                        new String[] {
                            "instruct",
                            "-m",
                            model,
                            "--with",
                            "speculation="
                                    + TestModels.require(
                                            REPO + "mtp-Qwen4-35B-A3B-" + quant + ".gguf"),
                            "--speculation-depth",
                            "3",
                            "--temp",
                            "0",
                            "-n",
                            "120",
                            "--think",
                            "off",
                            "Count from 1 to 30, comma separated."
                        },
                        drafted.io,
                        store),
                drafted.err());
        assertTrue(drafted.out().contains("28, 29, 30"), drafted.out());
        assertTrue(drafted.err().contains(" accept: "), drafted.err());
    }

    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void serverChatsCallsToolsAndSeesAnImage(String quant) throws Exception {
        Path cat = Path.of("..", "..", "test-fixtures", "lfm3", "images", "cat.png");
        assertTrue(Files.exists(cat), "make test-fixtures: " + cat.toAbsolutePath());
        try (ChatEngine engine =
                        new ChatEngine(
                                TestModels.require(REPO + "Qwen4-35B-A3B-" + quant + ".gguf"),
                                Map.of(
                                        "media",
                                        TestModels.require(VISION),
                                        "speculation",
                                        TestModels.require(
                                                REPO + "mtp-Qwen4-35B-A3B-" + quant + ".gguf")),
                                PromptCache.Options.DEFAULTS.withContextCapacity(2048));
                Server.Running server = Server.start(engine, ServerConfig.local(0))) {
            String base = "http://127.0.0.1:" + server.address().getPort();
            HttpClient client = HttpClient.newHttpClient();

            String models =
                    client.send(
                                    HttpRequest.newBuilder(URI.create(base + "/v1/models")).build(),
                                    HttpResponse.BodyHandlers.ofString())
                            .body();
            assertTrue(models.contains("\"input_modalities\":[\"text\",\"image\"]"), models);

            String plain =
                    chat(
                            client,
                            base,
                            "{\"messages\":[{\"role\":\"system\",\"content\":\"You are"
                                    + " terse.\"},{\"role\":\"user\",\"content\":\"Name the largest"
                                    + " planet.\"}],\"temperature\":0,\"max_tokens\":60,"
                                    + "\"reasoning_effort\":\"none\"}");
            assertTrue(plain.contains("Jupiter"), plain);
            assertTrue(plain.contains("\"finish_reason\":\"stop\""), plain);

            String stream =
                    chat(
                            client,
                            base,
                            "{\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 3? Reply"
                                    + " with the number only.\"}],\"temperature\":0,"
                                    + "\"max_tokens\":300,\"stream\":true}");
            StringBuilder said = new StringBuilder();
            var delta = java.util.regex.Pattern.compile("\"content\":\"([^\"]*)\"").matcher(stream);
            while (delta.find()) said.append(delta.group(1));
            assertEquals("51", said.toString().strip(), stream);
            assertTrue(stream.contains("data: [DONE]"), stream);

            String tools =
                    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
                            + "\"description\":\"Get the current weather for a city\","
                            + "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":"
                            + "{\"type\":\"string\"}},\"required\":[\"city\"]}}}]";
            String call =
                    chat(
                            client,
                            base,
                            "{\"messages\":[{\"role\":\"user\",\"content\":\"What's the weather in"
                                    + " Lisbon right now?\"}],"
                                    + tools
                                    + ",\"temperature\":0,\"max_tokens\":400}");
            assertTrue(call.contains("\"finish_reason\":\"tool_calls\""), call);
            assertTrue(call.contains("\"name\":\"get_weather\""), call);
            assertTrue(call.contains("Lisbon"), call);

            String forced =
                    chat(
                            client,
                            base,
                            "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi there!\"}],"
                                    + tools
                                    + ",\"tool_choice\":\"required\",\"temperature\":0,"
                                    + "\"max_tokens\":300}");
            assertTrue(forced.contains("\"finish_reason\":\"tool_calls\""), forced);

            String image =
                    chat(
                            client,
                            base,
                            "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
                                + "\"image_url\":{\"url\":\"data:image/png;base64,"
                                    + Base64.getEncoder().encodeToString(Files.readAllBytes(cat))
                                    + "\"}},{\"type\":\"text\",\"text\":\"What animal is in this"
                                    + " picture? Answer in one short sentence.\"}]}],"
                                    + "\"temperature\":0,\"max_tokens\":300}");
            assertTrue(image.toLowerCase().contains("cat"), image);
        }
    }

    private static String chat(HttpClient client, String base, String body) throws Exception {
        HttpResponse<String> response =
                client.send(
                        HttpRequest.newBuilder(URI.create(base + "/v1/chat/completions"))
                                .header("content-type", "application/json")
                                .POST(HttpRequest.BodyPublishers.ofString(body))
                                .build(),
                        HttpResponse.BodyHandlers.ofString());
        assertEquals(200, response.statusCode(), response.body());
        return response.body();
    }
}
