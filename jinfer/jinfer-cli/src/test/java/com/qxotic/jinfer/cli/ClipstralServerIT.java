package com.qxotic.jinfer.cli;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.json.Json;
import com.qxotic.jinfer.cache.PromptCache.Options;
import com.qxotic.jinfer.chat.LoadedEmbedder;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.server.RetrievalServer;
import com.qxotic.jinfer.server.ServerConfig;
import com.qxotic.jinfer.testkit.TestModels;
import com.qxotic.jota.memory.MemoryAllocators;
import java.lang.foreign.Arena;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Clipstral (Mistral Multimodal Embed 1B) over the OpenAI-compatible {@code /v1/embeddings} route
 * (text, image, and optional {@code -Djinfer.testVideo}), plus {@code contextCapacity = -1}
 * resolving to the model's maximum.
 */
@Tag("integration")
class ClipstralServerIT {

    static final String REF = "hf.co/QuixoticAI/Clipstral-1B-GGUF/Clipstral-1B-Q8_0.gguf";
    static final String MMPROJ =
            "hf.co/QuixoticAI/Clipstral-1B-GGUF/mmproj-Clipstral-1B-Q8_0.gguf";

    @Test
    void embedsTextImageAndVideoOverHttp() throws Exception {
        Path weights = TestModels.require(REF);
        Path cat = TestModels.fixture("lfm3/images/cat.png");
        try (Arena arena = Arena.ofShared();
                RetrievalServer.Running server =
                        RetrievalServer.start(
                                Models.loadEmbedder(
                                        weights,
                                        arena,
                                        Map.of("media", TestModels.require(MMPROJ)),
                                        null),
                                8192,
                                weights.getFileName().toString(),
                                ServerConfig.local(0))) {
            String base = "http://127.0.0.1:" + server.address().getPort();
            HttpClient client = HttpClient.newHttpClient();

            String models = send(client, base, "GET", "/v1/models", null).body();
            assertTrue(models.contains("\"input_modalities\""), models);
            assertTrue(models.contains("image"), models);
            assertTrue(models.contains("video"), models);
            String props = send(client, base, "GET", "/props", null).body();
            assertTrue(props.contains("\"dimension\":1024"), props);
            assertTrue(props.contains("\"task\":\"embedding\""), props);

            String text =
                    send(
                                    client,
                                    base,
                                    "POST",
                                    "/v1/embeddings",
                                    "{\"input\":[\"a photo of a cat\",\"dice on a table\"]}")
                            .body();
            Object parsed = Json.parse(text);
            List<?> data = (List<?>) ((Map<?, ?>) parsed).get("data");
            assertEquals(2, data.size());
            List<?> first = (List<?>) ((Map<?, ?>) data.getFirst()).get("embedding");
            assertEquals(1024, first.size());

            String image =
                    send(
                                    client,
                                    base,
                                    "POST",
                                    "/v1/embeddings",
                                    "{\"input\":[[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,"
                                            + Base64.getEncoder()
                                                    .encodeToString(Files.readAllBytes(cat))
                                            + "\"}}]]}")
                            .body();
            Object imageData = ((List<?>) ((Map<?, ?>) Json.parse(image)).get("data")).getFirst();
            assertEquals(1024, ((List<?>) ((Map<?, ?>) imageData).get("embedding")).size());

            String videoProp = System.getProperty("jinfer.testVideo", "");
            if (!videoProp.isBlank()) {
                Path clip = Path.of(videoProp);
                if (Files.exists(clip)) {
                    String video =
                            send(
                                            client,
                                            base,
                                            "POST",
                                            "/v1/embeddings",
                                            "{\"input\":[[{\"type\":\"video_url\",\"video_url\":{\"url\":\"data:video/mp4;base64,"
                                                    + Base64.getEncoder()
                                                            .encodeToString(
                                                                    Files.readAllBytes(clip))
                                                    + "\"}}]]}")
                                    .body();
                    Object videoData =
                            ((List<?>) ((Map<?, ?>) Json.parse(video)).get("data")).getFirst();
                    assertEquals(1024, ((List<?>) ((Map<?, ?>) videoData).get("embedding")).size());
                }
            }
        }
    }

    @Test
    void minusOneContextCapacityResolvesToARealBound() throws Exception {
        Path weights = TestModels.require(REF);
        try (Arena arena = Arena.ofShared()) {
            LoadedEmbedder<?> loaded = Models.loadEmbedder(weights, arena, Map.of(), null);
            int maximum = loaded.model().configuration().maxContextLength();
            assertEquals(8192, maximum, "the module's documented bound");
            int resolved = Options.contextCapacity(-1, maximum, Options.DEFAULT_CONTEXT_CAPACITY);
            assertEquals(8192, resolved);
            try (var state = loaded.model().newState(resolved, MemoryAllocators.ofArena(arena))) {
                List<float[]> out = new ArrayList<>();
                loaded.embed(state, List.of("a photo of a cat"), 1024, out::add);
                assertEquals(1024, out.getFirst().length);
            }
        }
    }

    private static HttpResponse<String> send(
            HttpClient client, String base, String method, String path, String body)
            throws Exception {
        HttpRequest.Builder b = HttpRequest.newBuilder(URI.create(base + path));
        if ("POST".equals(method)) {
            b.header("content-type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(body));
        } else {
            b.GET();
        }
        HttpResponse<String> response =
                client.send(b.build(), HttpResponse.BodyHandlers.ofString());
        assertEquals(200, response.statusCode(), response.body());
        return response;
    }
}
