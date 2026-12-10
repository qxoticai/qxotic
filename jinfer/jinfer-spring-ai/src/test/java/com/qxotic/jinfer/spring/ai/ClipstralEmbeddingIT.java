package com.qxotic.jinfer.spring.ai;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.testkit.TestModels;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;
import org.springframework.ai.content.Media;
import org.springframework.ai.document.Document;
import org.springframework.ai.embedding.EmbeddingRequest;
import org.springframework.ai.embedding.TokenCountBatchingStrategy;
import org.springframework.util.MimeType;
import org.springframework.util.MimeTypeUtils;

/**
 * Clipstral (Mistral Multimodal Embed 1B) through Spring AI {@link JinferEmbeddingModel}: text,
 * image, and optional {@code -Djinfer.testVideo} documents, exact usage, the fixed 1024 width, and
 * {@code contextCapacity(-1)} at the model maximum.
 */
@Tag("integration")
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class ClipstralEmbeddingIT {

    static final String REF = "hf.co/QuixoticAI/Clipstral-1B-GGUF/Clipstral-1B-Q8_0.gguf";
    static final String MMPROJ =
            "hf.co/QuixoticAI/Clipstral-1B-GGUF/mmproj-Clipstral-1B-Q8_0.gguf";

    JinferEmbeddingModel model;

    @BeforeEach
    void ensureLoaded() {
        if (model != null) return;
        model =
                JinferEmbeddingModel.builder()
                        .modelPath(TestModels.require(REF))
                        .companionPath("media", TestModels.require(MMPROJ))
                        .contextCapacity(-1) // the model's maximum (8192)
                        .build();
        model.embed("warmup");
    }

    @AfterAll
    void unload() {
        if (model != null) model.close();
    }

    @Test
    void embedsTextUnframed() {
        assertEquals(1024, model.embed("hello world").length);
        assertEquals(1024, model.dimensions());
    }

    @Test
    void textQueryRanksTheImageItDescribes() {
        float[] dice =
                model.embed(
                        mediaDocument(
                                "dice",
                                MimeTypeUtils.IMAGE_PNG,
                                TestModels.fixture("lfm3/images/dice.png").toUri()));
        float[] cat =
                model.embed(
                        mediaDocument(
                                "cat",
                                MimeTypeUtils.IMAGE_PNG,
                                TestModels.fixture("lfm3/images/cat.png").toUri()));
        assertEquals(1024, dice.length);
        assertTrue(
                cosine(model.embed("colorful dice on a table"), dice)
                        > cosine(model.embed("colorful dice on a table"), cat),
                "dice query ranks dice");
        assertTrue(
                cosine(model.embed("a photo of a cat"), cat)
                        > cosine(model.embed("a photo of a cat"), dice),
                "cat query ranks cat");
    }

    @Test
    void embedsVideoMedia() {
        String videoProp = System.getProperty("jinfer.testVideo", "");
        Assumptions.assumeFalse(videoProp.isBlank(), "set -Djinfer.testVideo=<mp4 path>");
        Path clip = Path.of(videoProp);
        Assumptions.assumeTrue(Files.exists(clip), "video fixture missing: " + clip);
        float[] video =
                model.embed(
                        mediaDocument(
                                clip.getFileName().toString(),
                                MimeType.valueOf("video/mp4"),
                                clip.toUri()));
        assertEquals(1024, video.length);
        assertTrue(
                cosine(model.embed("colorful dice"), video)
                        > cosine(model.embed("a photograph of a cat on a sofa"), video),
                "the clip's content outranks an unrelated sentence");
    }

    @Test
    void embedsAMediaDocument() {
        Document doc =
                mediaDocument(
                        "dice",
                        MimeTypeUtils.IMAGE_PNG,
                        TestModels.fixture("lfm3/images/dice.png").toUri());
        assertEquals(1024, model.embed(doc).length);
        assertEquals(
                1024,
                model.embed(List.of(doc), null, new TokenCountBatchingStrategy())
                        .getFirst()
                        .length);
    }

    @Test
    void aFixedWidthModelRefusesADifferentOne() {
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        JinferEmbeddingModel.builder()
                                .modelPath(TestModels.require(REF))
                                .contextCapacity(8192)
                                .dimensions(512)
                                .build());
    }

    @Test
    void usageIsExact() {
        var resp = model.call(new EmbeddingRequest(List.of("hello world"), null));
        assertTrue(resp.getMetadata().getUsage().getPromptTokens() > 0);
        assertEquals(1024, resp.getResults().getFirst().getOutput().length);
    }

    private static Document mediaDocument(String id, MimeType type, URI data) {
        return new Document(id, Media.builder().mimeType(type).data(data).build(), Map.of());
    }

    private static float cosine(float[] a, float[] b) {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        return (float) (dot / Math.sqrt(na * nb));
    }
}
