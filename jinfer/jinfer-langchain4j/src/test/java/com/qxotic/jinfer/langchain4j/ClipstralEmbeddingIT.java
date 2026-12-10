package com.qxotic.jinfer.langchain4j;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.testkit.TestModels;
import dev.langchain4j.data.message.Content;
import dev.langchain4j.data.message.ContentType;
import dev.langchain4j.data.message.ImageContent;
import dev.langchain4j.data.message.TextContent;
import dev.langchain4j.data.message.VideoContent;
import dev.langchain4j.model.embedding.request.EmbeddingInput;
import dev.langchain4j.model.embedding.request.EmbeddingInputType;
import dev.langchain4j.model.embedding.request.EmbeddingRequest;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestInstance;

/**
 * Clipstral (Mistral Multimodal Embed 1B) through {@link JinferEmbeddingModel}: declared media
 * kinds, the 1024-wide shared space, cross-modal ranking (rank, never threshold across the modality
 * gap), optional video inputs via {@code -Djinfer.testVideo}, the packing law, and {@code
 * contextCapacity(-1)} resolved to the model maximum.
 */
@Tag("integration")
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class ClipstralEmbeddingIT {

    static final String REF = "hf.co/QuixoticAI/Clipstral-1B-GGUF/Clipstral-1B-Q8_0.gguf";
    static final String MMPROJ =
            "hf.co/QuixoticAI/Clipstral-1B-GGUF/mmproj-Clipstral-1B-Q8_0.gguf";

    JinferEmbeddingModel model;
    URI cat, dice, clip;

    @BeforeEach
    void ensureLoaded() throws Exception {
        if (model != null) return;
        Path weights = TestModels.require(REF);
        cat = ClipstralEmbeddingIT.class.getResource("/kit-images/cat.png").toURI();
        dice = ClipstralEmbeddingIT.class.getResource("/kit-images/dice.png").toURI();
        String videoProp = System.getProperty("jinfer.testVideo", "");
        if (!videoProp.isBlank()) {
            Path candidate = Path.of(videoProp);
            if (Files.exists(candidate)) clip = candidate.toUri();
        }
        model =
                JinferEmbeddingModel.builder()
                        .modelPath(weights)
                        .companionPath("media", TestModels.require(MMPROJ))
                        .contextCapacity(-1) // the model's maximum: an 8192-token bound
                        .build();
        model.embed("warmup");
    }

    @AfterAll
    void close() {
        if (model != null) model.close();
    }

    @Test
    void declaresTheMediaItReads() {
        assertEquals(
                Set.of(ContentType.TEXT, ContentType.IMAGE, ContentType.VIDEO),
                model.supportedContentTypes());
    }

    @Test
    void contextCapacityMinusOneResolvesWithoutOom() {
        assertEquals(1024, model.embed("hello world").content().dimension());
    }

    @Test
    void dimensionIsTheSharedSpaceWidth() {
        assertEquals(1024, model.dimension());
        assertEquals(1024, model.embed("hello world").content().vector().length);
    }

    @Test
    void imageAndTextShareOneRanking() {
        float[] catImage = vector(ImageContent.from(cat));
        float[] diceImage = vector(ImageContent.from(dice));
        assertEquals(1.0, cosine(catImage, vector(ImageContent.from(cat))), 1e-4, "self");
        assertTrue(cosine(catImage, diceImage) < 0.999, "distinct images must differ");
        // the modality gap: text-image cosines are small in absolute terms, so rank instead
        float catOnCat = cosine(vector(TextContent.from("a photo of a cat")), catImage);
        float catOnDice = cosine(vector(TextContent.from("a photo of a cat")), diceImage);
        assertTrue(catOnCat > catOnDice, "cat query: cat " + catOnCat + " vs dice " + catOnDice);
        float diceOnDice = cosine(vector(TextContent.from("dice on a table")), diceImage);
        float diceOnCat = cosine(vector(TextContent.from("dice on a table")), catImage);
        assertTrue(
                diceOnDice > diceOnCat, "dice query: dice " + diceOnDice + " vs cat " + diceOnCat);
    }

    @Test
    void videoEmbedsAndRanks() {
        Assumptions.assumeTrue(clip != null, "set -Djinfer.testVideo=<mp4 path>");
        float[] video = vector(VideoContent.from(clip));
        assertEquals(1024, video.length);
        assertEquals(1.0, cosine(video, vector(VideoContent.from(clip))), 1e-4, "self");
        float diceText = cosine(vector(TextContent.from("colorful dice")), video);
        float genericText = cosine(vector(TextContent.from("a short animated clip")), video);
        assertTrue(diceText > genericText, "dice " + diceText + " vs generic " + genericText);
        assertTrue(
                cosine(vector(ImageContent.from(dice)), video)
                        > cosine(vector(ImageContent.from(cat)), video),
                "the clip's dice frames must sit nearer the dice photo than the cat photo");
    }

    @Test
    void aBatchEqualsItsInputsOneByOne() {
        List<EmbeddingInput> inputs =
                List.of(
                        EmbeddingInput.from("packed one"),
                        EmbeddingInput.from("packed two"),
                        EmbeddingInput.from(TextContent.from("packed three")),
                        EmbeddingInput.from(ImageContent.from(cat)));
        var batch =
                model.embed(
                        EmbeddingRequest.builder()
                                .inputs(inputs)
                                .inputType(EmbeddingInputType.DOCUMENT)
                                .build());
        assertEquals(inputs.size(), batch.embeddings().size());
        for (int i = 0; i < inputs.size(); i++) {
            var alone =
                    model.embed(
                            EmbeddingRequest.builder()
                                    .input(inputs.get(i))
                                    .inputType(EmbeddingInputType.DOCUMENT)
                                    .build());
            assertTrue(
                    cosine(
                                    batch.embeddings().get(i).vector(),
                                    alone.embeddings().getFirst().vector())
                            > 0.99999,
                    "packed input " + i);
        }
    }

    @Test
    void twoModalitiesInOneInputAreRefused() {
        var thrown =
                assertThrows(
                        RuntimeException.class,
                        () ->
                                model.embed(
                                        EmbeddingRequest.builder()
                                                .input(
                                                        EmbeddingInput.from(
                                                                TextContent.from("a cat"),
                                                                ImageContent.from(cat)))
                                                .build()));
        assertTrue(
                thrown.getMessage().contains("one text, image or video"),
                "message: " + thrown.getMessage());
    }

    private float[] vector(Content content) {
        return model.embed(EmbeddingRequest.builder().input(content).build())
                .embeddings()
                .getFirst()
                .vector();
    }

    private float[] vector(TextContent text) {
        return model.embed(text.text()).content().vector();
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
