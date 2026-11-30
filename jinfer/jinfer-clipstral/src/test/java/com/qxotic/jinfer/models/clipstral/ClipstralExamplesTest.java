package com.qxotic.jinfer.models.clipstral;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.chat.LoadedEmbedder;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.codecs.ImageCodec;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.testkit.TestModels;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** The README's examples, on the published Q8_0 GGUF and real media. */
@Tag("integration")
final class ClipstralExamplesTest {
    private static Arena weights;
    private static LoadedEmbedder<?> embedder;
    private static ContextState state;
    private static Media.Image cat, dice;
    private static Media.Video clip;

    @BeforeAll
    static void load() throws IOException {
        Path model = TestModels.require(ClipstralParityTest.MODEL_REF);
        weights = Arena.ofShared();
        embedder = Models.loadEmbedder(model, weights);
        state = embedder.model().newState(4096);
        cat = ImageCodec.load(TestModels.fixture("lfm3/images/cat.png"));
        dice = ImageCodec.load(TestModels.fixture("lfm3/images/dice.png"));
        List<Media.Video.Frame> frames = new ArrayList<>();
        try (var files = Files.list(TestModels.fixture("lfm3/video"))) {
            for (Path frame : files.sorted().toList())
                frames.add(
                        new Media.Video.Frame(
                                ImageCodec.load(frame), Duration.ofSeconds(frames.size())));
        }
        clip = new Media.Video(frames); // a cat, then dice
    }

    @AfterAll
    static void close() {
        if (state != null) state.close();
        if (weights != null) weights.close();
    }

    /** One vector for one input: a String, an image or a video. */
    private static float[] embed(Object input) {
        float[][] v = new float[1][];
        embedder.embed(state, List.of(input), embedder.dimension(), x -> v[0] = x);
        return v[0];
    }

    private static float score(float[] a, float[] b) { // vectors are L2-normalized: dot = cosine
        float s = 0;
        for (int i = 0; i < a.length; i++) s += a[i] * b[i];
        return s;
    }

    @Test
    void aTextFindsItsImageAndItsVideo() {
        float[] photoOfCat = embed(cat), photoOfDice = embed(dice), video = embed(clip);

        // the clip shows a cat, then dice: either text finds it ahead of the other's photo
        float[] q = embed("colorful dice on a table");
        assertTrue(score(q, photoOfDice) > score(q, photoOfCat) + 0.1);
        assertTrue(score(q, video) > score(q, photoOfCat) + 0.1);

        q = embed("a photo of a cat sitting on a sofa");
        assertTrue(score(q, photoOfCat) > score(q, photoOfDice) + 0.1);
        assertTrue(score(q, video) > score(q, photoOfDice) + 0.1);
    }

    @Test
    void anImageIsClassifiedByLabelsWrittenAsText() {
        List<float[]> labels = List.of(embed("a photo of a cat"), embed("a photo of dice"));
        float[] x = embed(dice);
        assertTrue(score(x, labels.get(1)) > score(x, labels.get(0)) + 0.1);

        // the official logits: cosines at the model's trained temperature, ready for a softmax
        float scale = ((Clipstral) embedder.model()).logitScale();
        double cats = Math.exp(scale * score(x, labels.get(0)));
        double dices = Math.exp(scale * score(x, labels.get(1)));
        assertTrue(dices / (cats + dices) > 0.99);
    }

    @Test
    void textsMatchAcrossLanguages() {
        List<float[]> vectors = new ArrayList<>();
        embedder.embedAll(
                state,
                List.of("a blue gift box", "синяя подарочная коробка", "the stock market fell"),
                vectors::add);
        assertTrue(
                score(vectors.get(0), vectors.get(1))
                        > score(vectors.get(0), vectors.get(2)) + 0.3);
    }

    @Test
    void anInputIsOneTextImageOrVideo() {
        var mixed = List.of("a photo of ", cat);
        IllegalArgumentException refusal =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> embedder.embed(state, mixed, embedder.dimension(), x -> {}));
        assertTrue(refusal.getMessage().contains("one text, image or video"), refusal.getMessage());
        assertEquals(1024, embedder.dimension());
    }

    /** The GGUF carries no tokenizer: without the repository's file beside it, the load says so. */
    @Test
    void aGgufWithoutItsTokenizerFileIsRefusedByName(@TempDir Path directory) throws IOException {
        Path model = TestModels.require(ClipstralParityTest.MODEL_REF);
        try (Arena arena = Arena.ofShared();
                FileChannel channel = FileChannel.open(model, StandardOpenOption.READ)) {
            GGUF gguf = ModelLoader.readGguf(channel, model.toString());
            Path alone = directory.resolve("model.gguf");
            IllegalArgumentException refusal =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> Clipstral.loadModel(channel, gguf, alone, arena, null));
            assertTrue(refusal.getMessage().contains("tokenizer.json"), refusal.getMessage());
        }
    }
}
