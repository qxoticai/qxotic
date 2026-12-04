package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.codecs.ImageCodec;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.media.MediaProjector;
import com.qxotic.jinfer.testkit.TestModels;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * The vision tower of {@code mmproj-Qwen4-35B-A3B-BF16.gguf} against llama.cpp's mtmd (the oracle's
 * {@code media} mode): projected rows and M-RoPE positions the language model reads.
 */
@Tag("integration")
final class Qwen4ExpVisionParityTest {

    static final String MMPROJ = Qwen4ExpTextParityTest.REPO + "/mmproj-Qwen4-35B-A3B-BF16.gguf";

    @ParameterizedTest
    @ValueSource(strings = {"cat", "small", "wide"})
    void theProjectedRowsMatchLlamaCpp(String name) throws Exception {
        Path dir = Oracle.dir("media-" + name);
        Media.Image image = ImageCodec.load(TestModels.fixture("lfm3/images/" + name + ".png"));
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model =
                    Qwen4Exp.loadModel(
                                    TestModels.require(Qwen4ExpTextParityTest.model("Q4_K_M")),
                                    arena)
                            .withMedia(TestModels.require(MMPROJ), arena);
            MediaProjector<Media.Image> vision = model.projector(Media.Image.class).orElseThrow();
            int dim = model.configuration().embeddingLength();

            Oracle.Tensor pixels = Oracle.tensor(dir, "inp_raw");
            int width = Math.toIntExact(pixels.ne()[0]), height = Math.toIntExact(pixels.ne()[1]);

            float[] expected = Oracle.floats(dir.resolve("embd.f32"));
            int rows = expected.length / dim;
            assertEquals(rows, vision.positions(image), "rows");
            assertEquals((width / 32) * (height / 32), rows);
            // on its own activations: ggml rounds every matmul's input to the BF16 weights'
            // type, the port keeps it F32, and 27 blocks compound that (measured worst: 1.1e-2,
            // a row's cosine 0.9976 on `cat`)
            Oracle.Score free = Oracle.score(expected, project(vision, image, rows, dim), dim);
            System.out.printf("%s %dx%d, %d rows: %s%n", name, width, height, rows, free);
            assertTrue(free.maxRel() < 3e-2 && free.minCos() > 0.995, "rows: " + free);

            // llama.cpp's M-RoPE positions of an image (mtmd.cpp): t fixed, row and column
            Batch.Positions positions = vision.decoderPositions(image);
            assertEquals(3, positions.dimensions());
            assertEquals(Math.max(width, height) / 32, positions.advance());
            int last = rows - 1;
            assertEquals(0, positions.value(last, 0));
            assertEquals(height / 32 - 1, positions.value(last, 1));
            assertEquals(width / 32 - 1, positions.value(last, 2));
        }
    }

    private static float[] project(
            MediaProjector<Media.Image> vision, Media.Image image, int rows, int dim) {
        float[] got = new float[rows * dim];
        int[] at = {0};
        List<Integer> chunks = new ArrayList<>();
        vision.project(
                image,
                64,
                view -> {
                    int count = Math.toIntExact(view.shape().flatAt(0));
                    chunks.add(count);
                    System.arraycopy(
                            Oracle.rows(Views.castToSegmentBacked(view, "rows"), count, dim),
                            0,
                            got,
                            at[0] * dim,
                            count * dim);
                    at[0] += count;
                });
        assertEquals(rows, at[0], "projected rows in chunks " + chunks);
        return got;
    }

    @Test
    void aMismatchedOrForeignSidecarIsRefused() throws Exception {
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model =
                    Qwen4Exp.loadModel(
                            TestModels.require(Qwen4ExpTextParityTest.model("Q4_K_M")), arena);
            assertTrue(model.projector(Media.Image.class).isEmpty(), "no tower without a mmproj");
            // the draft sidecar is not a mmproj
            IllegalArgumentException foreign =
                    assertThrows(
                            IllegalArgumentException.class,
                            () ->
                                    model.withMedia(
                                            TestModels.require(
                                                    Qwen4ExpMtpParityTest.sidecar("Q4_K_M")),
                                            arena));
            assertTrue(foreign.getMessage().contains("projector width"), foreign.getMessage());
            // and the mmproj is not a draft sidecar
            IllegalArgumentException notDraft =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> model.withSpeculation(TestModels.require(MMPROJ), arena));
            assertTrue(notDraft.getMessage().contains("draft sidecar"), notDraft.getMessage());
        }
    }
}
