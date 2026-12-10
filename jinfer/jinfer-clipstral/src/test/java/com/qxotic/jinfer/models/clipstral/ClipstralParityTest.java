package com.qxotic.jinfer.models.clipstral;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.chat.LoadedEmbedder;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.codecs.ImageCodec;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jinfer.testkit.TestModels;
import com.qxotic.jota.memory.MemoryView;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Parity with the official model ({@code mistralai/Mistral-Multimodal-Embed-1B}'s own code in
 * float32) against a reference directory ({@code -Djinfer.clipstral.reference}) that {@code
 * scripts/clipstral-reference.py ref} writes, the script's header naming every file: per case the
 * tokens, the resized pixels, the rows after every tower stage, the embedding, and the
 * text-to-media logits of all cases.
 *
 * <p>The model is {@code -Djinfer.clipstral.model}, with {@code -Djinfer.clipstral.mmproj} for a
 * text GGUF whose vision towers are a file of their own (llama.cpp's layout); the default is the
 * Q8_0 text GGUF of {@code QuixoticAI/Clipstral-1B-GGUF} with its mmproj.
 *
 * <p>The reference computes in float32, so the default gates are rounding's: the official code's
 * own float32 run sits up to 1.3e-4 from its float64 run (cat.png after vision layer 17, whose
 * outlier tokens the later layers damp again), and this port sits no further from either. They hold
 * for F32 weights ({@code -Djinfer.clipstral.model}, the script's {@code gguf}), and for a
 * quantized GGUF against a reference over that same file's weights (the script's {@code ref} with
 * the GGUF) once the products run in float ({@code -Djam.native.disabled=true}). The native kernels
 * round a quantized matrix's inputs to 8 bits: for those relax {@code -Djinfer.clipstral.stage}
 * (worst stage error, relative) to 0.5, {@code .cosine} to 0.9995 and {@code .logit} to 0.5.
 */
@Tag("integration")
final class ClipstralParityTest {
    static final String MODEL_REF = "hf.co/QuixoticAI/Clipstral-1B-GGUF/Clipstral-1B-Q8_0.gguf";
    static final String MMPROJ_REF =
            "hf.co/QuixoticAI/Clipstral-1B-GGUF/mmproj-Clipstral-1B-Q8_0.gguf";

    /** AtomicChat's file: both towers in one GGUF, without a tokenizer. */
    static final String ONE_FILE_REF =
            "hf.co/AtomicChat/Mistral-Multimodal-Embed-1B-GGUF/Mistral-Multimodal-Embed-1B-Q8_0.gguf";

    private record Case(String name, String kind, String payload) {}

    private static Path reference;
    private static Arena arena;
    private static LoadedEmbedder<?> loaded;
    private static Clipstral model;
    private static final List<Case> cases = new ArrayList<>();

    @BeforeAll
    static void load() throws IOException {
        String dir = System.getProperty("jinfer.clipstral.reference");
        assumeTrue(dir != null, "no reference: -Djinfer.clipstral.reference");
        reference = Path.of(dir);
        String override = System.getProperty("jinfer.clipstral.model");
        Path path = override != null ? Path.of(override) : TestModels.require(MODEL_REF);
        arena = Arena.ofShared();
        String property = System.getProperty("jinfer.clipstral.mmproj");
        Path mmproj =
                property != null
                        ? Path.of(property)
                        : override == null ? TestModels.require(MMPROJ_REF) : null;
        loaded =
                Models.loadEmbedder(
                        path, arena, mmproj == null ? Map.of() : Map.of("media", mmproj), null);
        model = assertInstanceOf(Clipstral.class, loaded.model());
        for (String line : Files.readAllLines(reference.resolve("cases.tsv"))) {
            String[] cell = line.split("\t", -1);
            if (cell[1].equals("video") && !model.supports(Media.Video.class)) {
                System.out.println(cell[0] + " left out: the mmproj carries no temporal encoder");
                continue;
            }
            cases.add(new Case(cell[0], cell[1], cell[2]));
        }
    }

    @AfterAll
    static void close() {
        if (arena != null) arena.close();
    }

    /** Every case: its tokens or pixels, the rows after each stage of its tower, its vector. */
    @Test
    void everyStageMatchesTheReference() throws IOException {
        double stageGate = gate("stage", "5e-4"), cosineGate = gate("cosine", "0.9999999");
        double worstStage = 0, worstCosine = 1;
        List<String> failures = new ArrayList<>();
        try (Clipstral.State state = model.newState(1024, 512)) {
            for (Case c : cases) {
                Map<String, float[]> expected = stages(reference.resolve(c.name + ".act"));
                Map<String, float[]> actual = new LinkedHashMap<>();
                model.probe(
                        new Clipstral.Probe() {
                            @Override
                            public void accept(
                                    String stage, MemoryView<MemorySegment> rows, int count) {
                                int width = (int) rows.shape().flatAt(1);
                                float[] values = new float[count * width];
                                Views.copyToArray(rows, 0, values, 0, values.length, stage);
                                actual.merge(stage, values, ClipstralParityTest::join);
                            }

                            @Override
                            public void pixels(float[] rgb, int height, int width) {
                                if (c.kind.equals("image"))
                                    assertPixels(c.name, rgb, height, width);
                            }
                        });
                float[] embedding;
                try {
                    embedding = embed(state, input(c));
                } finally {
                    model.probe(null);
                }
                if (c.kind.equals("text"))
                    assertArrayEquals(
                            ints(reference.resolve(c.name + ".ids")),
                            loaded.textTemplate().apply(unescape(c.payload)).toArray(),
                            c.name + " tokens");

                assertEquals(expected.keySet(), actual.keySet(), c.name + " stages");
                double worst = 0;
                String at = "";
                for (var stage : expected.entrySet()) {
                    float[] e = stage.getValue(), a = actual.get(stage.getKey());
                    // the reference norms every row, the port only the one it pools: the last
                    if (stage.getKey().equals("text.norm"))
                        e = Arrays.copyOfRange(e, e.length - a.length, e.length);
                    assertEquals(e.length, a.length, c.name + " " + stage.getKey() + " size");
                    double error = relativeError(e, a);
                    if (Boolean.getBoolean("jinfer.clipstral.verbose"))
                        System.out.printf("  %-24s %.3g%n", stage.getKey(), error);
                    if (error > worst) {
                        worst = error;
                        at = stage.getKey();
                    }
                }
                double cosine = cosine(floats(reference.resolve(c.name + ".emb"), 0), embedding);
                System.out.printf(
                        "%-12s %2d stages, worst %.3g (%s), embedding cosine %.9f%n",
                        c.name, expected.size(), worst, at, cosine);
                if (worst > stageGate) failures.add(c.name + " " + at + " relative error " + worst);
                if (cosine < cosineGate) failures.add(c.name + " embedding cosine " + cosine);
                worstStage = Math.max(worstStage, worst);
                worstCosine = Math.min(worstCosine, cosine);
            }
        }
        System.out.printf(
                "worst stage %.3g, worst embedding cosine %.9f%n", worstStage, worstCosine);
        assertTrue(failures.isEmpty(), String.join("\n", failures));
    }

    /** The official logits of every text against every image and video. */
    @Test
    void logitsMatchTheReference() throws IOException {
        assumeTrue(
                model.supports(Media.Video.class),
                "logits.bin holds the videos too, and this mmproj carries no temporal encoder");
        double gate = gate("logit", "2e-4");
        List<float[]> texts = new ArrayList<>(), media = new ArrayList<>();
        try (Clipstral.State state = model.newState(1024, 512)) {
            for (Case c : cases)
                (c.kind.equals("text") ? texts : media).add(embed(state, input(c)));
        }
        ByteBuffer file =
                ByteBuffer.wrap(Files.readAllBytes(reference.resolve("logits.bin")))
                        .order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(texts.size(), file.getInt(), "texts");
        assertEquals(media.size(), file.getInt(), "media");
        double worst = 0;
        for (float[] text : texts)
            for (float[] medium : media) {
                double dot = 0;
                for (int i = 0; i < text.length; i++) dot += (double) text[i] * medium[i];
                worst = Math.max(worst, Math.abs(model.logitScale() * dot - file.getFloat()));
            }
        System.out.printf(
                "%d x %d logits at scale %.4f: max|diff| %.3g%n",
                texts.size(), media.size(), model.logitScale(), worst);
        assertTrue(worst <= gate, "logit difference " + worst);
    }

    /** Texts packed into one pass, and cut across passes, keep the vectors they have alone. */
    @Test
    void packedTextsMatchTheReference() throws IOException {
        double cosineGate = gate("cosine", "0.9999999");
        List<Case> texts = cases.stream().filter(c -> c.kind.equals("text")).toList();
        List<String> strings = texts.stream().map(c -> unescape(c.payload)).toList();
        for (int capacity : new int[] {4096, 1000}) {
            List<float[]> vectors = new ArrayList<>();
            try (Clipstral.State state = model.newState(capacity, 512)) {
                loaded.embedAll(state, strings, vectors::add);
            }
            double worst = 1;
            for (int i = 0; i < texts.size(); i++)
                worst =
                        Math.min(
                                worst,
                                cosine(
                                        floats(reference.resolve(texts.get(i).name + ".emb"), 0),
                                        vectors.get(i)));
            System.out.printf(
                    "%d texts packed at capacity %d: worst cosine %.9f%n",
                    texts.size(), capacity, worst);
            assertTrue(worst >= cosineGate, "packed at " + capacity + " cosine " + worst);
        }
    }

    /**
     * A text GGUF alone embeds text and refuses media by naming the companion; a file that is not
     * its mmproj is refused at load.
     */
    @Test
    void aTextModelTakesItsTowersOnlyFromItsMmproj() throws IOException {
        String mmproj = System.getProperty("jinfer.clipstral.mmproj");
        assumeTrue(mmproj != null, "the model holds its own towers: -Djinfer.clipstral.mmproj");
        Path text = Path.of(System.getProperty("jinfer.clipstral.model"));
        Media.Image image = new Media.Image(new float[28 * 28 * 3], 28, 28, 3);
        try (Arena own = Arena.ofShared()) {
            Clipstral alone = Clipstral.loadModel(text, own);
            assertTrue(!alone.supports(Media.Image.class) && !alone.supports(Media.Video.class));
            try (Clipstral.State state = alone.newState(64, 64)) {
                assertEquals(1024, embed(alone, state, "a cat").length);
                UnsupportedOperationException refusal =
                        assertThrows(
                                UnsupportedOperationException.class,
                                () -> embed(alone, state, image));
                assertTrue(refusal.getMessage().contains("\"media\""), refusal.getMessage());
            }
            assertTrue(alone.withMedia(Path.of(mmproj), own).supports(Media.Image.class));
            assertThrows(IllegalArgumentException.class, () -> alone.withMedia(text, own));
        }
    }

    /** Tokens staged over several ingests project the vector the text has through embed. */
    @Test
    void aStateOpensAtTheMaximumContextAndNotBeyond() {
        int maximum = model.configuration().maxContextLength(); // what -1 resolves to on every face
        try (Clipstral.State state = model.newState(maximum, 512)) {
            assertEquals(maximum, state.contextCapacity());
        }
        assertThrows(IllegalArgumentException.class, () -> model.newState(maximum + 1, 512));
    }

    @Test
    void stagedTokensProjectTheSameVector() throws IOException {
        Case c = cases.stream().filter(x -> x.name.equals("t-german")).findFirst().orElseThrow();
        int[] ids = ints(reference.resolve(c.name + ".ids"));
        float[][] out = new float[1][];
        try (Clipstral.State state = model.newState(64, 8)) {
            for (int from = 0; from < ids.length; from += 8)
                model.ingest(
                        state,
                        new Batch(
                                new Batch.Input.Tokens(
                                        Arrays.copyOfRange(
                                                ids, from, Math.min(ids.length, from + 8))),
                                Batch.Outputs.ALL));
            model.projectEmbedding(
                    state,
                    view ->
                            out[0] =
                                    Views.toFloatArray(
                                            Views.castToSegmentBacked(view, "embedding"),
                                            "embedding"));
        }
        double cosine = cosine(floats(reference.resolve(c.name + ".emb"), 0), out[0]);
        assertTrue(cosine >= gate("cosine", "0.9999999"), "staged cosine " + cosine);
    }

    private static void assertPixels(String name, float[] rgb, int height, int width) {
        try {
            Path file = reference.resolve(name + ".pix");
            ByteBuffer header =
                    ByteBuffer.wrap(Files.readAllBytes(file), 0, 8).order(ByteOrder.LITTLE_ENDIAN);
            assertEquals(height, header.getInt(), name + " height");
            assertEquals(width, header.getInt(), name + " width");
            float[] planar = floats(file, 8);
            double worst = 0;
            for (int i = 0; i < height * width; i++)
                for (int c = 0; c < 3; c++)
                    worst =
                            Math.max(
                                    worst,
                                    Math.abs(rgb[i * 3 + c] - planar[c * height * width + i]));
            System.out.printf("%-12s %dx%d pixels: max|diff| %.3g%n", name, width, height, worst);
            // normalized pixels span about [-1.8, 2.2]: a few float steps
            assertTrue(worst <= 4e-6, name + " pixel difference " + worst);
        } catch (IOException e) {
            throw new AssertionError(e);
        }
    }

    private static Object input(Case c) throws IOException {
        switch (c.kind) {
            case "text":
                return unescape(c.payload);
            case "image":
                return ImageCodec.load(Path.of(c.payload));
            default:
                List<Media.Video.Frame> frames = new ArrayList<>();
                for (String frame : c.payload.split(","))
                    frames.add(
                            new Media.Video.Frame(
                                    ImageCodec.load(Path.of(frame)),
                                    Duration.ofSeconds(frames.size())));
                return new Media.Video(frames);
        }
    }

    private static float[] embed(Clipstral.State state, Object input) {
        return embed(model, state, input);
    }

    private static float[] embed(Clipstral model, Clipstral.State state, Object input) {
        float[][] out = new float[1][];
        model.embed(
                state,
                List.of(input),
                view ->
                        out[0] =
                                Views.toFloatArray(
                                        Views.castToSegmentBacked(view, "embedding"), "embedding"));
        return out[0];
    }

    /** A {@code .act} file: stage name to its rows, in the order the reference computed them. */
    private static Map<String, float[]> stages(Path file) throws IOException {
        ByteBuffer bytes = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        Map<String, float[]> stages = new LinkedHashMap<>();
        while (bytes.hasRemaining()) {
            byte[] name = new byte[bytes.getInt()];
            bytes.get(name);
            float[] values = new float[bytes.getInt() * bytes.getInt()];
            bytes.asFloatBuffer().get(values);
            bytes.position(bytes.position() + values.length * Float.BYTES);
            stages.merge(
                    new String(name, StandardCharsets.UTF_8), values, ClipstralParityTest::join);
        }
        return stages;
    }

    private static float[] join(float[] a, float[] b) {
        float[] joined = Arrays.copyOf(a, a.length + b.length);
        System.arraycopy(b, 0, joined, a.length, b.length);
        return joined;
    }

    private static String unescape(String escaped) {
        StringBuilder out = new StringBuilder(escaped.length());
        for (int i = 0; i < escaped.length(); i++) {
            char c = escaped.charAt(i);
            if (c != '\\') {
                out.append(c);
                continue;
            }
            char next = escaped.charAt(++i);
            out.append(next == 'n' ? '\n' : next == 'r' ? '\r' : next == 't' ? '\t' : next);
        }
        return out.toString();
    }

    private static double gate(String name, String fallback) {
        return Double.parseDouble(System.getProperty("jinfer.clipstral." + name, fallback));
    }

    private static int[] ints(Path file) throws IOException {
        ByteBuffer bytes = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        int[] values = new int[bytes.remaining() / Integer.BYTES];
        bytes.asIntBuffer().get(values);
        return values;
    }

    private static float[] floats(Path file, int skip) throws IOException {
        ByteBuffer bytes = ByteBuffer.wrap(Files.readAllBytes(file)).order(ByteOrder.LITTLE_ENDIAN);
        bytes.position(skip);
        float[] values = new float[bytes.remaining() / Float.BYTES];
        bytes.asFloatBuffer().get(values);
        return values;
    }

    /** {@code |actual - expected| / |expected|} over a whole stage. */
    private static double relativeError(float[] expected, float[] actual) {
        double difference = 0, norm = 0;
        for (int i = 0; i < expected.length; i++) {
            difference += Math.pow((double) actual[i] - expected[i], 2);
            norm += (double) expected[i] * expected[i];
        }
        return Math.sqrt(difference / norm);
    }

    static double cosine(float[] a, float[] b) {
        double dot = 0, aa = 0, bb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
            aa += (double) a[i] * a[i];
            bb += (double) b[i] * b[i];
        }
        return dot / Math.sqrt(aa * bb);
    }
}
