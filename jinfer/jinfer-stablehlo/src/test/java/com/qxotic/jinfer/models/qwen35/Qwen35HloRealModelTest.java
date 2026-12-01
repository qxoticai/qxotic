package com.qxotic.jinfer.models.qwen35;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.stablehlo.models.qwen35.PrismRotation;
import com.qxotic.jinfer.stablehlo.models.qwen35.Qwen35HloExporter;
import com.qxotic.jinfer.stablehlo.nn.Quant;
import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.runtime.GgufWeights;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jinfer.stablehlo.runtime.IreeHloRunner;
import com.qxotic.jinfer.stablehlo.runtime.XlaHloRunner;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.jota.runtime.iree.IreeConfig;
import com.qxotic.jota.runtime.xla.XlaConfig;
import com.qxotic.jota.runtime.xla.XlaPlugin;
import com.qxotic.jota.stablehlo.type.FloatType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

/**
 * Plan §5.5, opt-in: a real Qwen3.5 GGUF ({@code JINFER_QWEN35_GGUF} or {@code
 * -Djinfer.qwen35.gguf}) exported, weights dequantized to f32, run on XLA ({@code
 * JINFER_HLO_BACKEND=xla}, default, needs {@code jota.xla.plugin}) or IREE ({@code iree}), against
 * the Java model on a prompt plus a greedy continuation. Both sides read the Java model's tokens
 * (teacher forcing), so one disagreement does not cascade: the test reports the top-1 agreement and
 * the logit differences at every step.
 */
class Qwen35HloRealModelTest {

    private static final int CONTEXT = 128;
    private static final int STEPS = 24;

    private static String setting(String property, String env) {
        String v = System.getProperty(property);
        return v != null && !v.isBlank() ? v : System.getenv(env);
    }

    @Test
    void greedyDecodeAgreesWithTheJavaModel() throws Exception {
        String gguf = setting("jinfer.qwen35.gguf", "JINFER_QWEN35_GGUF");
        assumeTrue(gguf != null && Files.isRegularFile(Path.of(gguf)), "no Qwen3.5 GGUF given");
        String backend = setting("jinfer.hlo.backend", "JINFER_HLO_BACKEND");
        backend = backend == null ? "xla" : backend;
        // f32 / bf16: dequantized on the host; raw: GGUF blocks dequantized in the program
        String mode = setting("jinfer.hlo.weights", "JINFER_HLO_WEIGHTS");
        mode = mode == null ? "f32" : mode;

        Path path = Path.of(gguf);
        try (Arena arena = Arena.ofShared();
                FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            GGUF meta = ModelLoader.readGguf(channel, path.toString());
            Qwen35 model = Qwen35.loadModel(channel, meta, arena);
            Map<String, MemoryView<MemorySegment>> tensors =
                    ModelLoader.loadTensors(channel, meta, arena);
            Qwen35.Configuration c = model.configuration();
            // Prism (Hadamard-folded) checkpoints: the rotation goes into the program
            PrismRotation rotation = PrismRotation.read(meta, c, tensors.keySet());
            System.out.println("qwen35 real model: " + path.getFileName() + " " + c);

            long t0 = System.nanoTime();
            Qwen35HloExporter.Options options =
                    new Qwen35HloExporter.Options(CONTEXT, 1, 16).withRotation(rotation);
            switch (mode) {
                case "f32" -> {}
                case "bf16" -> options = options.withWeightType(FloatType.BF16);
                case "raw" ->
                        options =
                                options.withFormats(
                                        GgufWeights.formats(
                                                tensors,
                                                GgufWeights.TIED_OUTPUT,
                                                EnumSet.of(
                                                        Quant.Format.Q8_0,
                                                        Quant.Format.Q4_K,
                                                        Quant.Format.Q5_K,
                                                        Quant.Format.Q6_K)));
                default -> throw new IllegalArgumentException("weights " + mode);
            }
            ExportedModel exported = Qwen35HloExporter.export(c, options);
            long t1 = System.nanoTime();
            HloRunner runner = open(backend, exported);
            long t2 = System.nanoTime();
            runner.bindWeights(GgufWeights.of(tensors, GgufWeights.TIED_OUTPUT));
            long t3 = System.nanoTime();
            System.out.printf(
                    "qwen35 real model, %s, %s weights: export %.1f s, compile %.1f s, weights"
                            + " %.1f s%n",
                    backend, mode, (t1 - t0) / 1e9, (t2 - t1) / 1e9, (t3 - t2) / 1e9);

            try (runner) {
                Qwen35.State state = model.newState(CONTEXT, 16);
                int[] prompt = model.tokenizer().encodeToArray("The three primary colors are red,");
                List<Integer> generated = new ArrayList<>();
                int agree = 0;
                double maxDiff = 0;
                int[] next = prompt;
                long hloNanos = 0, javaNanos = 0;
                for (int step = 0; step <= STEPS; step++) {
                    long j = System.nanoTime();
                    model.ingest(
                            state, next.length == 1 ? Batch.step(next[0]) : Batch.prefill(next));
                    @SuppressWarnings("unchecked")
                    float[] expected =
                            Views.toFloatArray(
                                    (MemoryView<MemorySegment>) model.logits(state, 0), "logits");
                    javaNanos += System.nanoTime() - j;
                    long s = System.nanoTime();
                    float[] actual = runner.forward(next);
                    hloNanos += System.nanoTime() - s;
                    int je = argmax(expected), ha = argmax(actual);
                    double diff = 0;
                    for (int i = 0; i < expected.length; i++) {
                        diff = Math.max(diff, Math.abs(expected[i] - actual[i]));
                    }
                    maxDiff = Math.max(maxDiff, diff);
                    if (je == ha) {
                        agree++;
                    }
                    System.out.printf(
                            "step %2d: java %6d (%.3f) %s %6d (%.3f), max |Δlogit| %.4f%n",
                            step, je, expected[je], backend, ha, actual[ha], diff);
                    if (step == 0) {
                        assertEquals(je, ha, "first token after the prompt");
                    }
                    generated.add(je);
                    next = new int[] {je};
                }
                String text =
                        model.tokenizer()
                                .decode(generated.stream().mapToInt(Integer::intValue).toArray());
                System.out.printf(
                        "qwen35 real model, %s: top-1 agreement %d/%d, max |Δlogit| %.4f, %.1f ms"
                                + " per call (java %.1f ms); text: %s%n",
                        backend,
                        agree,
                        STEPS + 1,
                        maxDiff,
                        hloNanos / 1e6 / (STEPS + 1),
                        javaNanos / 1e6 / (STEPS + 1),
                        text.replace("\n", "\\n"));
                assertTrue(agree >= STEPS * 9 / 10, "top-1 agreement " + agree);
            }
        }
    }

    private static HloRunner open(String backend, ExportedModel exported) {
        return switch (backend) {
            case "xla" -> {
                XlaConfig config = XlaConfig.fromEnvironment();
                assumeTrue(XlaPlugin.configured(config).isPresent(), "no PJRT plugin");
                yield new XlaHloRunner(
                        exported, XlaPlugin.load(config), Path.of("target", "xla-executables"));
            }
            case "iree" -> new IreeHloRunner(exported, IreeConfig.load());
            default -> throw new IllegalArgumentException("backend " + backend);
        };
    }

    private static int argmax(float[] x) {
        int best = 0;
        for (int i = 1; i < x.length; i++) {
            if (x[i] > x[best]) {
                best = i;
            }
        }
        return best;
    }
}
