package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.testkit.TestModels;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * The trunk against llama.cpp on the same quantized weights, both with an F16 cache, over the dumps
 * of {@code jinfer/scripts/qwen4exp-oracle.cpp text}.
 *
 * <p>Qwen4 amplifies rounding: llama.cpp against itself, the cache F16 against F32 (a 1e-4
 * perturbation at the first attention layer), ends this 38-token prompt at a worst residual cosine
 * of 0.908, a worst KL of 0.47 and five different argmaxes (Q8_0, {@code QWEN4_KV_F32=1}). A
 * free-running comparison can therefore only hold the port inside that envelope, so the strict test
 * is the teacher-forced one: every probed tensor is scored and then replaced by the reference's,
 * which pins each operation on the reference's own inputs.
 */
@Tag("integration")
final class Qwen4ExpTextParityTest {

    static final String REPO = "hf.co/ggml-org/Qwen4-35B-A3B-GGUF-old";

    static String model(String quant) {
        return REPO + "/Qwen4-35B-A3B-" + quant + ".gguf";
    }

    /** Float arithmetic on float weights: nothing but summation order separates the two. */
    private static final Set<String> EXACT =
            Set.of(
                    "model.input_embed",
                    "ple_embd",
                    "hc_norm",
                    "hc_mixed",
                    "hc_combine",
                    "l_last",
                    "ffn_moe_logits",
                    "ple_gated_value",
                    "indexer_k_raw");

    /**
     * What one forward measured against the reference: per probe, the largest error, the worst row
     * cosine, how many tensors, and the lowest median row cosine of any of them.
     */
    private record Run(Map<String, double[]> worst, int routed, int misrouted, float[] logits) {}

    private static Run run(Qwen4Exp model, Path dir, int[] tokens, boolean sync, int... batches) {
        int vocab = model.configuration().vocabularySize();
        int n = tokens.length;
        try (Qwen4Exp.State state = model.newState(n, n)) {
            Map<String, Integer> seen = new HashMap<>();
            Map<String, double[]> worst = new TreeMap<>();
            int[] routed = new int[2];
            int[] base = {0}; // rows before the batch in flight
            state.probe =
                    (name, layer, rows, count, width) -> {
                        // the pooled indexer keys are Qwen4ExpQsaParityTest's
                        if (rows == null && !name.equals("ffn_moe_topk")) return;
                        String file = layer < 0 ? name : name + "-" + layer;
                        int k = seen.merge(file, 1, Integer::sum) - 1;
                        if (k > 0) file += "#" + k;
                        if (!Files.exists(dir.resolve(file + ".t"))) return;
                        Oracle.Tensor ref;
                        try {
                            ref = Oracle.tensor(dir, file);
                        } catch (IOException e) {
                            throw new UncheckedIOException(e);
                        }
                        if (rows == null) { // the routed experts of every row, as a set
                            for (int r = 0; r < count; r++) {
                                int[] mine = new int[width], theirs = new int[width];
                                for (int e = 0; e < width; e++) {
                                    mine[e] = state.moeRowTopE[r * width + e];
                                    theirs[e] = (int) ref.data()[(base[0] + r) * width + e];
                                }
                                Arrays.sort(theirs);
                                routed[0] += width;
                                for (int e : mine)
                                    if (Arrays.binarySearch(theirs, e) < 0) routed[1]++;
                            }
                            return;
                        }
                        float[] want =
                                Arrays.copyOfRange(
                                        ref.data(), base[0] * width, (base[0] + count) * width);
                        Oracle.Score s = Oracle.score(want, Oracle.rows(rows, count, width), width);
                        // relative to the whole tensor's largest value, whatever the batch shape
                        double sliceMax = 0, allMax = 0;
                        for (float v : want) sliceMax = Math.max(sliceMax, Math.abs(v));
                        for (float v : ref.data()) allMax = Math.max(allMax, Math.abs(v));
                        double[] w = worst.computeIfAbsent(name, x -> new double[] {0, 1, 0, 1});
                        w[0] =
                                Math.max(
                                        w[0],
                                        allMax == 0 ? s.maxRel() : s.maxRel() * sliceMax / allMax);
                        w[1] = Math.min(w[1], s.minCos());
                        w[3] = Math.min(w[3], s.medianCos());
                        w[2]++;
                        if (sync)
                            MemorySegment.copy(
                                    want,
                                    0,
                                    rows.memory().base(),
                                    ValueLayout.JAVA_FLOAT_UNALIGNED,
                                    rows.byteOffset(),
                                    count * width);
                    };
            float[] logits = new float[n * vocab];
            for (int b = 0; base[0] < n; b++) {
                int rows =
                        Math.min(
                                n - base[0], batches.length == 0 ? n : batches[b % batches.length]);
                seen.clear(); // a name repeats within a batch (#1), and again in the next
                model.ingest(
                        state, Batch.score(Arrays.copyOfRange(tokens, base[0], base[0] + rows)));
                Qwen4Exp.Probe probe = state.probe;
                state.probe = null; // the head's mixer is not the trunk's
                for (int i = 0; i < rows; i++)
                    Views.copyToArray(
                            Views.castToSegmentBacked(model.logits(state, i), "logits"),
                            0,
                            logits,
                            (base[0] + i) * vocab,
                            vocab,
                            "logits");
                state.probe = probe;
                base[0] += rows;
            }
            return new Run(worst, routed[0], routed[1], logits);
        }
    }

    private static void print(String label, Run run) {
        run.worst.forEach(
                (name, w) ->
                        System.out.printf(
                                "%s %-18s x%-3.0f maxRel %.2e  minCos %.9f%n",
                                label, name, w[2], w[0], w[1]));
        System.out.printf("%s routed experts %d, differing %d%n", label, run.routed, run.misrouted);
    }

    /**
     * Every operation on the reference's inputs. The float operations agree to rounding. A matmul
     * on quantized or BF16 weights does not: llama.cpp rounds the activations to the weights' dot
     * type first (int8 per block for Q8_0 and the K-quants, BF16 for the mixers), the port keeps
     * them F32. Measured worst: 4.5e-3 on Q8_0, 2.5e-2 on Q4_K_M (the routed experts, whose input
     * carries the residual's outliers into one int8 scale per 256 values).
     */
    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void everyOperationMatchesLlamaCppOnItsInputs(String quant) throws Exception {
        Path dir = Oracle.dir(quant + "/short");
        int[] tokens = Oracle.ints(dir.resolve("tokens.i32"));
        float[] expected = Oracle.floats(dir.resolve("logits.f32"));
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model = Qwen4Exp.loadModel(TestModels.require(model(quant)), arena);
            int vocab = model.configuration().vocabularySize();
            Run run = run(model, dir, tokens, true);
            print(quant + " forced", run);
            assertTrue(run.worst.keySet().containsAll(EXACT), "probed: " + run.worst.keySet());
            assertTrue(run.worst.size() >= 17, "probed: " + run.worst.keySet());
            assertEquals(tokens.length * 40 * model.configuration().expertUsedCount(), run.routed);
            assertEquals(0, run.misrouted, "routed experts that differ from llama.cpp's");
            for (var e : run.worst.entrySet()) {
                boolean exact = EXACT.contains(e.getKey());
                assertTrue(
                        e.getValue()[0] < (exact ? 1e-4 : 3e-2)
                                && e.getValue()[1] > (exact ? 0.999999 : 0.999),
                        e.getKey() + " drifts: " + Arrays.toString(e.getValue()));
            }
            // the head alone: the last residual was the reference's
            double worstKl = 0;
            for (int i = 0; i < tokens.length; i++) {
                worstKl =
                        Math.max(
                                worstKl,
                                Oracle.kl(expected, i * vocab, run.logits, i * vocab, vocab));
                int want = Oracle.argmax(expected, i * vocab, vocab);
                int got = Oracle.argmax(run.logits, i * vocab, vocab);
                assertTrue(
                        expected[i * vocab + want] - expected[i * vocab + got] < 0.05f,
                        "position " + i + " picks " + got + " over " + want);
            }
            Oracle.Score score = Oracle.score(expected, run.logits, vocab);
            System.out.printf("%s forced logits %s, worst KL %.2e%n", quant, score, worstKl);
            assertTrue(score.maxRel() < 2e-2 && score.minCos() > 0.999, "logits: " + score);
            assertTrue(worstKl < 5e-3, "KL " + worstKl);
        }
    }

    /**
     * The same, the prompt cut into uneven batches and single tokens against the reference's one
     * batch: what a batch leaves behind - conv and delta state, K/V and indexer rows, the PLE
     * history and n-gram window - is what the next one has to find.
     *
     * <p>The bounds are wider than the one-batch test's because a single row takes the gemv path,
     * which keeps the activations F32 where the batched kernels round them much as llama.cpp does:
     * the reference's rounding then shows in full (measured worst, one token at a time: 4.1e-2 at
     * cosine 0.9979 on Q4_K_M's attention output, 2.2e-3 on the BF16 indexer projection). The two
     * exact tensors that sit right behind such a matmul set the exact bound: 4.5e-3 at cosine
     * 0.9999953 on Q8_0's raw indexer keys, 2.6e-3 at 0.99997 on Q4_K_M's gated PLE value. A lost
     * state would cost the cosine itself.
     */
    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void stateCarriesAcrossBatchesOfAnyShape(String quant) throws Exception {
        Path dir = Oracle.dir(quant + "/short");
        int[] tokens = Oracle.ints(dir.resolve("tokens.i32"));
        float[] expected = Oracle.floats(dir.resolve("logits.f32"));
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model = Qwen4Exp.loadModel(TestModels.require(model(quant)), arena);
            int vocab = model.configuration().vocabularySize();
            for (int[] batches : new int[][] {{1}, {5, 1, 2, 9, 1, 1, 3}, {16}}) {
                Run run = run(model, dir, tokens, true, batches);
                String label = quant + " batches " + Arrays.toString(batches);
                print(label, run);
                assertEquals(0, run.misrouted, label + ": routed experts");
                for (var e : run.worst.entrySet()) {
                    boolean exact = EXACT.contains(e.getKey());
                    assertTrue(
                            e.getValue()[0] < (exact ? 6e-3 : 6e-2)
                                    && e.getValue()[1] > (exact ? 0.9999 : 0.997),
                            label + " " + e.getKey() + ": " + Arrays.toString(e.getValue()));
                }
                Oracle.Score score = Oracle.score(expected, run.logits, vocab);
                assertTrue(score.maxRel() < 5e-2 && score.minCos() > 0.995, label + ": " + score);
            }
        }
    }

    /**
     * The whole forward on its own activations, held to the envelope llama.cpp keeps against itself
     * (the class comment), by what is stable in it. The forward is chaotic: one last-bit step on
     * one gate moves the worst position's residual cosine anywhere in 0.64..0.96 and the
     * reference's margin at a different pick up to 2.7, so neither is asserted. Over 240 such runs
     * the median position's residual cosine stays in 0.987..0.997, the median KL in 0.006..0.025,
     * and at most 9 of 38 picks differ.
     */
    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void theFreeRunningForwardStaysInsideLlamaCppsOwnEnvelope(String quant) throws Exception {
        Path dir = Oracle.dir(quant + "/short");
        int[] tokens = Oracle.ints(dir.resolve("tokens.i32"));
        float[] expected = Oracle.floats(dir.resolve("logits.f32"));
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model = Qwen4Exp.loadModel(TestModels.require(model(quant)), arena);
            int vocab = model.configuration().vocabularySize();
            // cold Vector API code reduces in another order than compiled code, and this model
            // amplifies the difference: measure the compiled forward
            for (int warm = 0; warm < 5; warm++) run(model, dir, tokens, false);
            Run run = run(model, dir, tokens, false);
            print(quant + " free", run);
            int n = tokens.length, flips = 0;
            double[] kl = new double[n];
            for (int i = 0; i < n; i++) {
                kl[i] = Oracle.kl(expected, i * vocab, run.logits, i * vocab, vocab);
                if (Oracle.argmax(expected, i * vocab, vocab)
                        != Oracle.argmax(run.logits, i * vocab, vocab)) flips++;
            }
            double worstKl = Arrays.stream(kl).max().orElseThrow();
            Arrays.sort(kl);
            Oracle.Score score = Oracle.score(expected, run.logits, vocab);
            System.out.printf(
                    "%s free logits %s, KL median %.2e worst %.2e, %d of %d argmaxes differ,"
                            + " misrouted %.2f%%%n",
                    quant, score, kl[n / 2], worstKl, flips, n, 100.0 * run.misrouted / run.routed);
            double residual = run.worst.get("l_last")[3];
            assertTrue(residual > 0.98, "median residual cosine " + residual);
            assertTrue(kl[n / 2] < 0.05, "median KL " + kl[n / 2]);
            assertTrue(flips <= n / 3, flips + " argmaxes differ");
        }
    }

    /** Median and worst KL from {@code expected}, and how many argmaxes differ. */
    private static double[] distance(float[] expected, float[] actual, int n, int vocab) {
        double[] kl = new double[n];
        int flips = 0;
        for (int i = 0; i < n; i++) {
            kl[i] = Oracle.kl(expected, i * vocab, actual, i * vocab, vocab);
            if (Oracle.argmax(expected, i * vocab, vocab)
                    != Oracle.argmax(actual, i * vocab, vocab)) flips++;
        }
        Arrays.sort(kl);
        return new double[] {kl[n / 2], kl[n - 1], flips};
    }

    /** The floats of {@code file} from index {@code from} on. */
    private static float[] tail(Path file, long from) throws IOException {
        try (FileChannel channel = FileChannel.open(file)) {
            long at = from * Float.BYTES;
            float[] out = new float[Math.toIntExact((channel.size() - at) / Float.BYTES)];
            channel.map(FileChannel.MapMode.READ_ONLY, at, channel.size() - at)
                    .order(ByteOrder.LITTLE_ENDIAN)
                    .asFloatBuffer()
                    .get(out);
            return out;
        }
    }

    /**
     * The second reference: Hugging Face transformers on the BF16 checkpoint with F32 activations
     * ({@code jinfer/scripts/qwen4exp-transformers.py}), which shares no code with llama.cpp. The
     * quantized port cannot match it value for value, so it is held to llama.cpp's own distance
     * from it on the same weights. Measured median KL on the short prompt, alone and in the whole
     * suite (what the JVM compiled before decides the rounding): 1.6e-2 and 2.1e-2 on Q8_0
     * (llama.cpp 1.7e-2), 4.5e-2 and 6.5e-2 on Q4_K_M (llama.cpp 4.2e-2). On the long prompt
     * llama.cpp dumps no logits; its last residual sits at a median stream cosine of 0.95 (Q8_0)
     * and 0.88 (Q4_K_M) from transformers, with a worst of 0.04, which is the regime of the port's
     * 0.8e-2 and 1.6e-2 median KL with up to 29 and 50 of the last 256 argmaxes differing.
     */
    @ParameterizedTest
    @CsvSource({"Q8_0,short", "Q4_K_M,short", "Q8_0,long", "Q4_K_M,long"})
    void theFreeRunningForwardIsAsCloseToTransformersAsLlamaCppIs(String quant, String prompt)
            throws Exception {
        Path dir = Oracle.dir("HF/" + prompt);
        int[] tokens = Oracle.ints(dir.resolve("tokens.i32"));
        Path llama = Oracle.dir(quant + "/" + prompt).resolve("logits.f32"); // none for long
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model = Qwen4Exp.loadModel(TestModels.require(model(quant)), arena);
            int vocab = model.configuration().vocabularySize(), n = tokens.length;
            // compiled code, as in the envelope test
            for (int warm = 0; warm < 5; warm++)
                run(model, dir, Arrays.copyOf(tokens, Math.min(n, 38)), false);
            Run run = run(model, dir, tokens, false);
            // the last positions: on the long prompt the ones past the dense prefix
            int from = Math.max(0, n - 256);
            float[] expected = tail(dir.resolve("logits.f32"), (long) from * vocab);
            float[] actual = Arrays.copyOfRange(run.logits, from * vocab, n * vocab);
            n -= from;
            double[] mine = distance(expected, actual, n, vocab);
            System.out.printf(
                    "%s %s vs transformers: jinfer KL median %.2e worst %.2e, %.0f of %d argmaxes"
                            + " differ, residual cosine %.4f, misrouted %.2f%%%n",
                    quant,
                    prompt,
                    mine[0],
                    mine[1],
                    mine[2],
                    n,
                    run.worst.get("l_last")[1],
                    100.0 * run.misrouted / run.routed);
            assertTrue(mine[0] < 0.1, "median KL " + mine[0]);
            assertTrue(mine[2] <= n / 4, mine[2] + " argmaxes differ");
            if (!Files.exists(llama)) return;
            double[] theirs = distance(expected, tail(llama, (long) from * vocab), n, vocab);
            System.out.printf(
                    "%s %s vs transformers: llama.cpp KL median %.2e worst %.2e, %.0f argmaxes"
                            + " differ%n",
                    quant, prompt, theirs[0], theirs[1], theirs[2]);
            assertTrue(mine[0] < 2 * theirs[0], "median KL " + mine[0] + " vs " + theirs[0]);
        }
    }
}
