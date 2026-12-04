package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.testkit.TestModels;
import com.qxotic.jota.memory.MemoryAllocators;
import com.qxotic.jota.memory.MemoryView;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;
import java.util.TreeMap;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * The draft block of the {@code mtp-*.gguf} sidecar against llama.cpp's draft context (the oracle's
 * {@code mtp} mode, which drives it as common/speculative.cpp's draft-mtp does).
 *
 * <p>The block reads the trunk's wide residual, so the test hands it the reference's ({@code
 * h_tgt.f32}): what is measured is the block, not the trunk's drift, which {@link
 * Qwen4ExpTextParityTest} measures.
 */
@Tag("integration")
final class Qwen4ExpMtpParityTest {

    static String sidecar(String quant) {
        return Qwen4ExpTextParityTest.REPO + "/mtp-Qwen4-35B-A3B-" + quant + ".gguf";
    }

    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void theDraftBlockMatchesLlamaCpp(String quant) throws Exception {
        Path dir = Oracle.dir(quant + "/mtp");
        int[] tokens = Oracle.ints(dir.resolve("tokens.i32"));
        float[] hidden = Oracle.floats(dir.resolve("h_tgt.f32"));
        float[] expected = Oracle.floats(dir.resolve("mtp_logits.f32"));
        int[] draft = Oracle.ints(dir.resolve("draft.i32"));
        int n = tokens.length;
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model =
                    Qwen4Exp.loadModel(
                                    TestModels.require(Qwen4ExpTextParityTest.model(quant)), arena)
                            .withSpeculation(TestModels.require(sidecar(quant)), arena);
            assertTrue(model.speculationReady());
            int vocab = model.configuration().vocabularySize();
            int block = model.configuration().numberOfLayers();
            int topK = model.configuration().expertUsedCount();
            try (Qwen4Exp.State state = model.newState(n + draft.length, n)) {
                Map<String, Integer> seen = new HashMap<>();
                Map<String, double[]> worst = new TreeMap<>();
                int[] routed = new int[2];
                double[] trunk = {1};
                state.probe =
                        (name, layer, rows, count, width) -> {
                            if (layer < 0 && name.equals("h_nextn")) {
                                // the trunk's own residual against the reference's, then replaced
                                trunk[0] =
                                        Oracle.score(hidden, Oracle.rows(rows, count, width), width)
                                                .minCos();
                                copy(hidden, rows, count * width);
                                return;
                            }
                            boolean head = name.equals("result_norm");
                            if (layer != block && !head) return;
                            String file = head ? name : name + "-" + layer;
                            int k = seen.merge(file, 1, Integer::sum) - 1;
                            if (k > 0) file += "#" + k;
                            if (!Files.exists(dir.resolve(file + ".t"))) return;
                            Oracle.Tensor ref;
                            try {
                                ref = Oracle.tensor(dir, file);
                            } catch (IOException e) {
                                throw new UncheckedIOException(e);
                            }
                            if (rows == null) {
                                if (!name.equals("ffn_moe_topk")) return;
                                for (int r = 0; r < count; r++) {
                                    int[] theirs = new int[width];
                                    for (int e = 0; e < width; e++)
                                        theirs[e] = (int) ref.data()[r * width + e];
                                    Arrays.sort(theirs);
                                    routed[0] += width;
                                    for (int e = 0; e < width; e++)
                                        if (Arrays.binarySearch(
                                                        theirs, state.moeRowTopE[r * width + e])
                                                < 0) routed[1]++;
                                }
                                return;
                            }
                            Oracle.Score s =
                                    Oracle.score(
                                            ref.data(), Oracle.rows(rows, count, width), width);
                            worst.put(file, new double[] {s.maxRel(), s.minCos()});
                            copy(ref.data(), rows, count * width);
                        };
                Qwen4Exp.Probe probe = state.probe;
                model.ingest(state, Batch.score(tokens));
                // the draft head over the prompt: its mixer is the block's third (qwen4exp.cpp:669)
                MemoryView<MemorySegment> logits =
                        Views.allocateF32(MemoryAllocators.ofArena(arena), n, vocab);
                model.draftLogitsAll(state, logits);
                state.probe = null;
                worst.forEach(
                        (name, w) ->
                                System.out.printf(
                                        "%s mtp %-20s maxRel %.2e  minCos %.9f%n",
                                        quant, name, w[0], w[1]));
                System.out.printf(
                        "%s mtp routed %d, differing %d; free-running trunk residual minCos %.4f%n",
                        quant, routed[0], routed[1], trunk[0]);
                assertTrue(
                        worst.keySet()
                                .containsAll(
                                        java.util.List.of(
                                                "mtp_eh_proj-" + block,
                                                "hc_mixed-" + block,
                                                "attn_output-" + block,
                                                "ffn_out-" + block,
                                                "h_nextn-" + block)),
                        "probed: " + worst.keySet());
                assertEquals(n * topK, routed[0]);
                assertEquals(0, routed[1], "routed experts that differ from llama.cpp's");
                // the bounds of Qwen4ExpTextParityTest's one-batch test, for the same reason
                for (var e : worst.entrySet())
                    assertTrue(
                            e.getValue()[0] < 3e-2 && e.getValue()[1] > 0.999,
                            e.getKey() + " drifts: " + Arrays.toString(e.getValue()));

                float[] got = Oracle.rows(logits, n, vocab);
                double worstKl = 0;
                for (int i = 0; i < n; i++) {
                    worstKl =
                            Math.max(
                                    worstKl, Oracle.kl(expected, i * vocab, got, i * vocab, vocab));
                    int want = Oracle.argmax(expected, i * vocab, vocab);
                    int mine = Oracle.argmax(got, i * vocab, vocab);
                    assertTrue(
                            expected[i * vocab + want] - expected[i * vocab + mine] < 0.05f,
                            "position " + i + " drafts " + mine + " over " + want);
                }
                Oracle.Score score = Oracle.score(expected, got, vocab);
                System.out.printf("%s mtp head logits %s, worst KL %.2e%n", quant, score, worstKl);
                assertTrue(score.maxRel() < 2e-2 && score.minCos() > 0.999, "logits: " + score);
                assertTrue(worstKl < 5e-3, "KL " + worstKl);

                // the draft, step by step on the reference's token and hidden: the rows the
                // reference names again (#k) are its draft steps, one row each
                worst.clear();
                state.probe = probe;
                Convert.copyF32(state.pendingHidden, 0, state.mtpHidden, 0, hidden.length / n);
                double draftKl = 0;
                for (int step = 1; step < draft.length; step++) {
                    int cell = n + step - 1, token = draft[step - 1];
                    state.exclusively(() -> model.draftStep(state, cell, token));
                    float[] want = Oracle.tensor(dir, "result_output#" + step).data();
                    float[] mine = Oracle.rows(state.logits, 1, vocab);
                    draftKl = Math.max(draftKl, Oracle.kl(want, 0, mine, 0, vocab));
                    int pick = Oracle.argmax(mine, 0, vocab);
                    assertTrue(
                            want[draft[step]] - want[pick] < 0.05f,
                            "draft step " + step + " picks " + pick + " over " + draft[step]);
                }
                state.probe = null;
                double[] stepWorst = {0, 1};
                worst.forEach(
                        (name, w) -> {
                            stepWorst[0] = Math.max(stepWorst[0], w[0]);
                            stepWorst[1] = Math.min(stepWorst[1], w[1]);
                        });
                System.out.printf(
                        "%s draft steps: %d tensors, worst maxRel %.2e, minCos %.9f, KL %.2e%n",
                        quant, worst.size(), stepWorst[0], stepWorst[1], draftKl);
                assertTrue(worst.size() >= 15 * (draft.length - 1), "probed: " + worst.keySet());
                // measured worst over the single-row steps: 2.5e-2 at cosine 0.9995 (the routed
                // experts on Q4_K_M), inside the one-batch bounds
                for (var e : worst.entrySet())
                    assertTrue(
                            e.getValue()[0] < 3e-2 && e.getValue()[1] > 0.999,
                            e.getKey() + " drifts: " + Arrays.toString(e.getValue()));
                assertTrue(draftKl < 5e-3, "draft KL " + draftKl);

                // and on its own activations from the reference's seed
                int[] candidates = new int[draft.length];
                candidates[0] = draft[0];
                state.exclusively(() -> model.draft(state, draft.length - 1, candidates));
                int agree = 0;
                while (agree < draft.length && candidates[agree] == draft[agree]) agree++;
                System.out.printf(
                        "%s drafted %s, llama.cpp %s: %d of %d before the first difference%n",
                        quant,
                        Arrays.toString(candidates),
                        Arrays.toString(draft),
                        agree - 1,
                        draft.length - 1);
                if (agree < draft.length) {
                    // a free draft leaves the reference only where the reference barely chose
                    float[] want = Oracle.tensor(dir, "result_output#" + agree).data();
                    float margin = want[draft[agree]] - want[candidates[agree]];
                    assertTrue(
                            margin < 0.1f,
                            "draft step " + agree + " leaves llama.cpp by a margin of " + margin);
                }
            }
        }
    }

    private static void copy(float[] from, MemoryView<MemorySegment> rows, int count) {
        MemorySegment.copy(
                from,
                0,
                rows.memory().base(),
                ValueLayout.JAVA_FLOAT_UNALIGNED,
                rows.byteOffset(),
                count);
    }
}
