package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.Convert;
import com.qxotic.jinfer.testkit.TestModels;
import com.qxotic.jota.memory.MemoryAllocators;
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
 * QSA past its dense prefix against llama.cpp: a 2362-token prompt, whose last 311 rows see more
 * than the 512 pools the budget keeps. Every attention layer starts from the reference's mixed
 * stream ({@link Qwen4ExpTextParityTest} says why), so the indexer's keys, queries and scores are
 * scored on equal inputs; the selection then runs on the reference's scores and has to pick the
 * very pools llama.cpp picked, and the attention over their cells has to match.
 */
@Tag("integration")
final class Qwen4ExpQsaParityTest {

    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void theIndexerPicksLlamaCppsPoolsAndTheAttentionMatches(String quant) throws Exception {
        Path dir = Oracle.dir(quant + "/long");
        int[] tokens = Oracle.ints(dir.resolve("tokens.i32"));
        int n = tokens.length;
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model =
                    Qwen4Exp.loadModel(
                            TestModels.require(Qwen4ExpTextParityTest.model(quant)), arena);
            Qwen4Exp.Configuration c = model.configuration();
            assertTrue(n > c.denseRows() + 64, n + " tokens do not leave the dense prefix");
            int width = c.indexerKeyLength(), pool = c.poolSize();
            try (Qwen4Exp.State state = model.newState(n, n)) {
                Map<String, double[]> worst = new TreeMap<>();
                Map<String, Oracle.Tensor> loaded = new HashMap<>();
                java.util.Set<Integer> mixed = new java.util.HashSet<>();
                long[] picks = new long[3]; // rows, pools picked, pools llama.cpp did not pick
                double[] scoreError = {0};
                var scratch = Views.allocateF32(MemoryAllocators.ofArena(arena), width);
                state.probe =
                        (name, layer, rows, count, columns) -> {
                            String file = name + "-" + layer;
                            // the mixer runs twice a layer: the attention's is the first
                            if (name.equals("hc_mixed") && !mixed.add(layer)) return;
                            if (!Files.exists(dir.resolve(file + ".t"))) return;
                            Oracle.Tensor ref = loaded.get(file); // one tensor at a time
                            if (ref == null) {
                                loaded.clear();
                                try {
                                    ref = Oracle.tensor(dir, file);
                                } catch (IOException e) {
                                    throw new UncheckedIOException(e);
                                }
                                loaded.put(file, ref);
                            }
                            switch (name) {
                                case "indexer_score" -> {
                                    // count is the row, columns its visible pools
                                    int at = count * (int) ref.ne()[0];
                                    for (int p = 0; p < columns; p++) {
                                        float want = ref.data()[at + p];
                                        scoreError[0] =
                                                Math.max(
                                                        scoreError[0],
                                                        Math.abs(want - state.score[p])
                                                                / Math.max(1f, Math.abs(want)));
                                        state.score[p] = want;
                                    }
                                    for (int p = columns; p < ref.ne()[0]; p++)
                                        assertEquals(
                                                Float.NEGATIVE_INFINITY,
                                                ref.data()[at + p],
                                                "pool " + p + " is visible to row " + count);
                                }
                                case "indexer_top_k" -> {
                                    int at = count * (int) ref.ne()[0];
                                    int[] theirs = new int[columns];
                                    for (int i = 0; i < columns; i++)
                                        theirs[i] = (int) ref.data()[at + i];
                                    Arrays.sort(theirs);
                                    picks[0]++;
                                    picks[1] += columns;
                                    for (int i = 0; i < columns; i++)
                                        if (Arrays.binarySearch(theirs, state.picked[i]) < 0)
                                            picks[2]++;
                                }
                                case "indexer_k" -> {
                                    // count pools, each pooled key in its last member's row
                                    float[] mine = new float[count * width];
                                    for (int p = 0; p < count; p++) {
                                        Convert.f16ToF32(
                                                state.indexCache[layer],
                                                (long) (p * pool + pool - 1) * 2 * width + width,
                                                scratch,
                                                0,
                                                width);
                                        Views.copyToArray(scratch, 0, mine, p * width, width, "k");
                                    }
                                    track(
                                            worst,
                                            name,
                                            Arrays.copyOf(ref.data(), mine.length),
                                            mine,
                                            width);
                                }
                                default -> {
                                    float[] mine = Oracle.rows(rows, count, columns);
                                    track(worst, name, ref.data(), mine, columns);
                                    if (name.equals("hc_mixed") || name.equals("attn_pregate"))
                                        MemorySegment.copy(
                                                ref.data(),
                                                0,
                                                rows.memory().base(),
                                                ValueLayout.JAVA_FLOAT_UNALIGNED,
                                                rows.byteOffset(),
                                                count * columns);
                                }
                            }
                        };
                model.ingest(state, Batch.score(tokens));
                state.probe = null;
                worst.forEach(
                        (name, w) ->
                                System.out.printf(
                                        "%s qsa %-18s x%-3.0f maxRel %.2e  minCos %.9f%n",
                                        quant, name, w[2], w[0], w[1]));
                System.out.printf(
                        "%s qsa %d selections, %d pools picked, %d not llama.cpp's, worst score"
                                + " error %.2e%n",
                        quant, picks[0], picks[1], picks[2], scoreError[0]);
                assertEquals(10L * (n - c.denseRows()), picks[0], "rows selected");
                assertEquals(0, picks[2], "pools picked that llama.cpp did not pick");
                assertTrue(scoreError[0] < 2e-2, "indexer score error " + scoreError[0]);
                for (String name : new String[] {"indexer_k_raw", "indexer_k", "indexer_q"})
                    assertTrue(
                            worst.get(name)[0] < 1e-2 && worst.get(name)[1] > 0.9999,
                            name + ": " + Arrays.toString(worst.get(name)));
                assertTrue(
                        worst.get("attn_pregate")[0] < 1e-2
                                && worst.get("attn_pregate")[1] > 0.9999,
                        "attention: " + Arrays.toString(worst.get("attn_pregate")));
            }
        }
    }

    private static void track(
            Map<String, double[]> worst, String name, float[] ref, float[] mine, int width) {
        Oracle.Score s = Oracle.score(ref, mine, width);
        double[] w = worst.computeIfAbsent(name, x -> new double[] {0, 1, 0});
        w[0] = Math.max(w[0], s.maxRel());
        w[1] = Math.min(w[1], s.minCos());
        w[2]++;
    }
}
