package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.testkit.TestModels;
import java.lang.foreign.Arena;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Greedy generation against llama.cpp's (the oracle's {@code greedy} mode with llama.cpp's
 * defaults): eight prompts, 128 tokens each, the prompt ingested in the reference's chunks and the
 * reply one token at a time.
 *
 * <p>The gate is teacher-forced (Alfonso, 2026-12-04): the port reads the reference's tokens, so
 * every position is comparable, and it must make the reference's choice, share its top five and
 * keep the logits of its top eight within a measured envelope. Token-for-token equality of the
 * free-running stream is not asserted, because llama.cpp does not have it against itself on this
 * model: its stream is bit-reproducible run to run, but changes on 15 of these 16 runs when only
 * its flash attention is turned off ({@code QWEN4_FLASH_OFF} in the oracle: equal for 0 to 65
 * tokens, once for all 128). The free-running pass still runs and prints how far it gets.
 */
@Tag("integration")
final class Qwen4ExpGreedyParityTest {

    private static final int PROMPTS = 8, TOP = 8;

    // The envelope, from the worst of the sixteen runs (2026-12-04): same choice 117 of 128
    // (117 and 118 on the same prompt in two JVMs), top-5 shared 4.13 on average and never none,
    // logit diff 7.87, and a different choice only where llama.cpp's own lead was at most 2.09.
    private static final int MIN_SAME = 112;
    private static final double MIN_SHARED = 4.0, MAX_LOGIT_DIFF = 9.0, MAX_LOST_MARGIN = 3.0;

    @ParameterizedTest
    @ValueSource(strings = {"Q8_0", "Q4_K_M"})
    void greedyChoicesStayInsideTheMeasuredEnvelope(String quant) throws Exception {
        List<String> outside = new ArrayList<>();
        try (Arena arena = Arena.ofShared()) {
            Qwen4Exp model =
                    Qwen4Exp.loadModel(
                            TestModels.require(Qwen4ExpTextParityTest.model(quant)), arena);
            int vocab = model.configuration().vocabularySize();
            for (int prompt = 1; prompt <= PROMPTS; prompt++) {
                Path dir = Oracle.dir(quant + "/greedy-" + prompt);
                int[] tokens = Oracle.ints(dir.resolve("tokens.i32"));
                int[] reference = Oracle.ints(dir.resolve("gen.i32"));
                int[] topIds = Oracle.ints(dir.resolve("top.i32"));
                float[] topLogits = Oracle.floats(dir.resolve("top.f32"));
                int chunk = Integer.parseInt(Files.readString(dir.resolve("n_batch.txt")).trim());
                int n = reference.length;

                // free: its own tokens
                int[] free = new int[n];
                try (Qwen4Exp.State state =
                        model.newState(tokens.length + n + 1, Math.min(chunk, tokens.length))) {
                    prefill(model, state, tokens, chunk);
                    for (int i = 0; i < n; i++) {
                        free[i] = Oracle.argmax(logits(model, state, vocab), 0, vocab);
                        model.ingest(state, Batch.prefill(new int[] {free[i]}));
                    }
                }
                int agree = 0;
                while (agree < n && free[agree] == reference[agree]) agree++;

                // forced: the reference's tokens
                int same = 0, shared = 0, fewest = 5;
                double worst = 0, smallestLostMargin = Double.POSITIVE_INFINITY;
                double largestLostMargin = 0;
                try (Qwen4Exp.State state =
                        model.newState(tokens.length + n + 1, Math.min(chunk, tokens.length))) {
                    prefill(model, state, tokens, chunk);
                    for (int i = 0; i < n; i++) {
                        float[] l = logits(model, state, vocab);
                        int pick = Oracle.argmax(l, 0, vocab);
                        if (pick == reference[i]) same++;
                        else {
                            // how firmly the reference chose what the port did not
                            double margin = topLogits[i * TOP] - topLogits[i * TOP + 1];
                            smallestLostMargin = Math.min(smallestLostMargin, margin);
                            largestLostMargin = Math.max(largestLostMargin, margin);
                        }
                        int[] mine = topFive(l);
                        int overlap = 0;
                        for (int k = 0; k < 5; k++)
                            for (int m : mine) if (m == topIds[i * TOP + k]) overlap++;
                        shared += overlap;
                        fewest = Math.min(fewest, overlap);
                        for (int k = 0; k < TOP; k++)
                            worst =
                                    Math.max(
                                            worst,
                                            Math.abs(
                                                    l[topIds[i * TOP + k]]
                                                            - topLogits[i * TOP + k]));
                        model.ingest(state, Batch.prefill(new int[] {reference[i]}));
                    }
                }
                System.out.printf(
                        "%s greedy-%d (%d prompt tokens, chunks of %d): free stream equal for %d"
                                + " of %d; forced: same choice %d of %d, top-5 shared %.2f (fewest"
                                + " %d), max |logit diff| over the top eight %.3f%s%n",
                        quant,
                        prompt,
                        tokens.length,
                        chunk,
                        agree,
                        n,
                        same,
                        n,
                        shared / (double) n,
                        fewest,
                        worst,
                        same == n
                                ? ""
                                : String.format(
                                        ", reference margins where the choice differs %.3f..%.3f",
                                        smallestLostMargin, largestLostMargin));
                String label = quant + " greedy-" + prompt;
                if (same < MIN_SAME) outside.add(label + ": same choice " + same);
                if (shared < MIN_SHARED * n)
                    outside.add(label + ": top-5 shared " + shared / (double) n);
                if (fewest < 1) outside.add(label + ": a position shares none of the top five");
                if (worst > MAX_LOGIT_DIFF) outside.add(label + ": logit diff " + worst);
                if (same < n && largestLostMargin > MAX_LOST_MARGIN)
                    outside.add(label + ": differs where llama.cpp led by " + largestLostMargin);
            }
        }
        assertTrue(outside.isEmpty(), "outside the measured envelope: " + outside);
    }

    private static void prefill(Qwen4Exp model, Qwen4Exp.State state, int[] tokens, int chunk) {
        for (int at = 0; at < tokens.length; at += chunk)
            model.ingest(
                    state,
                    Batch.prefill(
                            Arrays.copyOfRange(tokens, at, Math.min(tokens.length, at + chunk))));
    }

    private static float[] logits(Qwen4Exp model, Qwen4Exp.State state, int vocab) {
        return Oracle.rows(Views.castToSegmentBacked(model.logits(state, 0), "logits"), 1, vocab);
    }

    private static int[] topFive(float[] logits) {
        int[] best = new int[5];
        Arrays.fill(best, -1);
        for (int id = 0; id < logits.length; id++) {
            int slot = 5;
            while (slot > 0 && (best[slot - 1] < 0 || logits[id] > logits[best[slot - 1]])) slot--;
            if (slot == 5) continue;
            System.arraycopy(best, slot, best, slot + 1, 4 - slot);
            best[slot] = id;
        }
        return best;
    }
}
