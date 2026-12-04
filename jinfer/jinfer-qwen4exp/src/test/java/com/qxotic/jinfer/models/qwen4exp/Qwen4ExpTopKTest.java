package com.qxotic.jinfer.models.qwen4exp;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;

final class Qwen4ExpTopKTest {

    /**
     * {n, k, seed, levels, a multiplicative hash of the sorted picks} from libstdc++'s {@code
     * std::partial_sort} under {@code data[a] > data[b]} (GCC 15, the comparator of
     * ggml-cpu/ops.cpp:8906), on scores drawn from few levels so that most of the cut is ties.
     */
    private static final long[][] GOLDEN = {
        {16, 4, 1, 3, 0x288fa4a081a3288bL},
        {64, 8, 2, 2, 0x6438ed4dc6a2aeaeL},
        {100, 10, 3, 4, 0x56d1bea932a41debL},
        {600, 512, 4, 2, 0xb6332d10431b3bfaL},
        {600, 512, 5, 3, 0x30a6112080693a6dL},
        {1000, 512, 6, 5, 0xe34bc471ab56363cL},
        {37, 36, 7, 2, 0xce0a9ae015ca7fe7L},
        {9, 1, 8, 2, 0x44bd2ad473ccf5e6L},
        {700, 512, 9, 1, 0xeee46820a2647783L},
    };

    @Test
    void tiesAtTheCutFallWhereLibstdcxxPutsThem() {
        for (long[] g : GOLDEN) {
            int n = (int) g[0], k = (int) g[1];
            int x = (int) (g[2] * 2654435761L);
            float[] score = new float[n];
            for (int i = 0; i < n; i++) {
                x = x * 1664525 + 1013904223;
                score[i] = (x >>> 16) % (int) g[3];
            }
            int[] picked = new int[k];
            Qwen4ExpTopK.select(score, n, k, picked);
            Arrays.sort(picked);
            long hash = 1469598103934665603L;
            for (int p : picked) hash = (hash ^ p) * 0x100000001b3L;
            assertEquals(g[4], hash, "n " + n + " k " + k + " levels " + g[3]);
        }
    }

    @Test
    void distinctScoresGiveTheLargest() {
        Random random = new Random(7);
        for (int round = 0; round < 50; round++) {
            int n = 1 + random.nextInt(400), k = 1 + random.nextInt(n);
            float[] score = new float[n];
            for (int i = 0; i < n; i++) score[i] = i;
            for (int i = n - 1; i > 0; i--) {
                int j = random.nextInt(i + 1);
                float t = score[i];
                score[i] = score[j];
                score[j] = t;
            }
            int[] picked = new int[k];
            Qwen4ExpTopK.select(score, n, k, picked);
            boolean[] seen = new boolean[n];
            for (int p : picked) {
                assertTrue(score[p] >= n - k && !seen[p], "pick " + p);
                seen[p] = true;
            }
        }
    }
}
