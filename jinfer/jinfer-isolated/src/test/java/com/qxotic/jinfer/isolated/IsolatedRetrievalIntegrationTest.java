package com.qxotic.jinfer.isolated;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.chat.LoadedEmbedder;
import com.qxotic.jinfer.chat.LoadedReranker;
import com.qxotic.jinfer.chat.Models;
import com.qxotic.jinfer.testkit.TestModels;
import java.lang.foreign.Arena;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;

/**
 * Real retrieval GGUFs in the child, checked against the same models in this process (the kernels
 * are not bit-reproducible, so with a tolerance), then through a killed child. Run with {@code mvn
 * verify -Dsurefire.excludedGroups= -Dgroups=integration}; the models come from {@code
 * scripts/download-models.sh --only Qwen3-Embedding-0.6B-GGUF} and {@code --only
 * Qwen3-Reranker-0.6B-GGUF}, and the test is skipped without them.
 */
@Tag("integration")
class IsolatedRetrievalIntegrationTest {

    private static final String EMBEDDING =
            "hf.co/Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf";
    private static final String RERANKER =
            "hf.co/mradermacher/Qwen3-Reranker-0.6B-GGUF/Qwen3-Reranker-0.6B.Q8_0.gguf";

    private static final String QUERY = "What is the capital of France?";
    private static final List<String> DOCUMENTS =
            List.of(
                    "Paris is the capital and largest city of France.",
                    "Bananas are rich in potassium.",
                    "Berlin is the capital of Germany.");

    @Test
    void embedsAsInProcessAndSurvivesAKilledChild() throws Exception {
        Path model = TestModels.require(EMBEDDING);
        List<String> texts = new ArrayList<>();
        try (IsolatedEmbedder isolated = IsolatedEmbedder.open(LoadSpec.of(model))) {
            texts.add(isolated.queryPrefix() + QUERY);
            for (String d : DOCUMENTS) texts.add(isolated.documentPrefix() + d);

            List<float[]> remote = new ArrayList<>();
            int remoteTokens = isolated.embedAll(texts, isolated.dimension(), remote::add);

            List<float[]> local = new ArrayList<>();
            int localTokens;
            try (Arena arena = Arena.ofShared()) {
                LoadedEmbedder<?> loaded = Models.loadEmbedder(model, arena);
                assertEquals(loaded.name(), isolated.name());
                assertEquals(loaded.dimension(), isolated.dimension());
                try (ContextState state = loaded.model().newState(isolated.contextCapacity())) {
                    localTokens = loaded.embedAll(state, texts, loaded.dimension(), local::add);
                }
            }
            assertEquals(localTokens, remoteTokens);
            assertEquals(local.size(), remote.size());
            for (int i = 0; i < local.size(); i++) {
                assertTrue(
                        cosine(local.get(i), remote.get(i)) > 0.999,
                        "vector " + i + ": " + cosine(local.get(i), remote.get(i)));
            }
            // the query is nearest to the Paris document
            assertTrue(cosine(remote.get(0), remote.get(1)) > cosine(remote.get(0), remote.get(2)));
            assertTrue(cosine(remote.get(0), remote.get(1)) > cosine(remote.get(0), remote.get(3)));

            // killed: the next call restarts the child, which loads the model again
            long pid = isolated.health().pid();
            kill(pid);
            float[] again = embedOne(isolated, texts.get(0));
            assertNotEquals(pid, isolated.health().pid());
            assertTrue(cosine(remote.get(0), again) > 0.999);
        }
    }

    @Test
    void scoresAsInProcessAndSurvivesAKilledChild() throws Exception {
        Path model = TestModels.require(RERANKER);
        try (IsolatedReranker isolated = IsolatedReranker.open(LoadSpec.of(model))) {
            double[] remote = isolated.score(QUERY, DOCUMENTS);

            double[] local = new double[DOCUMENTS.size()];
            try (Arena arena = Arena.ofShared()) {
                LoadedReranker<?> loaded = Models.loadReranker(model, arena);
                assertEquals(loaded.name(), isolated.name());
                int[] at = {0};
                try (ContextState state = loaded.model().newState(isolated.contextCapacity())) {
                    loaded.scoreAll(
                            state,
                            loaded.reranker().defaultInstruction(),
                            QUERY,
                            DOCUMENTS,
                            s -> local[at[0]++] = s);
                }
            }
            for (int i = 0; i < local.length; i++) {
                assertEquals(local[i], remote[i], 1e-3, "document " + i);
            }
            assertTrue(
                    remote[0] > remote[1] && remote[0] > remote[2],
                    java.util.Arrays.toString(remote));

            long pid = isolated.health().pid();
            kill(pid);
            double[] again = isolated.score(QUERY, DOCUMENTS);
            assertNotEquals(pid, isolated.health().pid());
            for (int i = 0; i < again.length; i++) {
                assertEquals(remote[i], again[i], 1e-3, "document " + i + " after the restart");
            }
        }
    }

    private static void kill(long pid) {
        ProcessHandle child = ProcessHandle.of(pid).orElseThrow();
        child.destroyForcibly();
        child.onExit().join();
    }

    private static float[] embedOne(IsolatedEmbedder e, String text) {
        List<float[]> out = new ArrayList<>();
        e.embedAll(List.of(text), e.dimension(), out::add);
        return out.get(0);
    }

    private static double cosine(float[] a, float[] b) {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
            na += (double) a[i] * a[i];
            nb += (double) b[i] * b[i];
        }
        return dot / Math.sqrt(na * nb);
    }
}
