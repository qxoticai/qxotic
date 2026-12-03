package com.qxotic.jinfer.isolated;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jinfer.chat.ChatEngine;
import com.qxotic.jinfer.chat.Message;
import com.qxotic.jinfer.llm.Sampling;
import com.qxotic.jinfer.media.Media;
import com.qxotic.jota.runtime.isolated.IsolatedException;
import com.qxotic.jota.runtime.isolated.IsolatedSupervisor;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.function.Supplier;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;

@Timeout(120)
class IsolatedRetrievalTest {

    private static final Media.Image IMAGE = new Media.Image(new float[] {0f, 0.5f, 1f}, 1, 1, 3);

    private static LoadSpec spec(String name, Map<String, String> options) {
        return LoadSpec.of(name).withFactory(TestEngineFactory.class, options);
    }

    /** Builds with every body and output above 0 bytes going through shared memory. */
    private static <T> T allShared(Supplier<T> open) {
        System.setProperty(Envelope.INLINE_LIMIT_PROPERTY, "0");
        try {
            return open.get();
        } finally {
            System.clearProperty(Envelope.INLINE_LIMIT_PROPERTY);
        }
    }

    @Test
    void embedsTextsAndReportsTheModel() {
        try (IsolatedEmbedder e = IsolatedEmbedder.open(spec("emb", Map.of()))) {
            assertEquals("emb", e.name());
            assertEquals(4, e.dimension());
            assertEquals(2, e.minimumDimension());
            assertTrue(e.supportsCustomDimensions());
            assertEquals("query: ", e.queryPrefix());
            assertEquals("document: ", e.documentPrefix());
            assertEquals(List.of("text"), e.modalities());
            assertEquals(1024, e.contextCapacity()); // the default 4096, capped by the model

            List<float[]> vectors = new ArrayList<>();
            int tokens = e.embedAll(List.of("ab", "xyz"), 4, vectors::add);
            assertEquals(5, tokens);
            assertArrayEquals(new float[] {2, 'a', 1, 2}, vectors.get(0));
            assertArrayEquals(new float[] {3, 'x', 1, 2}, vectors.get(1));

            List<float[]> two = new ArrayList<>();
            e.embedAll(List.of("ab"), 2, two::add);
            double norm = Math.sqrt(2 * 2 + 'a' * 'a');
            assertArrayEquals(
                    new float[] {(float) (2 / norm), (float) ('a' / norm)}, two.get(0), 1e-6f);

            assertThrows(
                    IllegalArgumentException.class, () -> e.embedAll(List.of("a"), 1, v -> {}));
            assertEquals(0, e.embedAll(List.of(), 4, v -> {}));
        }
    }

    @Test
    void embedsTextAndMediaParts() {
        try (IsolatedEmbedder e = IsolatedEmbedder.open(spec("emb", Map.of()))) {
            assertArrayEquals(new float[] {3, 1, 1, 2}, e.embed(List.of("look", IMAGE, "here")));
            assertThrows(IllegalArgumentException.class, () -> e.embed(List.of(42)));
        }
    }

    @Test
    void largeBatchesGoThroughSharedMemory() {
        try (IsolatedEmbedder e = allShared(() -> IsolatedEmbedder.open(spec("emb", Map.of())))) {
            List<String> texts = new ArrayList<>();
            for (int i = 0; i < 500; i++) texts.add("t".repeat(1 + i % 7));
            List<float[]> vectors = e.embedAll(texts);
            assertEquals(500, vectors.size());
            for (int i = 0; i < 500; i++) {
                assertArrayEquals(new float[] {1 + i % 7, 't', 1, 2}, vectors.get(i));
            }
            assertArrayEquals(new float[] {2, 1, 1, 2}, e.embed(List.of("x", IMAGE)));
            assertTrue(e.sharedMemory.get().created() >= 1);
            // the files are reused, not created per call
            e.embedAll(texts);
            assertTrue(e.sharedMemory.get().reused() >= 1);
        }
    }

    @Test
    void chatRequestsWithMediaGoThroughSharedMemory() {
        try (IsolatedChatEngine engine =
                allShared(() -> IsolatedChatEngine.open(spec("chat", Map.of())))) {
            ChatEngine.Completion c =
                    engine.complete(
                            ChatEngine.Request.builder(
                                            List.of(Message.user("look", IMAGE)), Sampling.GREEDY)
                                    .maxOutputTokens(3)
                                    .build());
            assertEquals("xxx", c.reply().text());
            assertTrue(engine.sharedMemory.get().created() >= 1);
        }
    }

    @Test
    void reranksWithTheDefaultOrAGivenInstruction() {
        try (IsolatedReranker r = IsolatedReranker.open(spec("rank", Map.of()))) {
            assertEquals("rank", r.name());
            assertEquals("judge", r.defaultInstruction());
            assertTrue(r.hasInstructionSlot());
            assertArrayEquals(new double[] {1, 3}, r.score("q", List.of("a", "abc")));
            List<Double> scores = new ArrayList<>();
            int tokens = r.score("other", "qq", List.of("ab"), scores::add);
            assertEquals(List.of(1002.0), scores);
            assertEquals(4, tokens);
            assertEquals(0, r.score(null, "q", List.of(), s -> {}));
        }
    }

    @Test
    void aChildKilledBetweenCallsIsRestartedWithItsModels() throws Exception {
        try (IsolatedSupervisor supervisor =
                new IsolatedSupervisor(
                        IsolatedModel.childConfig(
                                com.qxotic.jota.runtime.isolated.IsolationConfig.defaults()),
                        3,
                        java.time.Duration.ofMinutes(5))) {
            IsolatedEmbedder e = new IsolatedEmbedder(supervisor, spec("emb", Map.of()));
            IsolatedReranker r = new IsolatedReranker(supervisor, spec("rank", Map.of()));
            long pid = supervisor.health().pid();
            ProcessHandle child = ProcessHandle.of(pid).orElseThrow();
            child.destroyForcibly();
            child.onExit().get(10, TimeUnit.SECONDS);

            // both models live in the new child: the start hooks loaded them again
            assertArrayEquals(new float[] {1, 'a', 1, 2}, e.embedAll(List.of("a")).get(0));
            assertArrayEquals(new double[] {2}, r.score("q", List.of("ab")));
            IsolatedSupervisor.Health health = supervisor.health();
            assertEquals(2, health.starts());
            assertEquals(1, health.crashes());
            e.close();
            r.close();
        }
    }

    @Test
    void aFailingEmbedderLoadFailsTheOpen() {
        IsolatedException e =
                assertThrows(
                        IsolatedException.class,
                        () -> IsolatedEmbedder.open(spec("emb", Map.of("fail", "no"))));
        assertTrue(e.getCause().getMessage().contains("load refused: no"), e.toString());
    }
}
