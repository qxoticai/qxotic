package com.qxotic.jinfer.distributed;

import static com.qxotic.jinfer.distributed.DistributedLlamaTest.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import com.qxotic.jota.distributed.plan.Objective;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.plan.StagePlan;
import com.qxotic.jota.distributed.ring.RingDriver;
import com.qxotic.jota.distributed.session.StageFailedException;
import com.qxotic.jota.distributed.transport.Transport;
import com.qxotic.jota.memory.MemoryView;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.net.ServerSocket;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * The deployment path on one machine: a GGUF file, a driver and two workers over TCP loopback, each
 * worker loading only its layers from its own channel, as pods do from a shared volume.
 */
class GgufTcpRingTest {

    @Test
    void threeRanksOverTcpServeAGgufLikeLlama(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("model.gguf");
        SyntheticLlama synthetic =
                new SyntheticLlama(SyntheticLlama.config(5), true, false, 21)
                        .withRopeFreqs(1f, 1.5f, 3f, 8f);
        synthetic.writeGguf(file);
        DistributedSettings settings =
                DistributedSettings.defaults()
                        .withMode("tcp")
                        .withMemory(1L << 30, 0)
                        .withSharedToken("s3cret");
        PlanOptions options = new PlanOptions(128, 2, 4, Objective.MIN_BOTTLENECK, 0.1, 2);
        List<PeerAddress> peers = loopbackPeers(3);

        try (synthetic;
                FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                Arena arena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readGguf(channel, file.toString());
            LlamaCheckpoint checkpoint = LlamaCheckpoint.read(gguf);
            Llama reference = Llama.loadModel(channel, gguf, arena, synthetic.tokenizer());

            List<CompletableFuture<Void>> workers = new ArrayList<>();
            for (int rank = 1; rank < 3; rank++) {
                LocalIdentity id = new LocalIdentity(rank, peers);
                workers.add(
                        CompletableFuture.runAsync(
                                () -> serveFromFile(file, id, settings),
                                r -> Thread.ofPlatform().daemon().start(r)));
            }
            RingDriver driver =
                    LlamaRing.startDriver(
                            LlamaRing.tcp(new LocalIdentity(0, peers), settings),
                            checkpoint.program(),
                            options,
                            settings);
            try {
                for (StagePlan stage : driver.program().stages().subList(1, 3)) {
                    assertFalse(stage.ownedWeights().contains("token_embd.weight"));
                    assertTrue(stage.ownedWeights().stream().allMatch(w -> w.startsWith("blk.")));
                }
                DistributedLlama model =
                        new DistributedLlama(
                                checkpoint.configuration(),
                                synthetic.tokenizer(),
                                checkpoint.driverWeights(new GgufWeights(channel, gguf, arena)),
                                driver);
                int[] prompt = {5, 9, 13, 2, 60, 33, 33, 7, 1, 4};
                try (Llama.State expected = reference.newState(128, 16);
                        DistributedLlama.State actual = model.newState(128, 16)) {
                    // the ring cuts 10 tokens into 4 + 4 + 2: Llama gets the same chunks
                    for (int off = 0; off < prompt.length; off += 4) {
                        reference.ingest(
                                expected,
                                Batch.prefill(
                                        Arrays.copyOfRange(
                                                prompt, off, Math.min(prompt.length, off + 4))));
                    }
                    model.ingest(actual, Batch.prefill(prompt));
                    for (int step = 0; step < 5; step++) {
                        float[] e = floats(reference.logits(expected, 0));
                        float[] a = floats(model.logits(actual, 0));
                        assertClose(e, a, "step " + step);
                        reference.ingest(expected, Batch.step(step * 11 % 61));
                        model.ingest(actual, Batch.step(step * 11 % 61));
                    }
                    assertEquals(expected.position(), actual.position());
                }
            } finally {
                driver.close();
            }
            for (CompletableFuture<Void> w : workers) {
                w.get(30, TimeUnit.SECONDS); // shut down cleanly, no failure
            }
        }
    }

    @Test
    void aMissingWorkerTimesOutInsteadOfHanging() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        DistributedSettings settings =
                DistributedSettings.defaults()
                        .withMode("tcp")
                        .withConnectTimeout(Duration.ofMillis(500));
        try (SyntheticLlama synthetic =
                new SyntheticLlama(SyntheticLlama.config(2), false, false, 1)) {
            Throwable failure = null;
            try {
                LlamaRing.startDriver(
                                LlamaRing.tcp(new LocalIdentity(0, peers), settings),
                                synthetic.program(),
                                new PlanOptions(64, 1, 4, Objective.MIN_BOTTLENECK, 0.1, 2),
                                settings)
                        .close();
            } catch (RuntimeException e) {
                failure = e;
            }
            assertFalse(failure == null, "the driver started without its worker");
        }
    }

    /**
     * P2.3: a worker is lost and comes back (a replaced pod): the old state fails, the session
     * rebuilds its ring by itself, and a new state computes as {@code Llama} does.
     */
    @Test
    void theDriverRebuildsTheRingWhenALostWorkerComesBack(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("model.gguf");
        SyntheticLlama synthetic = new SyntheticLlama(SyntheticLlama.config(4), false, false, 5);
        synthetic.writeGguf(file);
        DistributedSettings settings =
                DistributedSettings.defaults()
                        .withMode("tcp")
                        .withMemory(1L << 30, 0)
                        .withConnectTimeout(Duration.ofSeconds(20));
        PlanOptions options = new PlanOptions(64, 2, 4, Objective.MIN_BOTTLENECK, 0.1, 2);
        List<PeerAddress> peers = loopbackPeers(3);
        AtomicBoolean stop = new AtomicBoolean();
        Map<Integer, Transport> live = new ConcurrentHashMap<>();
        try (synthetic;
                FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                Arena arena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readGguf(channel, file.toString());
            LlamaCheckpoint checkpoint = LlamaCheckpoint.read(gguf);
            Llama reference = Llama.loadModel(channel, gguf, arena, synthetic.tokenizer());
            for (int rank = 1; rank < 3; rank++) {
                LocalIdentity id = new LocalIdentity(rank, peers);
                Thread.ofPlatform()
                        .daemon()
                        .start(() -> serveUntilStopped(file, id, settings, live, stop));
            }
            List<String> recoveryLog = new java.util.concurrent.CopyOnWriteArrayList<>();
            java.util.logging.Logger jul =
                    java.util.logging.Logger.getLogger(RecoveringSession.class.getName());
            java.util.logging.Handler capture =
                    new java.util.logging.Handler() {
                        @Override
                        public void publish(java.util.logging.LogRecord r) {
                            recoveryLog.add(
                                    new java.util.logging.SimpleFormatter().formatMessage(r));
                        }

                        @Override
                        public void flush() {}

                        @Override
                        public void close() {}
                    };
            jul.addHandler(capture);
            RecoveringSession session =
                    new RecoveringSession(
                            () ->
                                    LlamaRing.startDriver(
                                            LlamaRing.tcp(new LocalIdentity(0, peers), settings),
                                            checkpoint.program(),
                                            options,
                                            settings));
            try {
                DistributedLlama model =
                        new DistributedLlama(
                                checkpoint.configuration(),
                                synthetic.tokenizer(),
                                checkpoint.driverWeights(new GgufWeights(channel, gguf, arena)),
                                session);
                int[] prompt = {5, 9, 13, 2, 60, 33};
                DistributedLlama.State old = model.newState(64, 8);
                model.ingest(old, Batch.prefill(prompt));

                live.get(2).close(); // the pod is lost; its worker loop starts again
                assertThrows(StageFailedException.class, () -> model.ingest(old, Batch.step(1)));
                long deadline = System.nanoTime() + 30_000_000_000L;
                while (session.generation() == 0 && System.nanoTime() < deadline) {
                    Thread.sleep(50);
                }
                assertEquals(1, session.generation(), "the ring was not rebuilt");
                assertTrue(session.isHealthy());
                StageFailedException lost =
                        assertThrows(
                                StageFailedException.class, () -> model.ingest(old, Batch.step(1)));
                assertTrue(
                        lost.getMessage()
                                .contains(
                                        "the pipeline restarted (generation 1); this"
                                                + " conversation's context was lost"),
                        lost.getMessage());
                assertTrue(
                        recoveryLog.stream()
                                .anyMatch(
                                        m ->
                                                m.startsWith("pipeline failed (generation 0): rank")
                                                        && m.endsWith("rebuilding the ring")),
                        recoveryLog.toString());
                old.close();

                try (Llama.State expected = reference.newState(64, 8);
                        DistributedLlama.State actual = model.newState(64, 8)) {
                    for (int off = 0; off < prompt.length; off += 4) {
                        reference.ingest(
                                expected,
                                Batch.prefill(
                                        Arrays.copyOfRange(
                                                prompt, off, Math.min(prompt.length, off + 4))));
                    }
                    model.ingest(actual, Batch.prefill(prompt));
                    assertClose(
                            floats(reference.logits(expected, 0)),
                            floats(model.logits(actual, 0)),
                            "after recovery");
                }
            } finally {
                jul.removeHandler(capture);
                stop.set(true);
                session.close();
            }
        }
    }

    /** As {@code DistributedWorkerMain}: serves one driver after another until stopped. */
    private static void serveUntilStopped(
            Path file,
            LocalIdentity id,
            DistributedSettings settings,
            Map<Integer, Transport> live,
            AtomicBoolean stop) {
        while (!stop.get()) {
            try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                    Arena arena = Arena.ofShared()) {
                GGUF gguf = ModelLoader.readGguf(channel, file.toString());
                LlamaCheckpoint checkpoint = LlamaCheckpoint.read(gguf);
                Transport transport = LlamaRing.tcp(id, settings);
                live.put(id.rank(), transport);
                try (transport) {
                    LlamaRing.serveWorker(
                            transport, checkpoint, new GgufWeights(channel, gguf, arena), settings);
                }
            } catch (IOException | RuntimeException e) {
                // a lost ring: wait for the next driver
            }
        }
    }

    private static void serveFromFile(Path file, LocalIdentity id, DistributedSettings settings) {
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                Arena arena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readGguf(channel, file.toString());
            LlamaCheckpoint checkpoint = LlamaCheckpoint.read(gguf);
            LlamaRing.serveWorker(
                    LlamaRing.tcp(id, settings),
                    checkpoint,
                    new GgufWeights(channel, gguf, arena),
                    settings);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static float[] floats(MemoryView<?> view) {
        return Views.toFloatArray(Views.castToSegmentBacked(view, "logits"), "logits");
    }

    static List<PeerAddress> loopbackPeers(int world) throws IOException {
        List<PeerAddress> peers = new ArrayList<>();
        for (int i = 0; i < world; i++) {
            try (ServerSocket s = new ServerSocket(0)) {
                peers.add(new PeerAddress(i, "127.0.0.1", s.getLocalPort()));
            }
        }
        return peers;
    }
}
