package com.qxotic.jinfer.distributed;

import static com.qxotic.jinfer.distributed.GgufTcpRingTest.loopbackPeers;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import com.qxotic.jota.distributed.plan.Objective;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.program.ModelProgram;
import java.lang.foreign.Arena;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/** P2.4: a worker keeps its weights across drivers, and names each failure cause. */
class WorkerMainTest {

    @Test
    void retainedWeightsReloadOnlyWhenTheSetChanges() {
        List<Arena> arenas = new ArrayList<>();
        RetainedWeights weights =
                new RetainedWeights(
                        (names, arena) -> {
                            arenas.add(arena);
                            return Map.of();
                        });
        weights.load(List.of("a", "b"));
        weights.load(List.of("b", "a")); // same set, other order
        assertEquals(1, weights.loads());
        weights.load(List.of("a"));
        assertEquals(2, weights.loads());
        assertFalse(arenas.get(0).scope().isAlive(), "the replaced weights were not released");
        assertTrue(arenas.get(1).scope().isAlive());
        weights.close();
        assertFalse(arenas.get(1).scope().isAlive());
    }

    @Test
    void aFailedLoadReleasesItsArenaAndLoadsAgainNextTime() {
        AtomicReference<Arena> seen = new AtomicReference<>();
        RetainedWeights weights =
                new RetainedWeights(
                        (names, arena) -> {
                            seen.set(arena);
                            if (names.contains("bad")) {
                                throw new OutOfMemoryError("test");
                            }
                            return Map.of();
                        });
        assertThrows(OutOfMemoryError.class, () -> weights.load(List.of("bad")));
        assertFalse(seen.get().scope().isAlive());
        weights.load(List.of("good"));
        weights.load(List.of("good"));
        assertEquals(1, weights.loads());
        weights.close();
    }

    @Test
    void workersKeepTheirWeightsAcrossDrivers(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("model.gguf");
        SyntheticLlama synthetic = new SyntheticLlama(SyntheticLlama.config(4), false, false, 7);
        synthetic.writeGguf(file);
        DistributedSettings settings = settings();
        List<PeerAddress> peers = loopbackPeers(3);
        try (synthetic) {
            List<CompletableFuture<int[]>> workers = new ArrayList<>();
            for (int rank = 1; rank < 3; rank++) {
                LocalIdentity id = new LocalIdentity(rank, peers);
                workers.add(
                        CompletableFuture.supplyAsync(
                                () -> serveTwice(file, id, settings),
                                r -> Thread.ofPlatform().daemon().start(r)));
            }
            ModelProgram program = programOf(file);
            for (int driver = 0; driver < 2; driver++) {
                LlamaRing.startDriver(
                                LlamaRing.tcp(new LocalIdentity(0, peers), settings),
                                program,
                                options(),
                                settings)
                        .close();
            }
            for (CompletableFuture<int[]> w : workers) {
                int[] result = w.get(60, TimeUnit.SECONDS);
                assertEquals(DistributedWorkerMain.EXIT_OK, result[0], "first driver");
                assertEquals(DistributedWorkerMain.EXIT_OK, result[1], "second driver");
                assertEquals(1, result[2], "weights loaded once for two drivers");
            }
        }
    }

    @Test
    void aDriverOfAnotherModelIsAPlanMismatch(@TempDir Path dir) throws Exception {
        Path workerFile = dir.resolve("worker.gguf");
        Path driverFile = dir.resolve("driver.gguf");
        SyntheticLlama workerModel = new SyntheticLlama(SyntheticLlama.config(3), false, false, 1);
        SyntheticLlama driverModel = new SyntheticLlama(SyntheticLlama.config(4), false, false, 2);
        workerModel.writeGguf(workerFile);
        driverModel.writeGguf(driverFile);
        DistributedSettings settings = settings();
        List<PeerAddress> peers = loopbackPeers(2);
        try (workerModel;
                driverModel) {
            CompletableFuture<Integer> worker =
                    CompletableFuture.supplyAsync(
                            () -> serveOnce(workerFile, new LocalIdentity(1, peers), settings),
                            r -> Thread.ofPlatform().daemon().start(r));
            assertThrows(
                    RuntimeException.class,
                    () ->
                            LlamaRing.startDriver(
                                            LlamaRing.tcp(new LocalIdentity(0, peers), settings),
                                            programOf(driverFile),
                                            options(),
                                            settings)
                                    .close());
            assertEquals(
                    DistributedWorkerMain.EXIT_PLAN_MISMATCH, worker.get(60, TimeUnit.SECONDS));
        }
    }

    @Test
    void aDriverRankIsAUsageError() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        RetainedWeights none = new RetainedWeights((names, arena) -> Map.of());
        IllegalArgumentException e =
                assertThrows(
                        IllegalArgumentException.class,
                        () ->
                                DistributedWorkerMain.serve(
                                        () -> new LocalIdentity(0, peers),
                                        null,
                                        null,
                                        none,
                                        settings(),
                                        true));
        assertTrue(e.getMessage().startsWith("rank 0 is the driver"), e.getMessage());
    }

    @Test
    void anUnusableTopologyIsAUsageError() {
        RetainedWeights none = new RetainedWeights((names, arena) -> Map.of());
        IllegalArgumentException e =
                assertThrows(
                        IllegalArgumentException.class,
                        () ->
                                DistributedWorkerMain.serve(
                                        () -> {
                                            throw new IllegalStateException(
                                                    "JOTA_DIST_WORLD_SIZE is not set");
                                        },
                                        null,
                                        null,
                                        none,
                                        settings(),
                                        false));
        assertTrue(e.getMessage().startsWith("no usable topology"), e.getMessage());
    }

    /** Serves two drivers with one set of retained weights: {statuses..., loads}. */
    private static int[] serveTwice(Path file, LocalIdentity id, DistributedSettings settings) {
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ);
                Arena modelArena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readGguf(channel, file.toString());
            LlamaCheckpoint checkpoint = LlamaCheckpoint.read(gguf);
            RoPE.Schedule rope = checkpoint.rope(new GgufWeights(channel, gguf, modelArena));
            try (RetainedWeights weights =
                    new RetainedWeights(
                            (names, arena) -> new GgufWeights(channel, gguf, arena).load(names))) {
                int first =
                        DistributedWorkerMain.serve(
                                () -> id, checkpoint, rope, weights, settings, true);
                int second =
                        DistributedWorkerMain.serve(
                                () -> id, checkpoint, rope, weights, settings, true);
                return new int[] {first, second, weights.loads()};
            }
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }

    private static int serveOnce(Path file, LocalIdentity id, DistributedSettings settings) {
        try {
            return DistributedWorkerMain.run(file, settings, true, () -> id);
        } catch (java.io.IOException e) {
            throw new java.io.UncheckedIOException(e);
        }
    }

    private static ModelProgram programOf(Path file) throws java.io.IOException {
        try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
            return LlamaCheckpoint.read(ModelLoader.readGguf(channel, file.toString())).program();
        }
    }

    private static DistributedSettings settings() {
        return DistributedSettings.defaults()
                .withMode("tcp")
                .withMemory(1L << 30, 0)
                .withConnectTimeout(Duration.ofSeconds(20));
    }

    private static PlanOptions options() {
        return new PlanOptions(64, 2, 4, Objective.MIN_BOTTLENECK, 0.1, 2);
    }
}
