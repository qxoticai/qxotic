package com.qxotic.jinfer.distributed;

import static com.qxotic.jinfer.distributed.DistributedLlamaTest.assertClose;
import static org.junit.jupiter.api.Assertions.assertEquals;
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
import com.qxotic.jota.distributed.ring.RingDriver;
import com.qxotic.jota.distributed.topology.StaticTopologyProvider;
import java.lang.foreign.Arena;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Three processes on localhost, as on three nodes: two worker JVMs run {@link
 * DistributedWorkerMain} on the same GGUF (static topology), this JVM is rank 0.
 */
class MultiProcessTest {

    @Test
    void twoWorkerProcessesServeTheModel(@TempDir Path dir) throws Exception {
        Path file = dir.resolve("model.gguf");
        List<PeerAddress> peers = GgufTcpRingTest.loopbackPeers(3);
        String peerList =
                peers.stream().map(p -> p.host() + ":" + p.port()).collect(Collectors.joining(","));
        List<Process> workers = new ArrayList<>();
        try (SyntheticLlama synthetic =
                        new SyntheticLlama(SyntheticLlama.config(6), true, false, 31);
                Arena arena = Arena.ofShared()) {
            synthetic.writeGguf(file);
            for (int rank = 1; rank < 3; rank++) {
                workers.add(
                        new ProcessBuilder(
                                        Path.of(System.getProperty("java.home"), "bin", "java")
                                                .toString(),
                                        "--add-modules",
                                        "jdk.incubator.vector",
                                        "--enable-native-access=ALL-UNNAMED",
                                        "-cp",
                                        System.getProperty("java.class.path"),
                                        "-D" + StaticTopologyProvider.RANK + "=" + rank,
                                        "-D" + StaticTopologyProvider.PEERS + "=" + peerList,
                                        "-D" + DistributedSettings.NODE_MEMORY + "=1073741824",
                                        "-D" + DistributedSettings.RESERVED + "=0",
                                        "-D" + DistributedSettings.TOKEN + "=t0k3n",
                                        DistributedWorkerMain.class.getName(),
                                        "--model",
                                        file.toString(),
                                        "--once")
                                .redirectErrorStream(true)
                                .redirectOutput(dir.resolve("worker-" + rank + ".log").toFile())
                                .start());
            }
            DistributedSettings settings =
                    DistributedSettings.defaults()
                            .withMode("tcp")
                            .withMemory(1L << 30, 0)
                            .withSharedToken("t0k3n");
            try (FileChannel channel = FileChannel.open(file, StandardOpenOption.READ)) {
                GGUF gguf = ModelLoader.readGguf(channel, file.toString());
                LlamaCheckpoint checkpoint = LlamaCheckpoint.read(gguf);
                Llama reference = Llama.loadModel(channel, gguf, arena, synthetic.tokenizer());
                RingDriver driver =
                        LlamaRing.startDriver(
                                LlamaRing.tcp(new LocalIdentity(0, peers), settings),
                                checkpoint.program(),
                                new PlanOptions(128, 1, 8, Objective.MIN_BOTTLENECK, 0.1, 2),
                                settings);
                try {
                    DistributedLlama model =
                            new DistributedLlama(
                                    checkpoint.configuration(),
                                    synthetic.tokenizer(),
                                    checkpoint.driverWeights(new GgufWeights(channel, gguf, arena)),
                                    driver);
                    int[] prompt = {4, 8, 15, 16, 23, 42};
                    try (Llama.State e = reference.newState(128, 8);
                            DistributedLlama.State a = model.newState(128, 8)) {
                        reference.ingest(e, Batch.prefill(prompt));
                        model.ingest(a, Batch.prefill(prompt));
                        for (int step = 0; step < 4; step++) {
                            assertClose(
                                    floats(reference.logits(e, 0)),
                                    floats(model.logits(a, 0)),
                                    "step " + step);
                            reference.ingest(e, Batch.step(step + 1));
                            model.ingest(a, Batch.step(step + 1));
                        }
                    }
                } finally {
                    driver.close();
                }
            }
            for (Process p : workers) {
                assertTrue(p.waitFor(30, TimeUnit.SECONDS), "a worker did not stop");
                assertEquals(0, p.exitValue(), "worker exit status");
            }
        } finally {
            workers.forEach(Process::destroyForcibly);
        }
    }

    private static float[] floats(com.qxotic.jota.memory.MemoryView<?> view) {
        return Views.toFloatArray(Views.castToSegmentBacked(view, "logits"), "logits");
    }
}
