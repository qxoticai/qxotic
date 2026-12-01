package com.qxotic.jinfer.distributed;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import com.qxotic.jota.distributed.inprocess.InProcessNetwork;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.ring.RingDriver;
import com.qxotic.jota.distributed.transport.Transport;
import com.qxotic.jota.memory.MemoryView;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

/** A synthetic Llama served by a driver and {@code workers} stages, all threads of this JVM. */
final class InProcessRing implements AutoCloseable {

    final DistributedLlama model;
    final RingDriver driver;
    private final List<CompletableFuture<Void>> workers = new ArrayList<>();
    private final List<Transport> workerTransports = new ArrayList<>();

    InProcessRing(SyntheticLlama synthetic, int workers, PlanOptions options) {
        DistributedSettings settings =
                DistributedSettings.defaults()
                        .withMode("inproc")
                        .withMemory(1L << 30, 0); // every rank reports 1 GiB
        int world = workers + 1;
        List<PeerAddress> peers = new ArrayList<>();
        for (int i = 0; i < world; i++) {
            peers.add(new PeerAddress(i, "inproc", 0));
        }
        InProcessNetwork network = InProcessNetwork.named("test-" + UUID.randomUUID());
        for (int rank = 1; rank < world; rank++) {
            Transport t = network.open(new LocalIdentity(rank, peers), settings.transportOptions());
            workerTransports.add(t);
            this.workers.add(
                    CompletableFuture.runAsync(
                            () -> {
                                try (LlamaStageKernels kernels =
                                        new LlamaStageKernels(
                                                synthetic.config,
                                                synthetic.rope,
                                                synthetic.tensors.keySet())) {
                                    LlamaRing.serveWorker(
                                            t,
                                            synthetic.program(),
                                            names -> {
                                                Map<String, MemoryView<?>> map = new HashMap<>();
                                                for (String n : names) {
                                                    map.put(n, synthetic.tensors.get(n));
                                                }
                                                return map;
                                            },
                                            kernels.registry(),
                                            settings);
                                }
                            },
                            r -> Thread.ofPlatform().daemon().start(r)));
        }
        Transport t = network.open(new LocalIdentity(0, peers), settings.transportOptions());
        this.driver = LlamaRing.startDriver(t, synthetic.program(), options, settings);
        this.model =
                new DistributedLlama(synthetic.config, null, synthetic.driverWeights(), driver);
    }

    /** Closes the transport of worker {@code rank} (1-based), as if its pod were lost. */
    void killWorker(int rank) {
        workerTransports.get(rank - 1).close();
    }

    /** Waits for the workers after a shutdown; the first failure, or null. */
    Throwable awaitWorkers() {
        for (CompletableFuture<Void> w : workers) {
            try {
                w.get(30, TimeUnit.SECONDS);
            } catch (Exception e) {
                return e.getCause() != null ? e.getCause() : e;
            }
        }
        return null;
    }

    @Override
    public void close() {
        driver.close();
    }
}
