package com.qxotic.jinfer.distributed;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.chat.LoadedModel;
import com.qxotic.jinfer.chat.ModelProvider;
import com.qxotic.jinfer.models.llama.LlamaProvider;
import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import com.qxotic.jota.distributed.inprocess.InProcessNetwork;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.ring.RingDriver;
import com.qxotic.jota.distributed.session.DistributedSession;
import com.qxotic.jota.distributed.topology.Topologies;
import com.qxotic.jota.distributed.transport.Transport;
import com.qxotic.toknroll.Tokenizer;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.nio.channels.FileChannel;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;

/**
 * {@link ModelProvider} for Llama-family checkpoints run over a pipeline of ranks. It takes over
 * from the bundled {@code LlamaProvider} only when {@code -Djinfer.distributed} (or {@code
 * JINFER_DISTRIBUTED}) is {@code inproc}, {@code tcp} or {@code kubernetes}; otherwise its priority
 * is the lowest and nothing changes for other users.
 *
 * <p>This process must be rank 0: it starts the ring (waits for every worker, plans, lets each
 * worker load its layers), loads only embedding, final norm and head, and returns a {@link
 * LoadedModel} with the same chat setup as {@code LlamaProvider}. Workers run {@link
 * DistributedWorkerMain} (or, in {@code inproc} mode, threads of this JVM).
 */
public final class DistributedLlamaProvider implements ModelProvider {

    private static final System.Logger LOG =
            System.getLogger(DistributedLlamaProvider.class.getName());

    @Override
    public Set<String> architectures() {
        return LlamaCheckpoint.ARCHITECTURES;
    }

    @Override
    public int priority() {
        try {
            return DistributedSettings.fromSystem().enabled() ? 100 : Integer.MIN_VALUE;
        } catch (RuntimeException misconfigured) {
            // a bad setting must surface at load, not hide the provider
            return 100;
        }
    }

    @Override
    public LoadedModel<?> loadLanguage(
            FileChannel fileChannel,
            GGUF gguf,
            Path path,
            Arena arena,
            Map<String, Path> companions,
            Tokenizer tokenizer)
            throws IOException {
        DistributedSettings settings = DistributedSettings.fromSystem();
        if (!settings.enabled()) {
            throw new IllegalStateException(
                    "the distributed backend is off: set -D" + DistributedSettings.MODE);
        }
        LlamaCheckpoint checkpoint = LlamaCheckpoint.read(gguf);
        Tokenizer tok = tokenizer != null ? tokenizer : checkpoint.loadTokenizer();
        DistributedLlama.Weights weights =
                checkpoint.driverWeights(new GgufWeights(fileChannel, gguf, arena));
        PlanOptions options = settings.planOptions(checkpoint.configuration().maxContextLength());
        // over TCP the ring is rebuilt after a failure (workers outlive their driver); the
        // in-process workers are threads of this JVM and end with it
        DistributedSession session =
                settings.mode().equals("inproc")
                        ? startInProcess(checkpoint, path, options, settings)
                        : new RecoveringSession(() -> startTcp(checkpoint, options, settings));
        LOG.log(System.Logger.Level.INFO, "pipeline plan:\n{0}", session.report());
        Runtime.getRuntime()
                .addShutdownHook(
                        Thread.ofPlatform().unstarted(session::close)); // workers stop with us
        DistributedLlama model =
                new DistributedLlama(checkpoint.configurationFor(tok), tok, weights, session);
        return LlamaProvider.chatModel(model, tok, gguf, fileChannel);
    }

    private static RingDriver startTcp(
            LlamaCheckpoint checkpoint, PlanOptions options, DistributedSettings settings) {
        LocalIdentity identity = Topologies.resolve();
        if (!identity.isDriver()) {
            throw new IllegalStateException(
                    "this process is rank "
                            + identity.rank()
                            + ": only rank 0 loads the model, the others run "
                            + DistributedWorkerMain.class.getName());
        }
        Transport transport = LlamaRing.tcp(identity, settings);
        return LlamaRing.startDriver(transport, checkpoint.program(), options, settings);
    }

    /** Driver plus {@code settings.workers()} worker threads, each loading its own layers. */
    private static RingDriver startInProcess(
            LlamaCheckpoint checkpoint,
            Path path,
            PlanOptions options,
            DistributedSettings settings) {
        int world = settings.workers() + 1;
        List<PeerAddress> peers = new ArrayList<>();
        for (int i = 0; i < world; i++) {
            peers.add(new PeerAddress(i, "inproc", 0));
        }
        InProcessNetwork network = InProcessNetwork.named("jinfer-" + UUID.randomUUID());
        for (int rank = 1; rank < world; rank++) {
            Transport transport =
                    network.open(new LocalIdentity(rank, peers), settings.transportOptions());
            Thread.ofPlatform()
                    .daemon()
                    .name("jinfer-distributed-worker-" + rank)
                    .start(() -> serveInProcess(transport, checkpoint, path, settings));
        }
        Transport driver = network.open(new LocalIdentity(0, peers), settings.transportOptions());
        return LlamaRing.startDriver(driver, checkpoint.program(), options, settings);
    }

    private static void serveInProcess(
            Transport transport,
            LlamaCheckpoint checkpoint,
            Path path,
            DistributedSettings settings) {
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ);
                Arena arena = Arena.ofShared()) {
            LlamaRing.serveWorker(
                    transport,
                    checkpoint,
                    new GgufWeights(channel, checkpoint.gguf(), arena),
                    settings);
        } catch (IOException | RuntimeException e) {
            LOG.log(
                    System.Logger.Level.WARNING,
                    "in-process worker " + transport.identity().rank() + " stopped",
                    e);
        }
    }
}
