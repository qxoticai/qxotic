package com.qxotic.jinfer.distributed;

import com.qxotic.format.gguf.GGUF;
import com.qxotic.jinfer.kernels.ModelLoader;
import com.qxotic.jinfer.kernels.RoPE;
import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.session.DistributedException;
import com.qxotic.jota.distributed.session.PlanMismatchException;
import com.qxotic.jota.distributed.topology.Topologies;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.nio.channels.FileChannel;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.function.Supplier;

/**
 * A worker rank (rank ≥ 1) of a distributed jinfer model.
 *
 * <pre>
 * java --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
 *      -cp ... com.qxotic.jinfer.distributed.DistributedWorkerMain --model /models/model.gguf
 * </pre>
 *
 * Rank and peers come from the jota-distributed topology providers ({@code -Djota.distributed.rank}
 * + {@code -Djota.distributed.peers}, {@code JOTA_DIST_RANK} + {@code JOTA_DIST_PEERS}, or a
 * Kubernetes StatefulSet with {@code JOTA_DIST_SERVICE} + {@code JOTA_DIST_WORLD_SIZE}). The model
 * path is {@code --model}, else {@code -Djinfer.distributed.model} / {@code
 * JINFER_DISTRIBUTED_MODEL}.
 *
 * <p>The worker serves one driver after another: when the driver shuts the ring down or a rank
 * fails, it waits for the next driver (a restarted rank 0 pod finds its workers ready). Weights
 * stay loaded when the next plan gives this rank the same tensors ({@link RetainedWeights}). {@code
 * --once} serves a single driver and exits.
 *
 * <p>Exit status, one per cause, each with an {@code ERROR} log line naming it:
 *
 * <ul>
 *   <li>{@value #EXIT_OK}: the driver shut the ring down ({@code --once}), or interrupted;
 *   <li>{@value #EXIT_RING_FAILED}: a rank or a link failed, or the transport could not bind its
 *       port ({@code --once} only; otherwise the worker retries and waits for the next driver);
 *   <li>{@value #EXIT_USAGE}: bad arguments, no usable topology (rank, peers, StatefulSet ordinal),
 *       model missing or not a Llama checkpoint;
 *   <li>{@value #EXIT_PLAN_MISMATCH}: the driver runs another model or ring size ({@code --once}
 *       only; otherwise the worker keeps waiting, as a rolled-out driver may match);
 *   <li>{@value #EXIT_OUT_OF_MEMORY}: out of memory, typically while loading the owned layers:
 *       always fatal, retrying would fail the same way.
 * </ul>
 */
public final class DistributedWorkerMain {

    public static final String MODEL = "jinfer.distributed.model";

    static final int EXIT_OK = 0;
    static final int EXIT_RING_FAILED = 1;
    static final int EXIT_USAGE = 2;
    static final int EXIT_PLAN_MISMATCH = 3;
    static final int EXIT_OUT_OF_MEMORY = 4;

    private static final System.Logger LOG =
            System.getLogger(DistributedWorkerMain.class.getName());

    private DistributedWorkerMain() {}

    public static void main(String[] args) {
        int status;
        try {
            status = start(args);
        } catch (IllegalArgumentException e) {
            LOG.log(System.Logger.Level.ERROR, "usage: " + e.getMessage());
            status = EXIT_USAGE;
        } catch (OutOfMemoryError e) {
            LOG.log(System.Logger.Level.ERROR, outOfMemory(e));
            status = EXIT_OUT_OF_MEMORY;
        } catch (IOException e) {
            LOG.log(System.Logger.Level.ERROR, "cannot read the model: " + e);
            status = EXIT_USAGE;
        }
        if (status != EXIT_OK) {
            System.exit(status);
        }
    }

    private static int start(String[] args) throws IOException {
        Path model = null;
        boolean once = false;
        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--model" -> {
                    if (i + 1 == args.length) {
                        throw new IllegalArgumentException("--model needs a file");
                    }
                    model = Path.of(args[++i]);
                }
                case "--once" -> once = true;
                case "-h", "--help" -> {
                    System.out.println(
                            "usage: DistributedWorkerMain [--model <file.gguf>] [--once]");
                    return EXIT_OK;
                }
                default -> throw new IllegalArgumentException("unknown argument " + args[i]);
            }
        }
        if (model == null) {
            String configured =
                    System.getProperty(MODEL, System.getenv("JINFER_DISTRIBUTED_MODEL"));
            if (configured == null || configured.isBlank()) {
                throw new IllegalArgumentException(
                        "no model: pass --model <file.gguf> or set -D" + MODEL);
            }
            model = Path.of(configured.strip());
        }
        if (!Files.isRegularFile(model)) {
            throw new IllegalArgumentException("model not found: " + model);
        }
        return run(model, DistributedSettings.fromSystem(), once);
    }

    /** Serves drivers until interrupted; returns an exit status. */
    static int run(Path model, DistributedSettings settings, boolean once) throws IOException {
        return run(model, settings, once, Topologies::resolve);
    }

    /** As above with the rank and peers from {@code identities} (tests). */
    static int run(
            Path model,
            DistributedSettings settings,
            boolean once,
            Supplier<LocalIdentity> identities)
            throws IOException {
        try (FileChannel channel = FileChannel.open(model, StandardOpenOption.READ);
                Arena modelArena = Arena.ofShared()) {
            GGUF gguf = ModelLoader.readGguf(channel, model.toString());
            LlamaCheckpoint checkpoint = LlamaCheckpoint.read(gguf);
            LOG.log(
                    System.Logger.Level.INFO,
                    "{0}: {1} layers, fingerprint {2}",
                    model.getFileName(),
                    checkpoint.configuration().numberOfLayers(),
                    checkpoint.fingerprint().digest());
            RoPE.Schedule rope = checkpoint.rope(new GgufWeights(channel, gguf, modelArena));
            try (RetainedWeights weights =
                    new RetainedWeights(
                            (names, arena) -> new GgufWeights(channel, gguf, arena).load(names))) {
                return serve(identities, checkpoint, rope, weights, settings, once);
            }
        }
    }

    /** The driver loop, separate from the model file so tests can run it on any weights. */
    static int serve(
            Supplier<LocalIdentity> identities,
            LlamaCheckpoint checkpoint,
            RoPE.Schedule rope,
            RetainedWeights weights,
            DistributedSettings settings,
            boolean once) {
        Duration backoff = Duration.ofSeconds(1);
        while (!Thread.currentThread().isInterrupted()) {
            LocalIdentity identity;
            try {
                identity = identities.get();
            } catch (IllegalStateException e) {
                // no topology, or a bad HOSTNAME / ordinal / world size: configuration, not a
                // failure a retry would fix
                throw new IllegalArgumentException("no usable topology: " + e.getMessage(), e);
            }
            if (identity.isDriver()) {
                throw new IllegalArgumentException(
                        "rank 0 is the driver: run jinfer (server or chat) with -D"
                                + DistributedSettings.MODE
                                + "=tcp|kubernetes there, workers on ranks 1..N");
            }
            LOG.log(
                    System.Logger.Level.INFO,
                    "rank {0} of {1}: waiting for the driver",
                    identity.rank(),
                    identity.worldSize());
            int loadsBefore = weights.loads();
            try {
                LlamaRing.serveWorker(
                        LlamaRing.tcp(identity, settings), checkpoint, rope, weights, settings);
                LOG.log(
                        System.Logger.Level.INFO,
                        "the driver shut the ring down ({0})",
                        weights.loads() == loadsBefore ? "weights reused" : "weights loaded");
                backoff = Duration.ofSeconds(1);
                if (once) {
                    return EXIT_OK;
                }
            } catch (OutOfMemoryError e) {
                LOG.log(System.Logger.Level.ERROR, outOfMemory(e));
                return EXIT_OUT_OF_MEMORY;
            } catch (UncheckedIOException e) {
                // typically the port still bound by the previous ring: retry like a failed ring
                LOG.log(
                        System.Logger.Level.WARNING,
                        "cannot open the ring transport: " + e.getMessage());
                if (once) {
                    LOG.log(System.Logger.Level.ERROR, "ring failed: " + e.getMessage());
                    return EXIT_RING_FAILED;
                }
                sleep(backoff);
                backoff = next(backoff);
            } catch (DistributedException e) {
                PlanMismatchException mismatch = cause(e, PlanMismatchException.class);
                if (mismatch != null) {
                    LOG.log(
                            System.Logger.Level.ERROR,
                            "plan mismatch, the driver runs another model or ring size: "
                                    + mismatch.getMessage());
                    if (once) {
                        return EXIT_PLAN_MISMATCH;
                    }
                } else {
                    if (once) {
                        LOG.log(System.Logger.Level.ERROR, "ring failed: " + e.getMessage());
                        return EXIT_RING_FAILED;
                    }
                    LOG.log(System.Logger.Level.WARNING, "ring failed: " + e.getMessage());
                }
                sleep(backoff);
                backoff = next(backoff);
            }
        }
        return EXIT_OK;
    }

    private static Duration next(Duration backoff) {
        Duration doubled = backoff.multipliedBy(2);
        return doubled.compareTo(Duration.ofSeconds(30)) > 0 ? Duration.ofSeconds(30) : doubled;
    }

    private static String outOfMemory(OutOfMemoryError e) {
        return "out of memory ("
                + e.getMessage()
                + "): the plan gave this rank more than it holds; raise the pod's memory limit,"
                + " or set -D"
                + DistributedSettings.NODE_MEMORY
                + " lower / -D"
                + DistributedSettings.RESERVED
                + " higher so the planner gives it fewer layers";
    }

    private static <T extends Throwable> T cause(Throwable e, Class<T> type) {
        for (Throwable t = e; t != null; t = t.getCause()) {
            if (type.isInstance(t)) {
                return type.cast(t);
            }
        }
        return null;
    }

    private static void sleep(Duration d) {
        try {
            Thread.sleep(d);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }
}
