package com.qxotic.jinfer.distributed;

import com.qxotic.jinfer.Arenas;
import com.qxotic.jinfer.Batch;
import com.qxotic.jinfer.ContextState;
import com.qxotic.jinfer.LanguageModel;
import com.qxotic.jinfer.Views;
import com.qxotic.jinfer.models.llama.Llama;
import com.qxotic.jinfer.models.llama.LlamaLayers;
import com.qxotic.jota.DataType;
import com.qxotic.jota.Device;
import com.qxotic.jota.Layout;
import com.qxotic.jota.Shape;
import com.qxotic.jota.distributed.program.DimBindings;
import com.qxotic.jota.distributed.session.DistributedException;
import com.qxotic.jota.distributed.session.DistributedSession;
import com.qxotic.jota.distributed.session.MicroBatch;
import com.qxotic.jota.distributed.session.RemoteSequence;
import com.qxotic.jota.distributed.session.StageFailedException;
import com.qxotic.jota.memory.Memory;
import com.qxotic.jota.memory.MemoryArena;
import com.qxotic.jota.memory.MemoryView;
import com.qxotic.toknroll.Tokenizer;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.util.Arrays;
import java.util.Objects;

/**
 * A Llama-family model whose layers run on other ranks: rank 0 (this object) embeds tokens, sends
 * the residual rows around the ring, and applies final norm and head to the rows that come back.
 *
 * <p>Same contract as {@link Llama}: {@link #ingest} validates as it does and advances the state;
 * {@link #logits} answers for any retained output. The last layer's lazy tail runs on the last
 * worker, for the queried rows only ({@code Outputs.LAST}: one row, {@code ALL}: every row), so the
 * ring returns {@code dim} floats per output, never the vocabulary. A batch larger than the plan's
 * {@code maxTokens} is cut into micro-batches that travel the ring back to back (stage k computes
 * chunk i while stage k+1 computes chunk i-1).
 *
 * <p>Each state holds one remote sequence (its K/V caches on every worker): closing the state frees
 * them. The plan's {@code maxSequences} bounds how many states may be open at once.
 *
 * <p>Failures are terminal for the session: the call that meets a lost or silent stage throws a
 * {@link com.qxotic.jota.distributed.session.StageFailedException} naming the rank (a silent link
 * is detected after five heartbeat intervals); every later {@link #ingest} or {@link #newState}
 * fails fast with the same cause; every state is unusable, {@code close()} stays safe. Over TCP the
 * session then rebuilds its ring by itself ({@link RecoveringSession}): new states work again,
 * states opened before the failure stay failed (their K/V was on the lost ring).
 */
public final class DistributedLlama
        implements LanguageModel<
                Llama.Configuration, DistributedLlama.Weights, DistributedLlama.State> {

    /** The weights rank 0 holds: embedding, final norm, classifier (may be the embedding). */
    public record Weights(
            MemoryView<MemorySegment> tokenEmbeddings,
            MemoryView<MemorySegment> finalNorm,
            MemoryView<MemorySegment> wcls) {
        public Weights {
            Objects.requireNonNull(tokenEmbeddings, "tokenEmbeddings");
            Objects.requireNonNull(finalNorm, "finalNorm");
            Objects.requireNonNull(wcls, "wcls");
        }
    }

    private final Llama.Configuration configuration;
    private final Tokenizer tokenizer;
    private final Weights weights;
    private final DistributedSession session;
    private final int maxTokens;

    public DistributedLlama(
            Llama.Configuration configuration,
            Tokenizer tokenizer,
            Weights weights,
            DistributedSession session) {
        this.session = Objects.requireNonNull(session, "session");
        this.configuration =
                plannedContext(
                        Objects.requireNonNull(configuration, "configuration"),
                        session.program().options().contextCapacity());
        this.tokenizer = tokenizer;
        this.weights = Objects.requireNonNull(weights, "weights");
        this.maxTokens = session.program().options().maxTokens();
        long dim = configuration.embeddingLength();
        if (session.inputActivation().shape().resolve(dims(1, 1)).size() != dim
                || session.outputActivation().shape().resolve(dims(1, 1)).size() != dim) {
            throw new IllegalArgumentException(
                    "the session's ring activations are not rows of " + dim + " floats");
        }
    }

    private static DimBindings dims(long tokens, long outputs) {
        return new DimBindings(tokens, outputs, 0, 1);
    }

    @Override
    public Llama.Configuration configuration() {
        return configuration;
    }

    /**
     * The checkpoint's configuration with {@code maxContextLength} lowered to the K/V rows the
     * workers were planned for: jinfer sizes a state from it ({@code min(4096, maximum)} by
     * default), so a server never opens a state the ring cannot hold. Only bounds read it.
     */
    static Llama.Configuration plannedContext(Llama.Configuration c, int planned) {
        if (planned >= c.maxContextLength()) {
            return c;
        }
        return c.withMaxContextLength(planned);
    }

    @Override
    public Weights weights() {
        return weights;
    }

    public Tokenizer tokenizer() {
        return tokenizer;
    }

    /** The ring this model runs on. */
    public DistributedSession session() {
        return session;
    }

    @Override
    public State newState(int contextCapacity, int batchCapacity) {
        MemoryArena<MemorySegment> arena = Arenas.newCrossThreadMemoryArena();
        try {
            return new State(this, contextCapacity, batchCapacity, arena, true);
        } catch (RuntimeException | Error failure) {
            Arenas.close(arena);
            throw failure;
        }
    }

    @Override
    public State newState(
            int contextCapacity, int batchCapacity, MemoryArena<MemorySegment> arena) {
        return new State(this, contextCapacity, batchCapacity, arena, false);
    }

    @Override
    public void ingest(State s, Batch batch) {
        try {
            s.exclusively(() -> forward(s, batch));
        } catch (DistributedException e) {
            throw lostToRestart(s, e);
        }
        Reference.reachabilityFence(this);
    }

    /**
     * A state opened on a ring that has since been rebuilt fails with its old ring's cause, which
     * reads as a current outage: say instead that this conversation's context is gone.
     */
    private DistributedException lostToRestart(State s, DistributedException e) {
        long now = session.generation();
        if (now <= s.generation) {
            return e;
        }
        return StageFailedException.withMessage(
                e instanceof StageFailedException f ? f.rank() : 0,
                "the pipeline restarted (generation "
                        + now
                        + "); this conversation's context was lost",
                e);
    }

    private void forward(State s, Batch batch) {
        int n = batch.count();
        if (n <= 0) throw new IllegalArgumentException("Llama token batch must not be empty");
        if (n > s.batchCapacity()) {
            throw new IllegalArgumentException(
                    "batch " + n + " exceeds batchCapacity " + s.batchCapacity());
        }
        int from = s.position();
        if (from + n > s.contextCapacity()) {
            throw new IllegalArgumentException(
                    "ingest of "
                            + n
                            + " at position "
                            + from
                            + " exceeds contextCapacity "
                            + s.contextCapacity());
        }
        int[] ids =
                switch (batch.input()) {
                    case Batch.Input.Tokens t -> t.ids();
                    case Batch.Input.Sequences seq ->
                            throw new UnsupportedOperationException(
                                    "Llama is generative: packed sequences (batched embedding) not"
                                            + " supported");
                    case Batch.Input.Embeddings ignored ->
                            throw new UnsupportedOperationException(
                                    "Llama is text-only: embedding input is not supported");
                };
        for (int id : ids)
            if (id < 0 || id >= configuration.vocabularySize())
                throw new IllegalArgumentException(
                        "token id " + id + " outside [0," + configuration.vocabularySize() + ")");
        s.requireUsable();
        boolean all = batch.outputs() == Batch.Outputs.ALL;
        int outputs = all ? n : 1;
        s.reserveFinished(outputs);
        s.finishedRows = 0; // the previous batch's rows are gone, whatever happens next
        int dim = configuration.embeddingLength();

        // submit every chunk, then collect: the ring overlaps them
        int chunks = 0;
        int row = 0;
        try {
            for (int off = 0; off < n; off += maxTokens) {
                int c = Math.min(maxTokens, n - off);
                int o = all ? c : (off + c == n ? 1 : 0);
                int[] chunk = off == 0 && c == n ? ids : Arrays.copyOfRange(ids, off, off + c);
                LlamaLayers.embed(configuration, weights.tokenEmbeddings(), chunk, c, s.embedded);
                s.sequence.submit(rows(s.embedded, 0, c, dim), new MicroBatch(from + off, c, o));
                chunks++;
            }
            for (int i = 0; i < chunks; i++) {
                int o =
                        s.sequence
                                .receive(rows(s.finished, row, nextOutputs(all, n, i), dim))
                                .outputs();
                row += o;
            }
        } catch (RuntimeException | Error e) {
            if (chunks > 0 && session.isHealthy()) {
                // results still in flight would be read by the next ingest as its own, and the
                // workers' K/V may hold part of this batch: the sequence cannot be trusted again
                // (a failed ring needs nothing: every later call fails with its cause)
                s.markBroken(e);
            }
            throw e;
        }
        if (row != outputs) {
            throw new DistributedException(
                    "the ring returned " + row + " finished rows, expected " + outputs);
        }
        s.finishedRows = outputs;
        s.advance(batch);
    }

    /** Outputs of chunk {@code i}: as many as its rows for ALL, else 1 for the last chunk. */
    private int nextOutputs(boolean all, int n, int i) {
        int off = i * maxTokens;
        int c = Math.min(maxTokens, n - off);
        return all ? c : (off + c == n ? 1 : 0);
    }

    /** {@code rows} rows of a {@code [*, dim]} F32 buffer from row {@code first}, dense. */
    private static MemoryView<MemorySegment> rows(
            MemoryView<MemorySegment> buffer, int first, int rows, int dim) {
        return MemoryView.of(
                buffer.memory(),
                buffer.byteOffset() + (long) first * dim * Float.BYTES,
                DataType.FP32,
                Layout.rowMajor(Shape.flat(rows, dim)));
    }

    @Override
    public MemoryView<?> logits(State s, int output) {
        MemoryView<?> result = s.exclusively(() -> projectLogits(s, output));
        Reference.reachabilityFence(this);
        return result;
    }

    private MemoryView<?> projectLogits(State s, int output) {
        s.requireBuffers();
        if (output < 0 || output >= s.outputCount() || output >= s.finishedRows)
            throw new IllegalArgumentException("output " + output + " outside retained outputs");
        LlamaLayers.head(
                configuration,
                weights.finalNorm(),
                weights.wcls(),
                s.finished,
                (long) output * configuration.embeddingLength(),
                s.normed,
                s.logits);
        return s.logits;
    }

    /**
     * Bookkeeping and rank-0 buffers of one sequence; its K/V caches live on the workers, under
     * {@link #remoteSequence()}.
     */
    public static final class State extends ContextState {

        private final RemoteSequence sequence;
        private final int dim;
        private final MemoryArena<MemorySegment> buffers;

        /** Embedded rows of the micro-batch being sent, {@code [maxTokens, dim]}. */
        final MemoryView<MemorySegment> embedded;

        /** Finished last-layer rows of the last batch's outputs, {@code [≥ outputs, dim]}. */
        MemoryView<MemorySegment> finished;

        final MemoryView<MemorySegment> normed;
        final MemoryView<MemorySegment> logits;
        int finishedRows;

        /** Why an ingest failed with micro-batches in flight; the sequence is then closed. */
        private Throwable broken;

        /** The session's ring generation when this state's remote sequence was opened. */
        final long generation;

        State(
                DistributedLlama model,
                int contextCapacity,
                int batchCapacity,
                MemoryArena<MemorySegment> arena,
                boolean ownsArena) {
            this(
                    model,
                    contextCapacity,
                    batchCapacity,
                    open(model, contextCapacity, batchCapacity, arena),
                    arena,
                    ownsArena);
        }

        private State(
                DistributedLlama model,
                int contextCapacity,
                int batchCapacity,
                RemoteSequence sequence,
                MemoryArena<MemorySegment> arena,
                boolean ownsArena) {
            // ContextState owns the wrapper whatever owns the buffers: close() (or the state's
            // collection) closes it, which frees the remote sequence and, if owned, the arena
            super(
                    contextCapacity,
                    batchCapacity,
                    new SequenceArena(arena, sequence, ownsArena),
                    true);
            this.sequence = sequence;
            this.buffers = arena;
            this.generation = model.session.generation();
            try {
                Llama.Configuration config = model.configuration;
                this.dim = config.embeddingLength();
                this.embedded = Views.allocateF32(arena, model.maxTokens, dim);
                this.finished = Views.allocateF32(arena, 1, dim);
                this.normed = Views.allocateF32(arena, 1, dim);
                this.logits = Views.allocateF32(arena, 1, config.vocabularySize());
            } catch (RuntimeException | Error e) {
                releaseResources(); // closes the sequence, and the arena if owned
                throw e;
            }
        }

        /**
         * Validates everything {@link ContextState}'s constructor checks, then opens the sequence:
         * a failure there would leave the sequence open with nothing to close it.
         */
        private static RemoteSequence open(
                DistributedLlama model,
                int contextCapacity,
                int batchCapacity,
                MemoryArena<MemorySegment> arena) {
            if (batchCapacity <= 0) throw new IllegalArgumentException("batchCapacity must be > 0");
            if (arena == null) throw new IllegalArgumentException("null arena");
            Arenas.requireCrossThread(arena);
            int planned = model.session.program().options().contextCapacity();
            if (contextCapacity > planned) {
                throw new IllegalArgumentException(
                        "contextCapacity "
                                + contextCapacity
                                + " exceeds the "
                                + planned
                                + " tokens the workers were planned for (-D"
                                + DistributedSettings.CONTEXT
                                + ")");
            }
            if (contextCapacity <= 0 || contextCapacity > model.configuration.maxContextLength()) {
                throw new IllegalArgumentException(
                        "contextCapacity "
                                + contextCapacity
                                + " outside [1,"
                                + model.configuration.maxContextLength()
                                + "]");
            }
            return model.session.open();
        }

        /** The sequence whose K/V caches the workers hold for this state. */
        public RemoteSequence remoteSequence() {
            return sequence;
        }

        /**
         * A caller's arena closed before the state: ContextState cannot see it (it watches the
         * wrapper, alive until the state closes), so the model checks.
         */
        void requireBuffers() {
            if (!buffers.isAlive()) {
                throw new IllegalStateException(
                        "the arena backing this state was closed before the state (close your arena"
                                + " last)");
            }
        }

        void requireUsable() {
            requireBuffers();
            if (broken != null) {
                throw new IllegalStateException(
                        "an earlier ingest on this state failed with micro-batches in flight; its"
                                + " context is lost, open a new state",
                        broken);
            }
        }

        void markBroken(Throwable cause) {
            if (broken == null) {
                broken = cause;
                sequence.close();
            }
        }

        void reserveFinished(int rows) {
            if (finished.shape().flatAt(0) < rows) {
                finished = Views.allocateF32(buffers, batchCapacity(), dim);
            }
        }

        private void advance(Batch batch) {
            advanceContext(batch.count(), batch.outputs());
        }

        /**
         * Nothing to clear: a worker attends cache rows {@code [0, startPos + tokens)} only, and
         * rows past the position are overwritten before they are read.
         */
        @Override
        protected void clearHistory() {}
    }

    /**
     * An arena that closes a remote sequence when it closes, and its buffers' arena only if the
     * state owns it. Alive until closed when the buffers are the caller's, so that closing the
     * state frees the sequence even if the caller closed their arena first.
     */
    private static final class SequenceArena implements MemoryArena<MemorySegment> {
        private final MemoryArena<MemorySegment> arena;
        private final RemoteSequence sequence;
        private final boolean ownsArena;
        private volatile boolean closed;

        SequenceArena(
                MemoryArena<MemorySegment> arena, RemoteSequence sequence, boolean ownsArena) {
            this.arena = arena;
            this.sequence = sequence;
            this.ownsArena = ownsArena;
        }

        @Override
        public void close() {
            closed = true;
            try {
                sequence.close();
            } finally {
                if (ownsArena) {
                    Arenas.close(arena);
                }
            }
        }

        @Override
        public boolean isAlive() {
            return !closed && (!ownsArena || arena.isAlive());
        }

        @Override
        public Device device() {
            return arena.device();
        }

        @Override
        public Memory<MemorySegment> allocateMemory(long byteSize, long byteAlignment) {
            return arena.allocateMemory(byteSize, byteAlignment);
        }

        @Override
        public long defaultByteAlignment() {
            return arena.defaultByteAlignment();
        }

        @Override
        public long memoryGranularity() {
            return arena.memoryGranularity();
        }
    }
}
