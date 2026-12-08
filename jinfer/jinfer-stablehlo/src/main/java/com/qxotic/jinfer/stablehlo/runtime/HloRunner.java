package com.qxotic.jinfer.stablehlo.runtime;

import com.qxotic.jinfer.stablehlo.program.ExportedModel;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.EntryPoint;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.List;

/**
 * Runs an {@link ExportedModel} on a StableHLO backend: weights bound once, state kept by the
 * runner between calls, one {@link #forward} per batch of tokens.
 *
 * <p>{@link #forward} splits a batch over the entry functions of the {@link ProgramManifest}: each
 * step takes as many tokens as one entry can (a padded {@code prefill_T} reads up to {@code T},
 * {@code decode} one), never crossing the context capacity ({@code pos + T ≤ capacity}, padding
 * included); among the entries taking the most tokens, the smallest wins.
 */
public abstract class HloRunner implements AutoCloseable {

    /**
     * Weight data in manifest order: dense row-major in the slot's type, allocated in {@code
     * arena}.
     */
    @FunctionalInterface
    public interface WeightSource {
        MemorySegment load(Slot slot, Arena arena);
    }

    protected final ExportedModel model;
    protected final ProgramManifest manifest;
    private int position;

    protected HloRunner(ExportedModel model) {
        this.model = model;
        this.manifest = model.manifest();
    }

    public ProgramManifest manifest() {
        return manifest;
    }

    /** Tokens read so far (the position of the next one). */
    public int position() {
        return position;
    }

    /**
     * Binds every weight: {@code source} is asked for one slot at a time and its arena is closed
     * once the backend holds the data, so at most one host weight is alive (beyond what the backend
     * keeps).
     */
    public final void bindWeights(WeightSource source) {
        List<Slot> slots = manifest.weights();
        for (int i = 0; i < slots.size(); i++) {
            Slot s = slots.get(i);
            try (Arena arena = Arena.ofShared()) {
                MemorySegment data = source.load(s, arena);
                if (data.byteSize() != HostData.byteSize(s.type())) {
                    throw new IllegalArgumentException(
                            s.name() + ": " + data.byteSize() + " bytes for " + s.type().mlir());
                }
                bindWeight(i, s, data);
            }
        }
    }

    /** Zero state, position 0. */
    public final void reset() {
        resetState();
        position = 0;
    }

    /**
     * Reads {@code tokens} at the current position and returns the logits ({@code [vocab]}) of the
     * last one.
     */
    public final float[] forward(int... tokens) {
        if (tokens.length == 0) {
            throw new IllegalArgumentException("no tokens");
        }
        float[] logits = null;
        int done = 0;
        while (done < tokens.length) {
            int remaining = tokens.length - done;
            EntryPoint best = null;
            int bestTake = 0;
            for (EntryPoint e : manifest.entryPoints()) {
                if (position + e.rows() > manifest.contextCapacity()) {
                    continue;
                }
                int take = e.padded() ? Math.min(remaining, e.rows()) : e.rows();
                if (take > remaining) {
                    continue;
                }
                if (take > bestTake || (take == bestTake && e.rows() < best.rows())) {
                    best = e;
                    bestTake = take;
                }
            }
            if (best == null) {
                throw new IllegalStateException(
                        "no entry reads "
                                + remaining
                                + " more tokens at position "
                                + position
                                + " (capacity "
                                + manifest.contextCapacity()
                                + ")");
            }
            int[] chunk = Arrays.copyOfRange(tokens, done, done + best.rows());
            // padding: token 0, any valid id
            Arrays.fill(chunk, bestTake, chunk.length, 0);
            logits = invoke(best, chunk, position, bestTake);
            position += bestTake;
            done += bestTake;
        }
        return logits;
    }

    /**
     * Moves the cursor to {@code position} without touching the state: after a checkpoint restore
     * ({@code ContextState.resumeAt} of the Java models).
     */
    public final void resumeAt(int position) {
        if (position < 0 || position > manifest.contextCapacity()) {
            throw new IllegalArgumentException(
                    "position " + position + " outside 0.." + manifest.contextCapacity());
        }
        this.position = position;
    }

    /**
     * The bytes of state slot {@code index} (its type, dense row-major), copied into {@code arena}.
     */
    public final MemorySegment readState(int index, Arena arena) {
        MemorySegment data = stateBytes(index, arena);
        long expected = HostData.byteSize(manifest.state().get(index).type());
        if (data.byteSize() != expected) {
            throw new IllegalStateException(
                    "state " + index + ": " + data.byteSize() + " bytes, expected " + expected);
        }
        return data;
    }

    /** Replaces state slot {@code index} with {@code data} (its type, dense row-major). */
    public final void writeState(int index, MemorySegment data) {
        Slot s = manifest.state().get(index);
        if (data.byteSize() != HostData.byteSize(s.type())) {
            throw new IllegalArgumentException(
                    s.name() + ": " + data.byteSize() + " bytes for " + s.type().mlir());
        }
        setState(index, s, data);
    }

    /** The state tensors, in manifest order, widened to f32 (for tests and checkpoints). */
    public abstract List<float[]> state();

    protected abstract MemorySegment stateBytes(int index, Arena arena);

    /** {@code data} is the caller's: copy it. */
    protected abstract void setState(int index, Slot slot, MemorySegment data);

    protected abstract void bindWeight(int index, Slot slot, MemorySegment data);

    protected abstract void resetState();

    /**
     * Calls {@code entry} on {@code tokens} ({@code entry.rows()} of them, the first {@code count}
     * real), advancing the state; returns the logits.
     */
    protected abstract float[] invoke(EntryPoint entry, int[] tokens, int pos, int count);

    @Override
    public abstract void close();
}
