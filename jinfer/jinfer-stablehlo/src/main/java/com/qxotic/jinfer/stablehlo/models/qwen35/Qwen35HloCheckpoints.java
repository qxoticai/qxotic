package com.qxotic.jinfer.stablehlo.models.qwen35;

import com.qxotic.jinfer.models.qwen35.Qwen35;
import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Plan §8.4: checkpoints of an {@link HloRunner} running a {@link Qwen35HloExporter} program, in
 * the byte layout of jinfer's own Qwen3.5 checkpoint codec ({@code Qwen35.checkpointCodec()}), so a
 * checkpoint moves either way between the Java model and any backend: prefill on XLA and continue
 * in Java, or restore a prompt cache entry into a runner.
 *
 * <p>Layout for a span {@code [from, to)}: for each full-attention layer, its K rows then its V
 * rows {@code [from, to)} (f16); for each Gated DeltaNet layer, its recurrent state then its conv
 * state (f32); with an MTP layer, the MTP hidden row (f32); the M-RoPE delta (i32).
 *
 * <p>The program exports the trunk only (no MTP, no media): capture writes zeros for the MTP
 * layer's rows and hidden row and a 0 RoPE delta; restore skips the MTP parts and refuses a
 * non-zero RoPE delta (positions shifted by media, which the program does not model).
 */
public final class Qwen35HloCheckpoints {

    private final Qwen35.Configuration c;
    private final int kvDim, recurrentFloats, convFloats, storedLayers;
    private final boolean mtp;

    public Qwen35HloCheckpoints(Qwen35.Configuration c) {
        this.c = c;
        this.kvDim = c.numberOfKeyValueHeads() * c.headSize();
        int headVDim = c.ssmInnerSize() / c.ssmTimeStepRank();
        int convChannels = c.ssmInnerSize() + 2 * c.ssmGroupCount() * c.ssmStateSize();
        this.recurrentFloats = c.ssmTimeStepRank() * headVDim * headVDim;
        this.convFloats = Math.max(c.ssmConvKernel() - 1, 0) * convChannels;
        this.storedLayers = c.numberOfLayers() + c.nextnPredictLayers();
        this.mtp = c.nextnPredictLayers() == 1;
    }

    /** Bytes of a checkpoint spanning {@code positions} (as the Java codec's {@code byteSize}). */
    public long byteSize(int positions) {
        long perPosition = 0, residue = 0;
        for (int l = 0; l < storedLayers; l++) {
            if (c.isFullAttention()[l]) {
                perPosition += 2L * Short.BYTES * kvDim;
            } else {
                residue += (long) (recurrentFloats + convFloats) * Float.BYTES;
            }
        }
        if (mtp) {
            residue += (long) c.embeddingLength() * Float.BYTES;
        }
        return Math.addExact(Math.multiplyExact(positions, perPosition), residue + Integer.BYTES);
    }

    /** Captures {@code [from, to)} from {@code runner}, positioned at {@code to}. */
    public void capture(HloRunner runner, int from, int to, MemorySegment blob) {
        if (runner.position() != to) {
            throw new IllegalStateException(
                    "runner position " + runner.position() + " != checkpoint endpoint " + to);
        }
        transfer(runner, from, to, blob, true);
    }

    /**
     * Restores {@code [from, to)} into {@code runner} without moving it: pair with {@link
     * HloRunner#resumeAt}.
     */
    public void restore(HloRunner runner, int from, int to, MemorySegment blob) {
        transfer(runner, from, to, blob, false);
    }

    private void transfer(HloRunner r, int from, int to, MemorySegment blob, boolean capture) {
        if (from < 0 || from > to || to > r.manifest().contextCapacity()) {
            throw new IllegalArgumentException(
                    "span [" + from + "," + to + ") outside " + r.manifest().contextCapacity());
        }
        if (blob.byteSize() != byteSize(to - from)) {
            throw new IllegalArgumentException(
                    "checkpoint bytes " + blob.byteSize() + " != " + byteSize(to - from));
        }
        Map<String, Integer> index = new HashMap<>();
        List<Slot> slots = r.manifest().state();
        for (int i = 0; i < slots.size(); i++) {
            index.put(slots.get(i).name(), i);
        }
        long rowBytes = (long) kvDim * Short.BYTES;
        long spanBytes = (to - from) * rowBytes;
        long offset = 0;
        try (Arena arena = Arena.ofConfined()) {
            for (int l = 0; l < storedLayers; l++) {
                if (!c.isFullAttention()[l]) {
                    continue;
                }
                for (String cache : new String[] {"key_cache", "value_cache"}) {
                    if (l >= c.numberOfLayers()) { // MTP layer: not exported
                        if (capture) {
                            blob.asSlice(offset, spanBytes).fill((byte) 0);
                        }
                    } else {
                        int i = index.get("blk." + l + "." + cache);
                        MemorySegment data = r.readState(i, arena);
                        MemorySegment rows = data.asSlice(from * rowBytes, spanBytes);
                        if (capture) {
                            blob.asSlice(offset, spanBytes).copyFrom(rows);
                        } else {
                            rows.copyFrom(blob.asSlice(offset, spanBytes));
                            r.writeState(i, data);
                        }
                    }
                    offset += spanBytes;
                }
            }
            for (int l = 0; l < storedLayers; l++) {
                if (c.isFullAttention()[l]) {
                    continue;
                }
                offset =
                        whole(
                                r,
                                index,
                                l,
                                "recurrent_state",
                                recurrentFloats,
                                blob,
                                offset,
                                capture,
                                arena);
                offset = whole(r, index, l, "conv_state", convFloats, blob, offset, capture, arena);
            }
        }
        if (mtp) {
            long bytes = (long) c.embeddingLength() * Float.BYTES;
            if (capture) {
                blob.asSlice(offset, bytes).fill((byte) 0);
            }
            offset += bytes;
        }
        if (capture) {
            blob.set(ValueLayout.JAVA_INT_UNALIGNED, offset, 0);
        } else if (blob.get(ValueLayout.JAVA_INT_UNALIGNED, offset) != 0) {
            throw new UnsupportedOperationException(
                    "checkpoint has an M-RoPE delta (media positions): not exported");
        }
    }

    /** A whole f32 state slot of layer {@code l} ({@code floats} of them) ↔ the blob. */
    private long whole(
            HloRunner r,
            Map<String, Integer> index,
            int l,
            String name,
            int floats,
            MemorySegment blob,
            long offset,
            boolean capture,
            Arena arena) {
        long bytes = (long) floats * Float.BYTES;
        if (l >= c.numberOfLayers()) {
            if (capture) {
                blob.asSlice(offset, bytes).fill((byte) 0);
            }
            return offset + bytes;
        }
        int i = index.get("blk." + l + "." + name);
        if (capture) {
            blob.asSlice(offset, bytes).copyFrom(r.readState(i, arena));
        } else {
            r.writeState(i, blob.asSlice(offset, bytes));
        }
        return offset + bytes;
    }
}
