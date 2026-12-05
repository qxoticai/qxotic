package com.qxotic.jinfer.stablehlo.program;

import com.qxotic.jinfer.stablehlo.program.ProgramManifest.Slot;
import com.qxotic.jinfer.stablehlo.runtime.HloRunner;
import com.qxotic.jota.stablehlo.type.TensorType;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Checkpoints of a pure-attention model's runner in the layout of jinfer's KV-only checkpoint
 * codecs (e.g. {@code Qwen3CheckpointCodec}): for each layer in order, its K rows then its V rows
 * {@code [from, to)}, in the cache's encoding (f16). The state slots are {@code <layer>key_cache}
 * and {@code <layer>value_cache}, {@code [Ctx, kvDim]}, as {@link LlmProgram} exporters declare
 * them; nothing else is carried across positions.
 */
public final class KvCheckpoints {

    private final List<String> layers;

    /**
     * {@code layers}: each layer's slot-name prefix, in the codec's order (e.g. {@code blk.0.}).
     */
    public KvCheckpoints(List<String> layers) {
        this.layers = List.copyOf(layers);
    }

    /** {@code blk.0.} … {@code blk.<n−1>.}. */
    public static KvCheckpoints ofLayers(int n) {
        String[] p = new String[n];
        for (int i = 0; i < n; i++) {
            p[i] = "blk." + i + ".";
        }
        return new KvCheckpoints(List.of(p));
    }

    /** Bytes of a checkpoint spanning {@code positions} in {@code runner}'s program. */
    public long byteSize(HloRunner runner, int positions) {
        long perPosition = 0;
        Map<String, Slot> slots = slots(runner);
        for (String l : layers) {
            for (String cache : new String[] {"key_cache", "value_cache"}) {
                perPosition += rowBytes(slots.get(l + cache));
            }
        }
        return Math.multiplyExact(positions, perPosition);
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
        if (blob.byteSize() != byteSize(r, to - from)) {
            throw new IllegalArgumentException(
                    "checkpoint bytes " + blob.byteSize() + " != " + byteSize(r, to - from));
        }
        Map<String, Integer> index = new HashMap<>();
        List<Slot> state = r.manifest().state();
        for (int i = 0; i < state.size(); i++) {
            index.put(state.get(i).name(), i);
        }
        long offset = 0;
        try (Arena arena = Arena.ofConfined()) {
            for (String l : layers) {
                for (String cache : new String[] {"key_cache", "value_cache"}) {
                    Integer i = index.get(l + cache);
                    if (i == null) {
                        throw new IllegalArgumentException("no state slot " + l + cache);
                    }
                    long row = rowBytes(state.get(i));
                    long span = (to - from) * row;
                    MemorySegment data = r.readState(i, arena);
                    MemorySegment rows = data.asSlice(from * row, span);
                    if (capture) {
                        blob.asSlice(offset, span).copyFrom(rows);
                    } else {
                        rows.copyFrom(blob.asSlice(offset, span));
                        r.writeState(i, data);
                    }
                    offset += span;
                }
            }
        }
    }

    private static Map<String, Slot> slots(HloRunner r) {
        Map<String, Slot> m = new HashMap<>();
        for (Slot s : r.manifest().state()) {
            m.put(s.name(), s);
        }
        return m;
    }

    /** Bytes of one position of a {@code [Ctx, kvDim]} cache slot. */
    private static long rowBytes(Slot s) {
        TensorType t = s.type();
        return t.numElements() / t.dim(0) * elementBytes(t);
    }

    private static long elementBytes(TensorType t) {
        return com.qxotic.jinfer.stablehlo.runtime.HostData.byteSize(t.elementType());
    }
}
