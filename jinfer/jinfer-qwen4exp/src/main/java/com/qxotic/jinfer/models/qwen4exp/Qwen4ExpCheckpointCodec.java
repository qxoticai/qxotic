package com.qxotic.jinfer.models.qwen4exp;

import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.kernels.KvTransfer;
import com.qxotic.jota.DataType;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

/**
 * Qwen4 resume state, the three caches of {@code llama_memory_hybrid_idx}.
 *
 * <p>Per position: the K and V rows of every full-attention layer, the indexer row (raw key |
 * pooled key) of every QSA layer, and the cell's 3D position, which the pooled key of a pool that a
 * later batch completes rotates to. Fixed, at the endpoint: every recurrent layer's delta state and
 * conv history, the PLE conv history (the row llama.cpp appends to the PLE layer's recurrent cache,
 * qwen4exp.cpp:161), the n-gram window of the last tokens, and the media RoPE offset.
 *
 * <p>With a draft sidecar attached the draft block's caches travel too, the draft context's own
 * memory in llama.cpp: its K, V and indexer rows per position, and at the endpoint the trunk's wide
 * residual of the last position, which the next draft row pairs with.
 */
final class Qwen4ExpCheckpointCodec extends CheckpointCodec<Qwen4Exp.State> {

    private final Qwen4Exp.Configuration config;
    private final int recurrentFloats, convFloats, pleFloats, windowTokens;
    private final long bytesPerPosition, residueBytes;
    private final boolean mtp, mtpIndexed;

    Qwen4ExpCheckpointCodec(Qwen4Exp.Configuration config, Qwen4Exp.Mtp mtp) {
        this.config = config;
        this.mtp = mtp != null;
        mtpIndexed = mtp != null && mtp.layer().indexK() != null;
        recurrentFloats =
                Math.multiplyExact(
                        config.ssmTimeStepRank(),
                        Math.multiplyExact(config.ssmStateSize(), config.ssmStateSize()));
        convFloats = Math.multiplyExact(config.ssmConvKernel() - 1, config.convChannels());
        pleFloats =
                config.pleLayer() < 0
                        ? 0
                        : Math.multiplyExact(config.pleHistoryRows(), config.wide());
        windowTokens = config.pleLayer() < 0 ? 0 : config.pleNgramSize() - 1;
        long rowBytes = 3L * Integer.BYTES, recurrent = 0;
        for (int layer = 0; layer < config.numberOfLayers(); layer++) {
            if (config.isRecurrent()[layer]) {
                recurrent++;
                continue;
            }
            rowBytes += 2L * Short.BYTES * config.kvDim();
            if (config.compressRatios()[layer] > 0)
                rowBytes += 2L * Short.BYTES * config.indexerKeyLength();
        }
        if (this.mtp) rowBytes += 2L * Short.BYTES * config.kvDim();
        if (mtpIndexed) rowBytes += 2L * Short.BYTES * config.indexerKeyLength();
        bytesPerPosition = rowBytes;
        residueBytes =
                Math.addExact(
                        Math.multiplyExact(
                                Math.addExact(
                                        Math.multiplyExact(
                                                recurrent, (long) recurrentFloats + convFloats),
                                        pleFloats + (this.mtp ? config.wide() : 0)),
                                Float.BYTES),
                        (long) (windowTokens + 1) * Integer.BYTES);
    }

    @Override
    protected long sizeOf(int positions) {
        return Math.addExact(Math.multiplyExact((long) positions, bytesPerPosition), residueBytes);
    }

    @Override
    protected void transfer(
            Qwen4Exp.State state, int from, int to, MemorySegment blob, boolean capture) {
        long offset = 0;
        int positions = to - from;
        long kv = (long) positions * config.kvDim(), kvAt = (long) from * config.kvDim();
        long index = 2L * positions * config.indexerKeyLength();
        long indexAt = 2L * from * config.indexerKeyLength();
        // the slot after the trunk's is the draft block's
        for (int layer = 0; layer <= config.numberOfLayers(); layer++) {
            if (state.keyCache[layer] == null) continue;
            offset += KvTransfer.transfer(state.keyCache[layer], kvAt, blob, offset, kv, capture);
            offset += KvTransfer.transfer(state.valueCache[layer], kvAt, blob, offset, kv, capture);
            if (state.indexCache[layer] != null)
                offset +=
                        KvTransfer.transfer(
                                state.indexCache[layer], indexAt, blob, offset, index, capture);
        }
        offset = ints(state.cellPosition, from * 3, positions * 3, blob, offset, capture);
        for (int layer = 0; layer < config.numberOfLayers(); layer++) {
            if (!config.isRecurrent()[layer]) continue;
            offset +=
                    KvTransfer.transfer(
                            state.recurrentState[layer],
                            DataType.FP32,
                            0,
                            blob,
                            offset,
                            recurrentFloats,
                            capture);
            offset +=
                    KvTransfer.transfer(
                            state.convState[layer],
                            DataType.FP32,
                            0,
                            blob,
                            offset,
                            convFloats,
                            capture);
        }
        if (pleFloats > 0)
            offset +=
                    KvTransfer.transfer(
                            state.pleHistory, DataType.FP32, 0, blob, offset, pleFloats, capture);
        if (mtp)
            offset +=
                    KvTransfer.transfer(
                            state.pendingHidden,
                            DataType.FP32,
                            0,
                            blob,
                            offset,
                            config.wide(),
                            capture);
        offset = ints(state.history, 0, windowTokens, blob, offset, capture);
        if (capture) blob.set(ValueLayout.JAVA_INT_UNALIGNED, offset, state.ropeDelta);
        else state.ropeDelta = blob.get(ValueLayout.JAVA_INT_UNALIGNED, offset);
    }

    private static long ints(
            int[] values, int at, int count, MemorySegment blob, long offset, boolean capture) {
        MemorySegment array = MemorySegment.ofArray(values);
        long bytes = (long) count * Integer.BYTES, arrayAt = (long) at * Integer.BYTES;
        if (capture) MemorySegment.copy(array, arrayAt, blob, offset, bytes);
        else MemorySegment.copy(blob, offset, array, arrayAt, bytes);
        return offset + bytes;
    }
}
