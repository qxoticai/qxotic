package com.qxotic.jinfer.models.nanbeige;

import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.kernels.KvTransfer;
import java.lang.foreign.MemorySegment;

/** Nanbeige's attention history: per-position FP16 K/V rows across every logical loop layer. */
final class NanbeigeCheckpointCodec extends CheckpointCodec<Nanbeige.State> {
    private final int layers;
    private final int kvDim;
    private final long bytesPerPosition;

    NanbeigeCheckpointCodec(Nanbeige.Configuration config) {
        layers = config.numberOfLayers();
        kvDim = config.kvDim();
        bytesPerPosition = KvTransfer.kvRowBytes(layers, kvDim);
    }

    @Override
    protected long sizeOf(int positions) {
        return Math.multiplyExact((long) positions, bytesPerPosition);
    }

    @Override
    protected void transfer(
            Nanbeige.State state, int from, int to, MemorySegment blob, boolean capture) {
        KvTransfer.transferFullLayers(
                state.keyCache, state.valueCache, layers, from, to, kvDim, blob, 0L, capture);
    }
}
