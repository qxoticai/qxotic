package com.qxotic.jinfer.models.llama;

import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.kernels.KvTransfer;
import java.lang.foreign.MemorySegment;

/**
 * Granite resume-state codec: uniform full attention, per-position K/V rows at absolute offsets
 * (linear indexing, no ring, no recurrent residue), so every block is a resume point.
 */
final class GraniteCheckpointCodec extends CheckpointCodec<Granite.State> {

    private final int layers;
    private final int kvDim;
    private final long bytesPerPosition;

    GraniteCheckpointCodec(Granite.Configuration config) {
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
            Granite.State state, int from, int to, MemorySegment blob, boolean capture) {
        KvTransfer.transferFullLayers(
                state.keyCache, state.valueCache, layers, from, to, kvDim, blob, 0L, capture);
    }
}
