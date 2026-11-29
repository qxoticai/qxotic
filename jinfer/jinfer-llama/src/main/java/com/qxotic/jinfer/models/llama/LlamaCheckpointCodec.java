package com.qxotic.jinfer.models.llama;

import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.kernels.KvTransfer;
import java.lang.foreign.MemorySegment;

final class LlamaCheckpointCodec extends CheckpointCodec<Llama.State> {

    private final int layers;
    private final int kvDim;
    private final long bytesPerPosition;

    LlamaCheckpointCodec(Llama.Configuration config) {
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
            Llama.State state, int from, int to, MemorySegment blob, boolean capture) {
        KvTransfer.transferFullLayers(
                state.keyCache, state.valueCache, layers, from, to, kvDim, blob, 0L, capture);
    }
}
