package com.qxotic.jinfer.models.laguna;

import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.kernels.KvTransfer;
import java.lang.foreign.MemorySegment;

/** Checkpoint codec for Laguna's full-attention rows and sliding-window KV rings. */
final class LagunaCheckpointCodec extends CheckpointCodec<Laguna.State> {
    private final Laguna.Configuration config;
    private final long bytesPerPosition;

    LagunaCheckpointCodec(Laguna.Configuration config) {
        this.config = config;
        bytesPerPosition = KvTransfer.kvRowBytes(config.numberOfLayers(), config.kvDim());
    }

    @Override
    protected long sizeOf(int positions) {
        return Math.multiplyExact((long) positions, bytesPerPosition);
    }

    @Override
    protected void transfer(
            Laguna.State state, int from, int to, MemorySegment blob, boolean capture) {
        KvTransfer.transferSwaLayers(
                state.keyCache,
                state.valueCache,
                config.numberOfLayers(),
                layer -> config.isSwa()[layer],
                config.slidingWindow(),
                from,
                to,
                config.kvDim(),
                blob,
                0L,
                capture);
    }
}
