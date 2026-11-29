package com.qxotic.jinfer.models.mellum;

import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.kernels.KvTransfer;
import java.lang.foreign.MemorySegment;

/** Mellum's attention history: per-position FP16 K/V rows of uniform {@code kvDim}, no residue. */
final class MellumCheckpointCodec extends CheckpointCodec<Mellum.State> {
    private final Mellum.Configuration config;
    private final long bytesPerPosition;

    MellumCheckpointCodec(Mellum.Configuration config) {
        this.config = config;
        bytesPerPosition = KvTransfer.kvRowBytes(config.numberOfLayers(), config.kvDim());
    }

    @Override
    protected long sizeOf(int positions) {
        return Math.multiplyExact((long) positions, bytesPerPosition);
    }

    @Override
    protected void transfer(
            Mellum.State state, int from, int to, MemorySegment blob, boolean capture) {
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
