package com.qxotic.jinfer.models.maple;

import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.kernels.KvTransfer;
import java.lang.foreign.MemorySegment;

/** Checkpoint codec for Maple's sliding-window and global F16 KV rows. */
final class MapleCheckpointCodec extends CheckpointCodec<Maple.State> {
    private final Maple.Configuration config;
    private final long bytesPerPosition;

    MapleCheckpointCodec(Maple.Configuration config) {
        this.config = config;
        bytesPerPosition = KvTransfer.kvRowBytes(config.numberOfLayers(), config.kvDim());
    }

    @Override
    protected long sizeOf(int positions) {
        return Math.multiplyExact((long) positions, bytesPerPosition);
    }

    @Override
    protected void transfer(
            Maple.State state, int from, int to, MemorySegment blob, boolean capture) {
        KvTransfer.transferSwaLayers(
                state.keyCache,
                state.valueCache,
                config.numberOfLayers(),
                config::isSliding,
                config.slidingWindow(),
                from,
                to,
                config.kvDim(),
                blob,
                0L,
                capture);
    }
}
