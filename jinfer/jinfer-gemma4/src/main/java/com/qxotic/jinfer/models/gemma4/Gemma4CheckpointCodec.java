package com.qxotic.jinfer.models.gemma4;

import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.kernels.KvTransfer;
import java.lang.foreign.MemorySegment;

/**
 * Gemma 4 resume-state codec (E2B/A4B shapes): only own-KV layers are serialized - the shared tail
 * layers reuse earlier rings and carry no state.
 */
final class Gemma4CheckpointCodec extends CheckpointCodec<Gemma4.State> {

    private final Gemma4.Configuration config;
    private final long bytesPerPosition;

    Gemma4CheckpointCodec(Gemma4.Configuration config) {
        this.config = config;
        bytesPerPosition = KvTransfer.kvRowBytes(config.ownKvLayers(), config::kvDim);
    }

    @Override
    protected long sizeOf(int positions) {
        return Math.multiplyExact((long) positions, bytesPerPosition);
    }

    @Override
    protected void transfer(
            Gemma4.State state, int from, int to, MemorySegment blob, boolean capture) {
        KvTransfer.transferSwaLayers(
                state.keyCache,
                state.valueCache,
                config.ownKvLayers(),
                layer -> config.isSwa()[layer],
                config.slidingWindow(),
                from,
                to,
                config::kvDim,
                blob,
                0L,
                capture);
    }
}
