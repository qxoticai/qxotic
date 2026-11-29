package com.qxotic.jinfer.models.gptoss;

import com.qxotic.jinfer.CheckpointCodec;
import com.qxotic.jinfer.kernels.KvTransfer;
import java.lang.foreign.MemorySegment;

/**
 * gpt-oss attention history: per-position K/V rows, alternating sliding-window/full attention,
 * uniform kvDim, no residue.
 */
final class GptOssCheckpointCodec extends CheckpointCodec<GptOss.State> {

    private final GptOss.Configuration config;
    private final long bytesPerPosition;

    GptOssCheckpointCodec(GptOss.Configuration config) {
        this.config = config;
        bytesPerPosition = KvTransfer.kvRowBytes(config.numberOfLayers(), config.kvDim());
    }

    @Override
    protected long sizeOf(int positions) {
        return Math.multiplyExact((long) positions, bytesPerPosition);
    }

    @Override
    protected void transfer(
            GptOss.State state, int from, int to, MemorySegment blob, boolean capture) {
        KvTransfer.transferSwaLayers(
                state.keyCache,
                state.valueCache,
                config.numberOfLayers(),
                config::isSWA,
                config.slidingWindow(),
                from,
                to,
                config.kvDim(),
                blob,
                0L,
                capture);
    }
}
