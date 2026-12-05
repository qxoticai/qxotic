package com.qxotic.jota.distributed.transport;

import com.qxotic.jota.memory.MemoryView;
import java.nio.ByteBuffer;

/**
 * Sends frames to the next rank. Blocks when the receiver is {@code queueDepth} behind. The header
 * is the remaining bytes of {@code header} (its position is left unchanged); the payload size is
 * the size of {@code payload}.
 */
public interface OutboundChannel extends AutoCloseable {

    int toRank();

    /**
     * Sends a frame whose payload is the bytes of {@code payload}, a dense row-major view backed by
     * a {@link java.lang.foreign.MemorySegment} or a primitive array.
     *
     * @param type see {@link Frame#type()}
     */
    void send(int type, ByteBuffer header, MemoryView<?> payload);

    /** Sends a frame whose payload is {@code payload}. */
    void send(int type, ByteBuffer header, byte[] payload);

    @Override
    void close();
}
