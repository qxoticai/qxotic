package com.qxotic.jota.distributed.transport;

import com.qxotic.jota.memory.MemoryView;

/**
 * Receives frames from the previous rank, header first so the receiver can choose where the payload
 * goes. After {@link #next()}, exactly one of {@link #readPayload}, {@link #readPayloadBytes} or
 * {@link #skipPayload} must be called before the next {@link #next()}.
 */
public interface InboundChannel extends AutoCloseable {

    int fromRank();

    /**
     * Blocks for the next frame of the layer above (the transport's own frames are consumed).
     *
     * @throws ChannelClosedException when the sender closed the channel or the link broke
     */
    Frame next();

    /** Reads the payload into {@code destination} (dense row-major, exactly the payload size). */
    void readPayload(MemoryView<?> destination);

    byte[] readPayloadBytes();

    void skipPayload();

    @Override
    void close();
}
