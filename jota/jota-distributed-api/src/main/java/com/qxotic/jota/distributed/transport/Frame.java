package com.qxotic.jota.distributed.transport;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * What a channel delivers: a frame type, an opaque header owned by the layer above, and the size of
 * the payload that follows (read with {@link InboundChannel#readPayload} and friends). The
 * transport knows nothing of what the header means: new fields of the layer above never change the
 * transport.
 *
 * @param type {@link #DATA} or another application type in {@code [1, 255]}; {@link #CONTROL}
 *     frames belong to the transport (heartbeats) and are never delivered
 * @param payloadBytes bytes of the payload following the header
 */
public record Frame(int type, ByteBuffer header, long payloadBytes) {

    /** The transport's own frames (heartbeats): cannot be sent, never delivered. */
    public static final int CONTROL = 0;

    /** A frame of the layer above. */
    public static final int DATA = 1;

    /** Largest opaque header a transport accepts. */
    public static final int MAX_HEADER_BYTES = 1 << 16;

    public Frame {
        checkType(type);
        Objects.requireNonNull(header, "header");
        checkHeader(header.remaining());
        if (payloadBytes < 0) {
            throw new IllegalArgumentException("payloadBytes must be >= 0, got " + payloadBytes);
        }
        header = header.slice().asReadOnlyBuffer();
    }

    /** The header bytes, little-endian, positioned at their start (a fresh view on each call). */
    @Override
    public ByteBuffer header() {
        return header.duplicate().order(ByteOrder.LITTLE_ENDIAN);
    }

    /** Throws unless {@code type} may be sent by the layer above. */
    public static void checkType(int type) {
        if (type <= CONTROL || type > 255) {
            throw new IllegalArgumentException(
                    "frame type must be in [1, 255] (0 is the transport's own), got " + type);
        }
    }

    /** Throws unless a header of {@code bytes} fits a frame. */
    public static void checkHeader(int bytes) {
        if (bytes > MAX_HEADER_BYTES) {
            throw new IllegalArgumentException(
                    "header of " + bytes + " bytes exceeds " + MAX_HEADER_BYTES);
        }
    }
}
