package com.qxotic.jota.distributed.io;

import com.qxotic.jota.distributed.transport.Frame;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * The fixed part of a frame on a byte stream, little-endian: {@code [u8 type][u8 flags][u16
 * reserved][u32 headerBytes][u64 payloadBytes]}, followed by the opaque header and the payload. No
 * flag is defined yet (later: checksum present, compressed); a frame with an unknown flag or a
 * non-zero reserved field is refused, which also catches a stream out of sync.
 *
 * @param type {@link Frame#CONTROL} or an application type
 */
public record FramePrefix(int type, int flags, int headerBytes, long payloadBytes) {

    public static final int BYTES = 16;

    /** Control frames carry a one-byte code in their header. */
    public static final byte CONTROL_PING = 1;

    public FramePrefix {
        if (type < 0 || type > 255) {
            throw new IllegalArgumentException("frame type " + type);
        }
        if (flags != 0) {
            throw new IllegalArgumentException(
                    "unknown frame flags 0x" + Integer.toHexString(flags));
        }
        if (headerBytes < 0 || headerBytes > Frame.MAX_HEADER_BYTES) {
            throw new IllegalArgumentException("frame header of " + headerBytes + " bytes");
        }
        if (payloadBytes < 0) {
            throw new IllegalArgumentException("frame payload of " + payloadBytes + " bytes");
        }
    }

    public void write(ByteBuffer out) {
        ByteBuffer b = out.order(ByteOrder.LITTLE_ENDIAN);
        b.put((byte) type);
        b.put((byte) flags);
        b.putShort((short) 0);
        b.putInt(headerBytes);
        b.putLong(payloadBytes);
    }

    /**
     * Reads a prefix.
     *
     * @throws IllegalArgumentException when the bytes are not a valid prefix (stream out of sync)
     */
    public static FramePrefix read(ByteBuffer in) {
        ByteBuffer b = in.order(ByteOrder.LITTLE_ENDIAN);
        int type = Byte.toUnsignedInt(b.get());
        int flags = Byte.toUnsignedInt(b.get());
        int reserved = Short.toUnsignedInt(b.getShort());
        int header = b.getInt();
        long payload = b.getLong();
        if (reserved != 0) {
            throw new IllegalArgumentException(
                    "frame reserved field 0x" + Integer.toHexString(reserved));
        }
        return new FramePrefix(type, flags, header, payload);
    }

    /** A complete PING frame: prefix and its one-byte header, no payload. */
    public static ByteBuffer ping() {
        ByteBuffer b = ByteBuffer.allocate(BYTES + 1);
        new FramePrefix(Frame.CONTROL, 0, 1, 0).write(b);
        b.put(CONTROL_PING);
        return b.flip();
    }
}
