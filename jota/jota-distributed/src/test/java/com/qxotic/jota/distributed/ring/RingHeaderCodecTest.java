package com.qxotic.jota.distributed.ring;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.distributed.transport.Frame;
import java.nio.ByteBuffer;
import org.junit.jupiter.api.Test;

class RingHeaderCodecTest {

    @Test
    void roundTrips() {
        RingHeader h = new RingHeader(RingMessage.DATA, 1L << 40, 7, 123, 64, 1);
        ByteBuffer encoded = RingHeaderCodec.encode(h);
        assertEquals(RingHeaderCodec.BYTES, encoded.remaining());
        assertEquals(h, RingHeaderCodec.decode(new Frame(Frame.DATA, encoded, 0)));
        for (RingMessage kind : RingMessage.values()) {
            RingHeader c = RingHeader.control(kind, 3);
            assertEquals(
                    c, RingHeaderCodec.decode(new Frame(Frame.DATA, RingHeaderCodec.encode(c), 0)));
        }
    }

    @Test
    void anotherVersionIsRefusedByName() {
        ByteBuffer encoded = RingHeaderCodec.encode(RingHeader.control(RingMessage.OPEN, 1));
        encoded.put(0, (byte) 2);
        IllegalArgumentException e =
                assertThrows(
                        IllegalArgumentException.class,
                        () -> RingHeaderCodec.decode(new Frame(Frame.DATA, encoded, 0)));
        assertTrue(e.getMessage().contains("version 2"), e.getMessage());
    }

    @Test
    void otherFramesAreNotRingMessages() {
        ByteBuffer encoded = RingHeaderCodec.encode(RingHeader.control(RingMessage.OPEN, 1));
        assertThrows(
                IllegalArgumentException.class,
                () -> RingHeaderCodec.decode(new Frame(5, encoded, 0)));
        ByteBuffer truncated = encoded.limit(RingHeaderCodec.BYTES - 4);
        assertThrows(
                IllegalArgumentException.class,
                () -> RingHeaderCodec.decode(new Frame(Frame.DATA, truncated, 0)));
    }
}
