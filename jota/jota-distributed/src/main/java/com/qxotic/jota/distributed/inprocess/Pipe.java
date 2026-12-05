package com.qxotic.jota.distributed.inprocess;

import com.qxotic.jota.distributed.transport.ChannelClosedException;
import com.qxotic.jota.distributed.transport.Frame;
import java.lang.foreign.MemorySegment;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.TimeUnit;

/** A bounded queue of frames from one rank to another. */
final class Pipe {

    record Item(Frame frame, MemorySegment payload) {}

    private static final Item CLOSED = new Item(null, null);

    final int from;
    final int to;
    private final BlockingQueue<Item> frames;
    private volatile boolean closed;

    Pipe(int from, int to, int capacity) {
        this.from = from;
        this.to = to;
        this.frames = new ArrayBlockingQueue<>(capacity + 1);
    }

    void put(Frame header, MemorySegment payload) {
        Item frame = new Item(header, payload);
        try {
            while (!frames.offer(frame, 50, TimeUnit.MILLISECONDS)) {
                if (closed) {
                    throw new ChannelClosedException(
                            "channel " + from + " -> " + to + " is closed");
                }
            }
            if (closed) {
                throw new ChannelClosedException("channel " + from + " -> " + to + " is closed");
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new ChannelClosedException("interrupted while sending to rank " + to);
        }
    }

    Item take() {
        try {
            while (true) {
                Item f = frames.poll(50, TimeUnit.MILLISECONDS);
                if (f == CLOSED || (f == null && closed && frames.isEmpty())) {
                    frames.offer(CLOSED); // keep later takes failing too
                    throw new ChannelClosedException(
                            "rank " + from + " closed its channel to " + to);
                }
                if (f != null) {
                    return f;
                }
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new ChannelClosedException("interrupted while receiving from rank " + from);
        }
    }

    void close() {
        if (!closed) {
            closed = true;
            frames.offer(CLOSED);
        }
    }

    boolean isClosed() {
        return closed;
    }
}
