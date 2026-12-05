package com.qxotic.jota.distributed.inprocess;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.io.Payloads;
import com.qxotic.jota.distributed.transport.Frame;
import com.qxotic.jota.distributed.transport.InboundChannel;
import com.qxotic.jota.distributed.transport.OutboundChannel;
import com.qxotic.jota.distributed.transport.Transport;
import com.qxotic.jota.distributed.transport.TransportOptions;
import com.qxotic.jota.memory.MemoryView;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** {@link Transport} over an {@link InProcessNetwork}: payloads are copied, never shared. */
public final class InProcessTransport implements Transport {

    private final InProcessNetwork network;
    private final LocalIdentity identity;
    private final TransportOptions options;
    private final List<Pipe> opened = new ArrayList<>();

    InProcessTransport(InProcessNetwork network, LocalIdentity identity, TransportOptions options) {
        this.network = Objects.requireNonNull(network, "network");
        this.identity = Objects.requireNonNull(identity, "identity");
        this.options = Objects.requireNonNull(options, "options");
    }

    @Override
    public LocalIdentity identity() {
        return identity;
    }

    @Override
    public OutboundChannel connect(int rank) {
        Pipe pipe = network.pipe(identity.rank(), rank, options.queueDepth());
        network.announce();
        synchronized (opened) {
            opened.add(pipe);
        }
        return new Out(pipe);
    }

    @Override
    public InboundChannel accept(int rank) {
        Pipe pipe = network.awaitPipe(rank, identity.rank(), options.connectTimeout());
        synchronized (opened) {
            opened.add(pipe);
        }
        return new In(pipe);
    }

    @Override
    public void close() {
        synchronized (opened) {
            for (Pipe p : opened) {
                p.close();
                network.remove(p);
            }
            opened.clear();
        }
    }

    private static final class Out implements OutboundChannel {
        private final Pipe pipe;

        Out(Pipe pipe) {
            this.pipe = pipe;
        }

        @Override
        public int toRank() {
            return pipe.to;
        }

        @Override
        public void send(int type, ByteBuffer header, MemoryView<?> payload) {
            MemorySegment bytes = Payloads.segment(payload);
            Frame frame = frame(type, header, bytes.byteSize());
            MemorySegment copy = Arena.ofAuto().allocate(Math.max(1, bytes.byteSize()), 64);
            MemorySegment.copy(bytes, 0, copy, 0, bytes.byteSize());
            pipe.put(frame, copy.asSlice(0, bytes.byteSize()));
        }

        @Override
        public void send(int type, ByteBuffer header, byte[] payload) {
            Frame frame = frame(type, header, payload.length);
            pipe.put(frame, MemorySegment.ofArray(payload.clone()));
        }

        /** A frame holding a copy of the header bytes: the caller may reuse its buffer. */
        private static Frame frame(int type, ByteBuffer header, long payloadBytes) {
            Frame.checkHeader(header.remaining());
            ByteBuffer copy = ByteBuffer.allocate(header.remaining());
            copy.put(header.duplicate()).flip();
            return new Frame(type, copy, payloadBytes);
        }

        @Override
        public void close() {
            pipe.close();
        }
    }

    private static final class In implements InboundChannel {
        private final Pipe pipe;
        private Pipe.Item current;

        In(Pipe pipe) {
            this.pipe = pipe;
        }

        @Override
        public int fromRank() {
            return pipe.from;
        }

        @Override
        public Frame next() {
            if (current != null) {
                throw new IllegalStateException("payload of the previous message was not consumed");
            }
            current = pipe.take();
            return current.frame();
        }

        private MemorySegment consume() {
            if (current == null) {
                throw new IllegalStateException("no message: call next() first");
            }
            MemorySegment p = current.payload();
            current = null;
            return p;
        }

        @Override
        public void readPayload(MemoryView<?> destination) {
            Payloads.copyInto(consume(), destination);
        }

        @Override
        public byte[] readPayloadBytes() {
            return consume().toArray(java.lang.foreign.ValueLayout.JAVA_BYTE);
        }

        @Override
        public void skipPayload() {
            consume();
        }

        @Override
        public void close() {
            pipe.close();
        }
    }
}
