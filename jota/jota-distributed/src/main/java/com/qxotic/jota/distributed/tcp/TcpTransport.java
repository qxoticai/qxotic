package com.qxotic.jota.distributed.tcp;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import com.qxotic.jota.distributed.io.FramePrefix;
import com.qxotic.jota.distributed.io.Payloads;
import com.qxotic.jota.distributed.transport.ChannelClosedException;
import com.qxotic.jota.distributed.transport.Frame;
import com.qxotic.jota.distributed.transport.InboundChannel;
import com.qxotic.jota.distributed.transport.OutboundChannel;
import com.qxotic.jota.distributed.transport.Transport;
import com.qxotic.jota.distributed.transport.TransportOptions;
import com.qxotic.jota.memory.MemoryView;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.net.InetSocketAddress;
import java.net.StandardSocketOptions;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.ClosedChannelException;
import java.nio.channels.ServerSocketChannel;
import java.nio.channels.SocketChannel;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

/**
 * {@link Transport} over TCP: this rank listens on its own port; a channel is one connection with
 * {@code TCP_NODELAY}, opened by the sender. A connection starts with a handshake (magic, version,
 * sender rank, receiver rank, shared token) answered by one status byte. Frames are a 16-byte
 * {@link FramePrefix prefix}, the opaque header, then the raw payload, written straight from the
 * view's memory (one gathering write) and read straight into the destination.
 */
public final class TcpTransport implements Transport {

    private static final int HANDSHAKE_MAGIC = 0x4A445443; // "JDTC"
    // 2: PING frames, BUSY answers; 3: opaque frames (FramePrefix), WRONG_VERSION answers
    private static final int HANDSHAKE_VERSION = 3;
    private static final byte ACCEPTED = 1;
    private static final byte REJECTED = 0;

    /**
     * The sender speaks another protocol version (a StatefulSet rolling to a new image runs mixed
     * images for a while); followed by the receiver's version as a big-endian int. Peers older than
     * version 3 answer {@link #REJECTED} instead.
     */
    private static final byte WRONG_VERSION = 3;

    /**
     * This rank already has its connection from that sender (a ring is running here): the caller
     * retries until its deadline, so a worker restarted during a rolling update keeps dialing until
     * the old driver is gone and the new one listens, instead of believing the old one took it.
     */
    private static final byte BUSY = 2;

    /** Longest single TCP connect attempt; {@link #connect} retries until its deadline. */
    private static final int ATTEMPT_MILLIS = 2_000;

    private final LocalIdentity identity;
    private final TransportOptions options;
    private final ServerSocketChannel server;
    private final Map<Integer, CompletableFuture<SocketChannel>> incoming =
            new ConcurrentHashMap<>();
    private final List<SocketChannel> sockets = new ArrayList<>();

    /** Senders whose connection this rank has accepted (one per sender, for this transport). */
    private final Set<Integer> claimed = ConcurrentHashMap.newKeySet();

    private final Thread acceptor;
    private final Thread heartbeat; // null when heartbeats are off
    private final List<Out> outs = new java.util.concurrent.CopyOnWriteArrayList<>();
    private final List<In> ins = new java.util.concurrent.CopyOnWriteArrayList<>();
    private volatile boolean closed;

    public TcpTransport(LocalIdentity identity, TransportOptions options) {
        Payloads.requireLittleEndian();
        this.identity = Objects.requireNonNull(identity, "identity");
        this.options = Objects.requireNonNull(options, "options");
        try {
            server = ServerSocketChannel.open();
            server.setOption(StandardSocketOptions.SO_REUSEADDR, true);
            server.bind(new InetSocketAddress(identity.self().port()));
        } catch (IOException e) {
            throw new UncheckedIOException(
                    "rank " + identity.rank() + " cannot listen on port " + identity.self().port(),
                    e);
        }
        acceptor =
                Thread.ofVirtual()
                        .name("jota-distributed-accept-" + identity.rank())
                        .start(this::acceptLoop);
        heartbeat =
                options.heartbeatInterval().isZero()
                        ? null
                        : Thread.ofPlatform()
                                .daemon()
                                .name("jota-distributed-heartbeat-" + identity.rank())
                                .start(this::heartbeatLoop);
    }

    /** The port actually bound (useful when the identity asked for port 0). */
    public int localPort() {
        try {
            return ((InetSocketAddress) server.getLocalAddress()).getPort();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    @Override
    public LocalIdentity identity() {
        return identity;
    }

    /**
     * Pings every outbound link idle for the interval and closes every inbound link whose reader
     * has waited longer than the silence timeout without a byte. A platform thread, so that pings
     * keep flowing while the compute keeps the carrier threads of virtual threads busy.
     */
    private void heartbeatLoop() {
        long interval = options.heartbeatInterval().toNanos();
        long silence = options.silenceTimeout().toNanos();
        long tick = Math.max(1_000_000L, interval / 4);
        while (!closed) {
            try {
                Thread.sleep(tick / 1_000_000L, (int) (tick % 1_000_000L));
            } catch (InterruptedException e) {
                return;
            }
            long now = System.nanoTime();
            for (Out out : outs) {
                if (now - out.lastSend >= interval) {
                    out.ping();
                }
            }
            for (In in : ins) {
                in.checkSilence(now, silence);
            }
        }
    }

    private void acceptLoop() {
        while (!closed) {
            SocketChannel socket;
            try {
                socket = server.accept();
            } catch (ClosedChannelException e) {
                return;
            } catch (IOException e) {
                if (closed) {
                    return;
                }
                continue;
            }
            Thread.ofVirtual().start(() -> handshakeIn(socket));
        }
    }

    private void handshakeIn(SocketChannel socket) {
        int claim = -1;
        try {
            socket.setOption(StandardSocketOptions.TCP_NODELAY, true);
            // bounded: a client that connects and sends nothing must not pin this thread
            long deadline = System.nanoTime() + handshakeMillis() * 1_000_000L;
            ByteBuffer fixed = readWithin(socket, 20, deadline);
            int magic = fixed.getInt();
            int version = fixed.getInt();
            int from = fixed.getInt();
            int to = fixed.getInt();
            int tokenLength = fixed.getInt();
            if (magic == HANDSHAKE_MAGIC && version != HANDSHAKE_VERSION) {
                ByteBuffer answer = ByteBuffer.allocate(5).order(ByteOrder.BIG_ENDIAN);
                answer.put(WRONG_VERSION).putInt(HANDSHAKE_VERSION).flip();
                try {
                    writeFully(socket, answer);
                } finally {
                    socket.close();
                }
                return;
            }
            if (magic != HANDSHAKE_MAGIC
                    || to != identity.rank()
                    || from < 0
                    || from >= identity.worldSize()
                    || tokenLength < 0
                    || tokenLength > 4096) {
                reject(socket);
                return;
            }
            byte[] token = readWithin(socket, tokenLength, deadline).array();
            if (!MessageDigest.isEqual(
                    token, options.sharedToken().getBytes(StandardCharsets.UTF_8))) {
                reject(socket);
                return;
            }
            // claim the sender's slot BEFORE answering: answering ACCEPTED and then dropping a
            // second connection left its sender believing it was connected
            if (!claimed.add(from)) {
                writeFully(socket, ByteBuffer.wrap(new byte[] {BUSY}));
                socket.close();
                return;
            }
            claim = from;
            writeFully(socket, ByteBuffer.wrap(new byte[] {ACCEPTED}));
            synchronized (sockets) {
                sockets.add(socket);
            }
            incoming.computeIfAbsent(from, k -> new CompletableFuture<>()).complete(socket);
        } catch (IOException | RuntimeException e) {
            if (claim >= 0) {
                claimed.remove(claim); // the answer never got through: the sender will retry
            }
            closeQuietly(socket);
        }
    }

    /** How long an accepted connection may take to send its hello. */
    private long handshakeMillis() {
        return Math.max(1, Math.min(ATTEMPT_MILLIS, options.connectTimeout().toMillis()));
    }

    private static void reject(SocketChannel socket) throws IOException {
        try {
            writeFully(socket, ByteBuffer.wrap(new byte[] {REJECTED}));
        } finally {
            socket.close();
        }
    }

    @Override
    public OutboundChannel connect(int rank) {
        PeerAddress peer = identity.peers().get(rank);
        long deadline = System.nanoTime() + options.connectTimeout().toNanos();
        long backoffMillis = 20;
        IOException last = null;
        while (System.nanoTime() < deadline && !closed) {
            SocketChannel socket = null;
            try {
                // a bounded attempt, resolved again each time: a peer pod replaced in a rolling
                // update leaves its old IP silent, and an unbounded connect sat ~2 min in SYN
                // retries on it while the new pod was already listening under the same name
                long remainingMillis = (deadline - System.nanoTime()) / 1_000_000;
                int attemptMillis = (int) Math.max(1, Math.min(ATTEMPT_MILLIS, remainingMillis));
                socket = SocketChannel.open();
                socket.socket()
                        .connect(new InetSocketAddress(peer.host(), peer.port()), attemptMillis);
                socket.setOption(StandardSocketOptions.TCP_NODELAY, true);
                byte[] token = options.sharedToken().getBytes(StandardCharsets.UTF_8);
                ByteBuffer hello =
                        ByteBuffer.allocate(20 + token.length).order(ByteOrder.BIG_ENDIAN);
                hello.putInt(HANDSHAKE_MAGIC)
                        .putInt(HANDSHAKE_VERSION)
                        .putInt(identity.rank())
                        .putInt(rank)
                        .putInt(token.length)
                        .put(token)
                        .flip();
                writeFully(socket, hello);
                // bounded: a peer whose kernel accepted but whose JVM is frozen never answers;
                // the timeout is an IOException, so this loop retries until its deadline
                byte status =
                        readWithin(socket, 1, System.nanoTime() + attemptMillis * 1_000_000L).get();
                if (status == BUSY) {
                    throw new IOException(
                            "rank " + rank + " (" + peer + ") already has a ring with this rank");
                }
                if (status == WRONG_VERSION) {
                    int theirs =
                            readWithin(socket, 4, System.nanoTime() + attemptMillis * 1_000_000L)
                                    .getInt();
                    socket.close();
                    throw new ChannelClosedException(
                            "rank "
                                    + rank
                                    + " ("
                                    + peer
                                    + ") speaks ring protocol version "
                                    + theirs
                                    + ", rank "
                                    + identity.rank()
                                    + " version "
                                    + HANDSHAKE_VERSION
                                    + ": the ranks run different images");
                }
                if (status != ACCEPTED) {
                    socket.close();
                    throw new ChannelClosedException(
                            "rank "
                                    + rank
                                    + " ("
                                    + peer
                                    + ") rejected the connection from rank "
                                    + identity.rank()
                                    + ": wrong ring size, rank or shared token (or a peer older"
                                    + " than protocol version 3)");
                }
                synchronized (sockets) {
                    sockets.add(socket);
                }
                Out out = new Out(socket, rank);
                outs.add(out);
                return out;
            } catch (IOException e) {
                closeQuietly(socket);
                last = e;
                sleep(backoffMillis);
                backoffMillis = Math.min(1000, backoffMillis * 2);
            }
        }
        throw new ChannelClosedException(
                "cannot connect from rank "
                        + identity.rank()
                        + " to "
                        + peer
                        + " within "
                        + options.connectTimeout(),
                last);
    }

    @Override
    public InboundChannel accept(int rank) {
        CompletableFuture<SocketChannel> slot =
                incoming.computeIfAbsent(rank, k -> new CompletableFuture<>());
        try {
            SocketChannel socket =
                    slot.get(options.connectTimeout().toMillis(), TimeUnit.MILLISECONDS);
            In in = new In(socket, rank);
            ins.add(in);
            return in;
        } catch (TimeoutException e) {
            throw new ChannelClosedException(
                    "rank "
                            + rank
                            + " did not connect to rank "
                            + identity.rank()
                            + " within "
                            + options.connectTimeout());
        } catch (ExecutionException e) {
            throw new ChannelClosedException("connection from rank " + rank + " failed", e);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new ChannelClosedException("interrupted while waiting for rank " + rank);
        }
    }

    @Override
    public void close() {
        closed = true;
        closeQuietly(server);
        synchronized (sockets) {
            sockets.forEach(TcpTransport::closeQuietly);
            sockets.clear();
        }
        incoming.values().forEach(f -> f.cancel(false));
        acceptor.interrupt();
        if (heartbeat != null) {
            heartbeat.interrupt();
        }
    }

    // ---- channels ----

    private static final class Out implements OutboundChannel {
        private static final ByteBuffer PING = FramePrefix.ping().asReadOnlyBuffer();
        private final SocketChannel socket;
        private final int to;
        private final ByteBuffer prefix = ByteBuffer.allocateDirect(FramePrefix.BYTES);
        // a lock rather than the monitor: a ping never waits behind a long send (tryLock)
        private final java.util.concurrent.locks.ReentrantLock lock =
                new java.util.concurrent.locks.ReentrantLock();
        private volatile long lastSend = System.nanoTime();

        Out(SocketChannel socket, int to) {
            this.socket = socket;
            this.to = to;
        }

        @Override
        public int toRank() {
            return to;
        }

        /** Sends a PING unless a send is in progress (which is itself a sign of life). */
        void ping() {
            if (!lock.tryLock()) {
                return;
            }
            try {
                writeFully(socket, PING.duplicate());
                lastSend = System.nanoTime();
            } catch (IOException ignored) {
                // the next send, or the receiving side, reports the broken link
            } finally {
                lock.unlock();
            }
        }

        @Override
        public void send(int type, ByteBuffer header, MemoryView<?> payload) {
            Frame.checkType(type);
            Frame.checkHeader(header.remaining());
            MemorySegment bytes = Payloads.segment(payload);
            // only native and byte[] segments can be viewed as a ByteBuffer; others are staged
            ByteBuffer buffer =
                    bytes.isNative() || bytes.heapBase().orElse(null) instanceof byte[]
                            ? bytes.asByteBuffer()
                            : ByteBuffer.wrap(
                                    bytes.toArray(java.lang.foreign.ValueLayout.JAVA_BYTE));
            lock.lock();
            try {
                write(type, header.duplicate(), buffer);
            } finally {
                lock.unlock();
            }
        }

        @Override
        public void send(int type, ByteBuffer header, byte[] payload) {
            Frame.checkType(type);
            Frame.checkHeader(header.remaining());
            lock.lock();
            try {
                write(type, header.duplicate(), ByteBuffer.wrap(payload));
            } finally {
                lock.unlock();
            }
        }

        /** Prefix, header and payload in one gathering write (one syscall when they fit). */
        private void write(int type, ByteBuffer header, ByteBuffer payload) {
            prefix.clear();
            new FramePrefix(type, 0, header.remaining(), payload.remaining()).write(prefix);
            prefix.flip();
            ByteBuffer[] parts = {prefix, header, payload};
            try {
                while (payload.hasRemaining() || header.hasRemaining() || prefix.hasRemaining()) {
                    socket.write(parts);
                }
                lastSend = System.nanoTime();
            } catch (IOException e) {
                throw new ChannelClosedException("send to rank " + to + " failed", e);
            }
        }

        @Override
        public void close() {
            closeQuietly(socket);
        }
    }

    private static final class In implements InboundChannel {
        private final SocketChannel socket;
        private final int from;
        private final ByteBuffer prefix = ByteBuffer.allocateDirect(FramePrefix.BYTES);
        private long pending = -1;
        // silence is only counted while the reader waits for bytes: a receiver held back by a
        // busy stage (back-pressure) is not waiting, so it is never mistaken for a silent peer
        private volatile boolean waiting;
        private volatile long lastActivity = System.nanoTime();
        private volatile String silent; // why the heartbeat closed the link, or null

        In(SocketChannel socket, int from) {
            this.socket = socket;
            this.from = from;
        }

        @Override
        public int fromRank() {
            return from;
        }

        void checkSilence(long now, long silenceNanos) {
            if (waiting && silent == null && now - lastActivity > silenceNanos) {
                silent =
                        "rank "
                                + from
                                + " silent for "
                                + (now - lastActivity) / 1_000_000L
                                + " ms (no data, no heartbeat)";
                closeQuietly(socket);
            }
        }

        @Override
        public Frame next() {
            if (pending >= 0) {
                throw new IllegalStateException("payload of the previous message was not consumed");
            }
            while (true) {
                prefix.clear();
                read(prefix);
                prefix.flip();
                FramePrefix p;
                try {
                    p = FramePrefix.read(prefix);
                } catch (IllegalArgumentException e) {
                    // nothing after a bad prefix can be trusted: the stream is lost
                    closeQuietly(socket);
                    throw new ChannelClosedException(
                            "rank " + from + ": malformed frame (" + e.getMessage() + ")");
                }
                ByteBuffer header = ByteBuffer.allocate(p.headerBytes());
                read(header);
                header.flip();
                if (p.type() == Frame.CONTROL) {
                    if (p.headerBytes() != 1
                            || header.get(0) != FramePrefix.CONTROL_PING
                            || p.payloadBytes() != 0) {
                        closeQuietly(socket);
                        throw new ChannelClosedException(
                                "rank " + from + ": malformed control frame");
                    }
                    continue; // a transport frame: never delivered
                }
                pending = p.payloadBytes();
                return new Frame(p.type(), header, p.payloadBytes());
            }
        }

        /** Reads fully, recording activity per chunk; a silence close becomes its own error. */
        private void read(ByteBuffer b) {
            lastActivity = System.nanoTime();
            waiting = true;
            try {
                while (b.hasRemaining()) {
                    if (socket.read(b) < 0) {
                        throw new IOException("connection closed by peer");
                    }
                    lastActivity = System.nanoTime();
                }
            } catch (IOException e) {
                String why = silent;
                throw new ChannelClosedException(
                        why != null ? why : "rank " + from + " closed its channel", e);
            } finally {
                waiting = false;
            }
        }

        private long consume() {
            if (pending < 0) {
                throw new IllegalStateException("no message: call next() first");
            }
            long n = pending;
            pending = -1;
            return n;
        }

        @Override
        public void readPayload(MemoryView<?> destination) {
            long n = consume();
            MemorySegment dst = Payloads.segment(destination);
            if (dst.byteSize() != n) {
                throw new IllegalArgumentException(
                        "payload is "
                                + n
                                + " bytes, destination "
                                + destination.dataType()
                                + destination.shape()
                                + " is "
                                + dst.byteSize());
            }
            if (dst.isNative() || dst.heapBase().orElse(null) instanceof byte[]) {
                read(dst.asByteBuffer());
            } else {
                byte[] staging = new byte[Math.toIntExact(n)];
                read(ByteBuffer.wrap(staging));
                MemorySegment.copy(MemorySegment.ofArray(staging), 0, dst, 0, n);
            }
        }

        @Override
        public byte[] readPayloadBytes() {
            long n = consume();
            byte[] b = new byte[Math.toIntExact(n)];
            read(ByteBuffer.wrap(b));
            return b;
        }

        @Override
        public void skipPayload() {
            long n = consume();
            ByteBuffer scratch = ByteBuffer.allocate((int) Math.min(n, 1 << 16));
            while (n > 0) {
                scratch.clear().limit((int) Math.min(n, scratch.capacity()));
                read(scratch);
                n -= scratch.limit();
            }
        }

        @Override
        public void close() {
            closeQuietly(socket);
        }
    }

    // ---- io helpers ----

    /**
     * Reads {@code n} bytes before {@code deadline} ({@link System#nanoTime()}), else throws a
     * {@link java.net.SocketTimeoutException}. Reads through the socket adaptor's stream: channel
     * reads ignore {@code SO_TIMEOUT}. The timeout is reset to none afterwards.
     */
    private static ByteBuffer readWithin(SocketChannel socket, int n, long deadline)
            throws IOException {
        byte[] b = new byte[n];
        java.net.Socket s = socket.socket();
        java.io.InputStream in = s.getInputStream();
        try {
            int off = 0;
            while (off < n) {
                long remainingMillis = (deadline - System.nanoTime()) / 1_000_000L;
                if (remainingMillis <= 0) {
                    throw new java.net.SocketTimeoutException("handshake timed out");
                }
                s.setSoTimeout((int) Math.min(Integer.MAX_VALUE, remainingMillis));
                int r = in.read(b, off, n - off);
                if (r < 0) {
                    throw new IOException("connection closed by peer");
                }
                off += r;
            }
        } finally {
            if (socket.isOpen()) {
                s.setSoTimeout(0);
            }
        }
        return ByteBuffer.wrap(b).order(ByteOrder.BIG_ENDIAN);
    }

    private static void writeFully(SocketChannel socket, ByteBuffer b) throws IOException {
        while (b.hasRemaining()) {
            socket.write(b);
        }
    }

    private static void closeQuietly(java.nio.channels.Channel c) {
        if (c == null) {
            return;
        }
        try {
            c.close();
        } catch (IOException ignored) {
            // closing anyway
        }
    }

    private static void sleep(long millis) {
        try {
            Thread.sleep(millis);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new ChannelClosedException("interrupted while connecting");
        }
    }
}
