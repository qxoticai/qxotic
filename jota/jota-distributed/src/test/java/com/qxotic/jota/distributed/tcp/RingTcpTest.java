package com.qxotic.jota.distributed.tcp;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import com.qxotic.jota.distributed.io.FramePrefix;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.session.MicroBatch;
import com.qxotic.jota.distributed.session.RemoteSequence;
import com.qxotic.jota.distributed.toy.RingHarness;
import com.qxotic.jota.distributed.toy.ToyModel;
import com.qxotic.jota.distributed.transport.ChannelClosedException;
import com.qxotic.jota.distributed.transport.Frame;
import com.qxotic.jota.distributed.transport.InboundChannel;
import com.qxotic.jota.distributed.transport.OutboundChannel;
import com.qxotic.jota.distributed.transport.TransportOptions;
import com.qxotic.jota.memory.MemoryView;
import java.io.IOException;
import java.net.ServerSocket;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;

class RingTcpTest {

    private static List<PeerAddress> loopbackPeers(int world) throws IOException {
        List<PeerAddress> peers = new ArrayList<>();
        for (int i = 0; i < world; i++) {
            try (ServerSocket s = new ServerSocket(0)) {
                peers.add(new PeerAddress(i, "127.0.0.1", s.getLocalPort()));
            }
        }
        return peers;
    }

    @Test
    void threeRanksOverLoopbackMatchTheReference() throws IOException {
        ToyModel model = new ToyModel(5, 16);
        TransportOptions options =
                TransportOptions.defaults()
                        .withConnectTimeout(Duration.ofSeconds(20))
                        .withSharedToken("secret");
        long[] memories = {RingHarness.GIB, RingHarness.GIB, RingHarness.GIB};
        try (RingHarness ring =
                RingHarness.start(
                        model,
                        memories,
                        PlanOptions.defaults(64, 8),
                        (id, rank) -> new TcpTransport(id, options),
                        loopbackPeers(3),
                        RingHarness.sameModel(model))) {
            ToyModel.Reference ref = model.new Reference(64);
            try (RemoteSequence s = ring.driver().open()) {
                List<MicroBatch> script =
                        List.of(
                                new MicroBatch(0, 8, 0),
                                new MicroBatch(8, 5, 2),
                                new MicroBatch(13, 1, 1),
                                new MicroBatch(14, 1, 1));
                for (MicroBatch b : script) {
                    s.submit(ToyModel.inputRows(4, b.startPos(), b.tokens(), 16), b);
                }
                for (MicroBatch b : script) {
                    MemoryView<?> out = ToyModel.rows(b.outputs(), 16);
                    s.receive(out);
                    assertArrayEquals(
                            ref.forward(4, b.startPos(), b.tokens(), b.outputs()),
                            ToyModel.floats(out),
                            0f);
                }
            }
            ring.close();
            assertNull(ring.awaitWorkers());
        }
    }

    @Test
    void aWrongSharedTokenIsRejected() throws IOException {
        List<PeerAddress> peers = loopbackPeers(2);
        TransportOptions good =
                TransportOptions.defaults()
                        .withConnectTimeout(Duration.ofSeconds(2))
                        .withSharedToken("right");
        TransportOptions bad = good.withSharedToken("wrong");
        try (TcpTransport listener = new TcpTransport(new LocalIdentity(1, peers), good);
                TcpTransport intruder = new TcpTransport(new LocalIdentity(0, peers), bad)) {
            ChannelClosedException e =
                    assertThrows(ChannelClosedException.class, () -> intruder.connect(1));
            assertTrue(e.getMessage().contains("rejected"), e.getMessage());
        }
    }

    /**
     * A rolling update: a restarted rank 0 dials rank 1 while the old rank 1 still holds the
     * previous rank 0's connection. The old one must answer "busy" (not accept and drop it), and
     * the new rank 0 must keep dialing until the new rank 1 listens on the same port.
     */
    @Test
    void aSenderRetriesWhileTheOldRingHoldsItsSlot() throws Exception {
        List<PeerAddress> ports = loopbackPeers(4);
        List<PeerAddress> peers = List.of(ports.get(0), ports.get(1));
        // each rank-0 instance listens on its own port (one JVM), all dial the same rank 1
        List<PeerAddress> peers2 =
                List.of(new PeerAddress(0, "127.0.0.1", ports.get(2).port()), ports.get(1));
        List<PeerAddress> peers3 =
                List.of(new PeerAddress(0, "127.0.0.1", ports.get(3).port()), ports.get(1));
        TransportOptions options =
                TransportOptions.defaults()
                        .withConnectTimeout(Duration.ofSeconds(10))
                        .withSharedToken("t");
        TcpTransport oldListener = new TcpTransport(new LocalIdentity(1, peers), options);
        try (TcpTransport oldSender = new TcpTransport(new LocalIdentity(0, peers), options)) {
            oldSender.connect(1);
            assertEquals(0, oldListener.accept(0).fromRank());

            // while the old ring runs, a second rank 0 cannot take the slot
            try (TcpTransport impatient =
                    new TcpTransport(
                            new LocalIdentity(0, peers2),
                            options.withConnectTimeout(Duration.ofMillis(500)))) {
                ChannelClosedException e =
                        assertThrows(ChannelClosedException.class, () -> impatient.connect(1));
                assertTrue(
                        String.valueOf(e.getCause()).contains("already has a ring"),
                        String.valueOf(e.getCause()));
            }

            try (TcpTransport newSender = new TcpTransport(new LocalIdentity(0, peers3), options)) {
                CompletableFuture<OutboundChannel> dialing =
                        CompletableFuture.supplyAsync(() -> newSender.connect(1));
                Thread.sleep(300);
                assertFalse(dialing.isDone(), "must not connect to the old rank 1");
                oldListener.close(); // the old pod goes away; the new one listens on its port
                try (TcpTransport newListener =
                        new TcpTransport(new LocalIdentity(1, peers), options)) {
                    assertEquals(1, dialing.get(10, TimeUnit.SECONDS).toRank());
                    assertEquals(0, newListener.accept(0).fromRank());
                }
            }
        } finally {
            oldListener.close();
        }
    }

    /** An opaque header: the transport carries it without reading it. */
    private static ByteBuffer header() {
        return ByteBuffer.wrap(new byte[] {7, 8});
    }

    private static void assertData(Frame frame) {
        assertEquals(Frame.DATA, frame.type());
        ByteBuffer h = frame.header();
        assertEquals(2, h.remaining());
        assertEquals(7, h.get());
        assertEquals(8, h.get());
    }

    /** A peer that stops sending anything (a vanished pod: no FIN, no RST) is reported. */
    @Test
    void aSilentPeerIsDetected() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        TransportOptions base =
                TransportOptions.defaults().withConnectTimeout(Duration.ofSeconds(5));
        try (TcpTransport mute =
                        new TcpTransport(
                                new LocalIdentity(0, peers),
                                base.withHeartbeat(Duration.ZERO, Duration.ZERO));
                TcpTransport watcher =
                        new TcpTransport(
                                new LocalIdentity(1, peers),
                                base.withHeartbeat(
                                        Duration.ofMillis(100), Duration.ofSeconds(1)))) {
            mute.connect(1);
            InboundChannel in = watcher.accept(0);
            long t0 = System.nanoTime();
            ChannelClosedException e = assertThrows(ChannelClosedException.class, in::next);
            long ms = (System.nanoTime() - t0) / 1_000_000;
            assertTrue(e.getMessage().contains("rank 0 silent for"), e.getMessage());
            assertTrue(ms >= 1_000 && ms < 6_000, "detected after " + ms + " ms");
        }
    }

    /** Pings keep an idle link open well past the silence timeout; data then flows. */
    @Test
    void anIdleLinkWithHeartbeatsStaysOpen() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        TransportOptions options =
                TransportOptions.defaults()
                        .withConnectTimeout(Duration.ofSeconds(5))
                        .withHeartbeat(Duration.ofMillis(100), Duration.ofSeconds(1));
        try (TcpTransport sender = new TcpTransport(new LocalIdentity(0, peers), options);
                TcpTransport receiver = new TcpTransport(new LocalIdentity(1, peers), options)) {
            OutboundChannel out = sender.connect(1);
            InboundChannel in = receiver.accept(0);
            CompletableFuture<Frame> got = CompletableFuture.supplyAsync(in::next);
            Thread.sleep(3_000); // three silence timeouts
            assertFalse(got.isDone(), "pings must not be delivered");
            out.send(Frame.DATA, header(), new byte[] {1, 2, 3});
            assertData(got.get(5, TimeUnit.SECONDS));
            assertArrayEquals(new byte[] {1, 2, 3}, in.readPayloadBytes());
        }
    }

    /** A receiver that is not reading (its stage is busy) is not a silent link. */
    @Test
    void backPressureIsNotSilence() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        TransportOptions base =
                TransportOptions.defaults().withConnectTimeout(Duration.ofSeconds(5));
        try (TcpTransport sender =
                        new TcpTransport(
                                new LocalIdentity(0, peers),
                                base.withHeartbeat(Duration.ZERO, Duration.ZERO));
                TcpTransport receiver =
                        new TcpTransport(
                                new LocalIdentity(1, peers),
                                base.withHeartbeat(
                                        Duration.ofMillis(100), Duration.ofSeconds(1)))) {
            OutboundChannel out = sender.connect(1);
            InboundChannel in = receiver.accept(0);
            out.send(Frame.DATA, header(), new byte[] {4, 5, 6});
            Thread.sleep(3_000); // busy: nobody reads, the sender sends nothing more
            assertData(in.next());
            assertArrayEquals(new byte[] {4, 5, 6}, in.readPayloadBytes());
        }
    }

    /** A peer whose kernel accepts the connection but which never answers the hello. */
    @Test
    void connectingToAFrozenPeerFailsWithinItsDeadline() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        TransportOptions options =
                TransportOptions.defaults().withConnectTimeout(Duration.ofSeconds(1));
        // the kernel completes TCP handshakes into the backlog; nothing ever reads or answers
        try (ServerSocket frozen = new ServerSocket(peers.get(1).port());
                TcpTransport sender = new TcpTransport(new LocalIdentity(0, peers), options)) {
            long t0 = System.nanoTime();
            CompletableFuture<OutboundChannel> dialing =
                    CompletableFuture.supplyAsync(() -> sender.connect(1));
            java.util.concurrent.ExecutionException e =
                    assertThrows(
                            java.util.concurrent.ExecutionException.class,
                            () -> dialing.get(10, TimeUnit.SECONDS));
            long ms = (System.nanoTime() - t0) / 1_000_000;
            assertTrue(e.getCause() instanceof ChannelClosedException, String.valueOf(e));
            assertTrue(ms < 5_000, "gave up after " + ms + " ms");
        }
    }

    /** A client that connects and sends nothing is dropped instead of pinning a thread. */
    @Test
    void aSilentClientIsDroppedDuringTheHandshake() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        TransportOptions options =
                TransportOptions.defaults().withConnectTimeout(Duration.ofMillis(500));
        try (TcpTransport listener = new TcpTransport(new LocalIdentity(1, peers), options);
                java.net.Socket client = new java.net.Socket("127.0.0.1", listener.localPort())) {
            client.setSoTimeout(10_000);
            long t0 = System.nanoTime();
            assertEquals(-1, client.getInputStream().read(), "closed without an answer");
            long ms = (System.nanoTime() - t0) / 1_000_000;
            assertTrue(ms >= 300 && ms < 5_000, "dropped after " + ms + " ms");
        }
    }

    /** Opens a raw connection to {@code listener} as rank 0, past the handshake. */
    private static java.io.DataOutputStream handshake(java.net.Socket raw, int version)
            throws IOException {
        java.io.DataOutputStream out = new java.io.DataOutputStream(raw.getOutputStream());
        out.writeInt(0x4A445443); // handshake magic, big-endian
        out.writeInt(version);
        out.writeInt(0); // from
        out.writeInt(1); // to
        out.writeInt(0); // no token
        out.flush();
        raw.setSoTimeout(5_000);
        return out;
    }

    private static TransportOptions quiet() {
        return TransportOptions.defaults()
                .withConnectTimeout(Duration.ofSeconds(5))
                .withHeartbeat(Duration.ZERO, Duration.ZERO);
    }

    /** A control frame announcing a payload is not a PING: the link is closed. */
    @Test
    void aControlFrameWithAPayloadClosesTheLink() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        try (TcpTransport listener = new TcpTransport(new LocalIdentity(1, peers), quiet());
                java.net.Socket raw = new java.net.Socket("127.0.0.1", listener.localPort())) {
            java.io.DataOutputStream out = handshake(raw, 3);
            assertEquals(1, raw.getInputStream().read(), "accepted");
            InboundChannel in = listener.accept(0);

            ByteBuffer frame = ByteBuffer.allocate(FramePrefix.BYTES + 1 + 4);
            new FramePrefix(Frame.CONTROL, 0, 1, 4).write(frame);
            frame.put(FramePrefix.CONTROL_PING).put(new byte[] {9, 9, 9, 9});
            out.write(frame.array());
            out.flush();
            ChannelClosedException e = assertThrows(ChannelClosedException.class, in::next);
            assertTrue(e.getMessage().contains("rank 0: malformed control frame"), e.getMessage());
        }
    }

    /** Bytes that are not a frame prefix (a stream out of sync) close the link. */
    @Test
    void aMalformedPrefixClosesTheLink() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        try (TcpTransport listener = new TcpTransport(new LocalIdentity(1, peers), quiet());
                java.net.Socket raw = new java.net.Socket("127.0.0.1", listener.localPort())) {
            java.io.DataOutputStream out = handshake(raw, 3);
            assertEquals(1, raw.getInputStream().read(), "accepted");
            InboundChannel in = listener.accept(0);

            byte[] garbage = new byte[FramePrefix.BYTES];
            java.util.Arrays.fill(garbage, (byte) 0x55);
            out.write(garbage);
            out.flush();
            ChannelClosedException e = assertThrows(ChannelClosedException.class, in::next);
            assertTrue(e.getMessage().contains("rank 0: malformed frame"), e.getMessage());
        }
    }

    /** A sender with another protocol version is told the listener's version. */
    @Test
    void anOlderSenderIsToldTheVersion() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        try (TcpTransport listener = new TcpTransport(new LocalIdentity(1, peers), quiet());
                java.net.Socket raw = new java.net.Socket("127.0.0.1", listener.localPort())) {
            handshake(raw, 2);
            java.io.DataInputStream answer = new java.io.DataInputStream(raw.getInputStream());
            assertEquals(3, answer.read(), "WRONG_VERSION");
            assertEquals(3, answer.readInt(), "the listener's version");
            assertEquals(-1, answer.read(), "then closed");
        }
    }

    /** A listener with another protocol version: connect fails at once, naming both versions. */
    @Test
    void connectingToAnotherVersionSaysSo() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        try (ServerSocket other = new ServerSocket(peers.get(1).port());
                TcpTransport sender = new TcpTransport(new LocalIdentity(0, peers), quiet())) {
            CompletableFuture<Void> peer =
                    CompletableFuture.runAsync(
                            () -> {
                                try (java.net.Socket s = other.accept()) {
                                    s.getInputStream().readNBytes(20); // the hello, no token
                                    s.getOutputStream()
                                            .write(
                                                    ByteBuffer.allocate(5)
                                                            .order(ByteOrder.BIG_ENDIAN)
                                                            .put((byte) 3)
                                                            .putInt(4)
                                                            .array());
                                } catch (IOException e) {
                                    throw new java.io.UncheckedIOException(e);
                                }
                            });
            ChannelClosedException e =
                    assertThrows(ChannelClosedException.class, () -> sender.connect(1));
            assertTrue(
                    e.getMessage().contains("speaks ring protocol version 4, rank 0 version 3"),
                    e.getMessage());
            peer.get(5, TimeUnit.SECONDS);
        }
    }

    /** The sender's header buffer is not consumed; a header is carried byte for byte. */
    @Test
    void headersAreOpaqueAndTheCallersBufferIsUntouched() throws Exception {
        List<PeerAddress> peers = loopbackPeers(2);
        try (TcpTransport sender = new TcpTransport(new LocalIdentity(0, peers), quiet());
                TcpTransport receiver = new TcpTransport(new LocalIdentity(1, peers), quiet())) {
            OutboundChannel out = sender.connect(1);
            InboundChannel in = receiver.accept(0);
            ByteBuffer h = header();
            out.send(Frame.DATA, h, new byte[0]);
            out.send(42, h, new byte[] {1});
            assertEquals(0, h.position());
            assertData(in.next());
            in.skipPayload();
            Frame second = in.next();
            assertEquals(42, second.type());
            assertEquals(1, second.payloadBytes());
            assertArrayEquals(new byte[] {1}, in.readPayloadBytes());
            assertThrows(
                    IllegalArgumentException.class,
                    () -> out.send(Frame.CONTROL, header(), new byte[0]));
        }
    }
}
