package com.qxotic.jota.distributed.codec;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import com.qxotic.jota.distributed.cluster.ClusterSpec;
import com.qxotic.jota.distributed.cluster.DeviceSpec;
import com.qxotic.jota.distributed.cluster.NodeSpec;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import com.qxotic.jota.distributed.plan.DistributedProgram;
import com.qxotic.jota.distributed.plan.PlanOptions;
import com.qxotic.jota.distributed.planner.LinearPartitionPlanner;
import com.qxotic.jota.distributed.toy.RingHarness;
import com.qxotic.jota.distributed.toy.ToyModel;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class BinaryProgramCodecTest {

    private final BinaryProgramCodec codec = new BinaryProgramCodec();

    private DistributedProgram program() {
        var peers = RingHarness.logicalPeers(3);
        ClusterSpec cluster =
                new ClusterSpec(
                        List.of(
                                RingHarness.node(0, peers.get(0), RingHarness.GIB),
                                RingHarness.node(1, peers.get(1), RingHarness.GIB),
                                RingHarness.node(2, peers.get(2), RingHarness.GIB)),
                        List.of());
        return new LinearPartitionPlanner()
                .plan(new ToyModel(4, 32).program(), cluster, PlanOptions.defaults(128, 8))
                .orElseThrow();
    }

    @Test
    void roundTripKeepsEverything() {
        DistributedProgram p = program();
        byte[] bytes = codec.encode(p);
        DistributedProgram back = codec.decode(bytes);
        assertEquals(p, back);
        assertArrayEquals(bytes, codec.encode(back));
        assertEquals(p.hash(), codec.hash(back));
    }

    @Test
    void hashIgnoresTheHashFieldButNotTheContent() {
        DistributedProgram p = program();
        assertEquals(codec.hash(p), codec.hash(p.withHash("anything")));
        DistributedProgram changed =
                new DistributedProgram(
                        p.model(),
                        p.options().withMaxSequences(2),
                        p.stages(),
                        p.channels(),
                        p.hash());
        assertNotEquals(codec.hash(p), codec.hash(changed));
    }

    @Test
    void truncatedOrForeignBytesAreRejected() {
        byte[] bytes = codec.encode(program());
        assertThrows(
                IllegalArgumentException.class,
                () -> codec.decode(Arrays.copyOf(bytes, bytes.length - 3)));
        assertThrows(IllegalArgumentException.class, () -> codec.decode(new byte[] {1, 2, 3, 4}));
    }

    @Test
    void nodesAndFailuresRoundTrip() {
        List<NodeSpec> nodes =
                List.of(
                        new NodeSpec(
                                0,
                                new PeerAddress(0, "pod-0.svc", 7070),
                                List.of(new DeviceSpec("panama:0", 1L << 34, 1L << 30, 1e11, 5e10)),
                                Map.of("jota", "0.4.0", "model", "abc")));
        assertEquals(nodes, ClusterCodec.decodeNodes(ClusterCodec.encodeNodes(nodes)));
        ClusterCodec.Failure f =
                ClusterCodec.decodeFailure(ClusterCodec.encodeFailure(3, "boom ✗"));
        assertEquals(new ClusterCodec.Failure(3, "boom ✗"), f);
    }
}
