package com.qxotic.jota.distributed.topology;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import java.util.List;
import java.util.Map;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;

class TopologyProvidersTest {

    @Test
    void kubernetesRankAndPeersComeFromTheStatefulSet() {
        Map<String, String> env =
                Map.of(
                        "HOSTNAME", "jinfer-pp-2",
                        "JOTA_DIST_SERVICE", "jinfer-pp-peers",
                        "JOTA_DIST_WORLD_SIZE", "4",
                        "POD_NAMESPACE", "llm");
        LocalIdentity id = new KubernetesTopologyProvider(env::get).resolve().orElseThrow();
        assertEquals(2, id.rank());
        assertEquals(4, id.worldSize());
        assertEquals(3, id.nextRank());
        assertEquals(1, id.previousRank());
        assertEquals(
                new PeerAddress(0, "jinfer-pp-0.jinfer-pp-peers.llm.svc.cluster.local", 7070),
                id.peers().getFirst());
    }

    @Test
    void kubernetesDoesNotApplyWithoutItsService() {
        assertTrue(
                new KubernetesTopologyProvider(Map.of("HOSTNAME", "x-1")::get).resolve().isEmpty());
    }

    @Test
    void kubernetesRejectsAnOrdinalOutsideTheWorld() {
        Map<String, String> env =
                Map.of(
                        "HOSTNAME", "pp-5",
                        "JOTA_DIST_SERVICE", "pp",
                        "JOTA_DIST_WORLD_SIZE", "3",
                        "POD_NAMESPACE", "default");
        assertThrows(
                IllegalStateException.class,
                () -> new KubernetesTopologyProvider(env::get).resolve());
    }

    @Test
    void staticAndEnvParsePeerLists() {
        Map<String, String> props =
                Map.of(
                        StaticTopologyProvider.RANK, "1",
                        StaticTopologyProvider.PEERS, "10.0.0.1:7000, 10.0.0.2:7001");
        LocalIdentity id = new StaticTopologyProvider(props::get).resolve().orElseThrow();
        assertEquals(1, id.rank());
        assertEquals(new PeerAddress(1, "10.0.0.2", 7001), id.self());
        assertEquals(0, id.nextRank());

        Map<String, String> env = Map.of("JOTA_DIST_RANK", "0", "JOTA_DIST_PEERS", "a:1,b:2,c:3");
        assertEquals(3, new EnvTopologyProvider(env::get).resolve().orElseThrow().worldSize());
    }

    @Test
    void firstApplicableProviderWins() {
        var none = new EnvTopologyProvider(k -> null);
        var props =
                new StaticTopologyProvider(
                        Map.of(
                                        StaticTopologyProvider.RANK, "0",
                                        StaticTopologyProvider.PEERS, "h:1,h:2")
                                ::get);
        assertEquals(2, Topologies.resolve(List.of(none, props)).worldSize());
        assertThrows(IllegalStateException.class, () -> Topologies.resolve(List.of(none)));
    }

    @Test
    void cgroupLimits() {
        assertEquals(OptionalLong.empty(), NodeResources.parseLimit("max\n"));
        assertEquals(OptionalLong.of(8L << 30), NodeResources.parseLimit("8589934592\n"));
        assertEquals(OptionalLong.empty(), NodeResources.parseLimit("9223372036854771712"));
        assertTrue(NodeResources.memoryLimitBytes() > 0);
    }
}
