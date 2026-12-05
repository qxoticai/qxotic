package com.qxotic.jota.distributed.codec;

import com.qxotic.jota.distributed.cluster.DeviceSpec;
import com.qxotic.jota.distributed.cluster.NodeSpec;
import com.qxotic.jota.distributed.cluster.PeerAddress;
import java.util.ArrayList;
import java.util.List;

/** Binary form of the node list carried by the start-up HELLO message. */
public final class ClusterCodec {

    private ClusterCodec() {}

    public static byte[] encodeNodes(List<NodeSpec> nodes) {
        Encoder e = new Encoder().i32(nodes.size());
        for (NodeSpec n : nodes) {
            e.i32(n.rank()).i32(n.address().rank()).str(n.address().host()).i32(n.address().port());
            e.i32(n.devices().size());
            for (DeviceSpec d : n.devices()) {
                e.str(d.device())
                        .i64(d.memoryBytes())
                        .i64(d.reservedBytes())
                        .f64(d.flopsPerSecond())
                        .f64(d.memoryBandwidth());
            }
            e.stringMap(n.labels());
        }
        return e.toByteArray();
    }

    public static List<NodeSpec> decodeNodes(byte[] bytes) {
        Decoder d = new Decoder(bytes);
        int n = d.length();
        List<NodeSpec> nodes = new ArrayList<>(n);
        for (int i = 0; i < n; i++) {
            int rank = d.i32();
            PeerAddress address = new PeerAddress(d.i32(), d.str(), d.i32());
            int deviceCount = d.length();
            List<DeviceSpec> devices = new ArrayList<>(deviceCount);
            for (int k = 0; k < deviceCount; k++) {
                devices.add(new DeviceSpec(d.str(), d.i64(), d.i64(), d.f64(), d.f64()));
            }
            nodes.add(new NodeSpec(rank, address, devices, d.stringMap()));
        }
        d.requireEnd();
        return nodes;
    }

    /** Payload of an ABORT message: the failing rank and its report. */
    public static byte[] encodeFailure(int rank, String report) {
        return new Encoder().i32(rank).str(truncate(report)).toByteArray();
    }

    public record Failure(int rank, String report) {}

    public static Failure decodeFailure(byte[] bytes) {
        Decoder d = new Decoder(bytes);
        return new Failure(d.i32(), d.str());
    }

    private static String truncate(String s) {
        // writeUTF is limited to 65535 encoded bytes
        return s.length() > 16_000 ? s.substring(0, 16_000) + "…" : s;
    }
}
