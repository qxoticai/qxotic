package com.qxotic.jota.distributed.cluster;

import java.util.Objects;

/** Where a rank listens. For in-process transports the host is a logical name. */
public record PeerAddress(int rank, String host, int port) {

    public PeerAddress {
        if (rank < 0) {
            throw new IllegalArgumentException("rank must be >= 0, got " + rank);
        }
        Objects.requireNonNull(host, "host");
        if (port < 0 || port > 65535) {
            throw new IllegalArgumentException("port outside [0, 65535]: " + port);
        }
    }

    /** Parses {@code host:port}. */
    public static PeerAddress parse(int rank, String text) {
        String value = text.strip();
        int colon = value.lastIndexOf(':');
        if (colon <= 0 || colon == value.length() - 1) {
            throw new IllegalArgumentException("expected host:port, got '" + text + "'");
        }
        return new PeerAddress(
                rank, value.substring(0, colon), Integer.parseInt(value.substring(colon + 1)));
    }

    @Override
    public String toString() {
        return rank + "@" + host + ":" + port;
    }
}
