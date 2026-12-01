package com.qxotic.jota.distributed.transport;

import com.qxotic.jota.distributed.cluster.LocalIdentity;

/**
 * Point-to-point channels between ranks. The ring runtime opens one outbound channel to the next
 * rank and one inbound channel from the previous rank.
 */
public interface Transport extends AutoCloseable {

    LocalIdentity identity();

    /** Connects to {@code rank}, retrying until it listens or the connect timeout expires. */
    OutboundChannel connect(int rank);

    /** Waits for {@code rank} to connect. */
    InboundChannel accept(int rank);

    @Override
    void close();
}
