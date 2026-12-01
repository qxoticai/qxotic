package com.qxotic.jota.distributed.tcp;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.transport.Transport;
import com.qxotic.jota.distributed.transport.TransportOptions;
import com.qxotic.jota.distributed.transport.TransportProvider;

/** Scheme {@code tcp}. */
public final class TcpTransportProvider implements TransportProvider {

    @Override
    public String scheme() {
        return "tcp";
    }

    @Override
    public Transport open(LocalIdentity identity, TransportOptions options) {
        return new TcpTransport(identity, options);
    }
}
