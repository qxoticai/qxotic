package com.qxotic.jota.distributed.inprocess;

import com.qxotic.jota.distributed.cluster.LocalIdentity;
import com.qxotic.jota.distributed.transport.Transport;
import com.qxotic.jota.distributed.transport.TransportOptions;
import com.qxotic.jota.distributed.transport.TransportProvider;

/** Scheme {@code inprocess}: every rank in this JVM, over {@link InProcessNetwork#shared()}. */
public final class InProcessTransportProvider implements TransportProvider {

    @Override
    public String scheme() {
        return "inprocess";
    }

    @Override
    public Transport open(LocalIdentity identity, TransportOptions options) {
        return InProcessNetwork.shared().open(identity, options);
    }
}
