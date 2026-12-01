package com.qxotic.jota.distributed.transport;

import com.qxotic.jota.distributed.cluster.LocalIdentity;

/** A kind of transport ({@code "inprocess"}, {@code "tcp"}), found with ServiceLoader. */
public interface TransportProvider {

    String scheme();

    Transport open(LocalIdentity identity, TransportOptions options);
}
