package com.qxotic.jota.distributed.plan;

/** How a channel moves bytes. */
public enum ChannelKind {
    /** Both ends in one process: a memory copy. */
    LOCAL,
    /** Different processes or hosts. */
    NETWORK
}
