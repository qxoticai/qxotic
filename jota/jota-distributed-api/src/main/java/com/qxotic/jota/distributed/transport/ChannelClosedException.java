package com.qxotic.jota.distributed.transport;

/** The peer closed the channel, or the connection broke. */
public class ChannelClosedException extends RuntimeException {

    public ChannelClosedException(String message) {
        super(message);
    }

    public ChannelClosedException(String message, Throwable cause) {
        super(message, cause);
    }
}
