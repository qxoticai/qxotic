package com.qxotic.jota.distributed.session;

/** Root of the failures of a distributed pipeline. */
public class DistributedException extends RuntimeException {

    public DistributedException(String message) {
        super(message);
    }

    public DistributedException(String message, Throwable cause) {
        super(message, cause);
    }
}
