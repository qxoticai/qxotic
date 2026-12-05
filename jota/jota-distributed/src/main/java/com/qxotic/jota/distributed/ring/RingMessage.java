package com.qxotic.jota.distributed.ring;

/** What a ring message carries. Control messages travel the ring like data, in order. */
public enum RingMessage {
    /** An activation for one micro-batch of one sequence. */
    DATA,
    /** Start-up: each worker appends its node description, then forwards. */
    HELLO,
    /** Start-up: the encoded program; each worker loads its stage, then forwards. */
    PLAN,
    /** Allocate the state of a sequence on every stage. */
    OPEN,
    /** Free the state of a sequence on every stage. */
    CLOSE,
    /** A stage failed; the payload is the failure report. Forwarded to the driver. */
    ABORT,
    /** Stop serving; forwarded, then every rank closes its channels. */
    SHUTDOWN;

    private static final RingMessage[] VALUES = values();

    static RingMessage fromOrdinal(int ordinal) {
        if (ordinal < 0 || ordinal >= VALUES.length) {
            throw new IllegalArgumentException("unknown ring message " + ordinal);
        }
        return VALUES[ordinal];
    }
}
