package com.qxotic.jota.distributed.session;

/**
 * A rank failed while serving: the pipeline is broken and every open sequence is lost. Restart
 * means a new rendezvous and a new plan.
 */
public class StageFailedException extends DistributedException {

    private final int rank;

    public StageFailedException(int rank, String report) {
        super("rank " + rank + " failed: " + report);
        this.rank = rank;
    }

    public StageFailedException(int rank, String report, Throwable cause) {
        super("rank " + rank + " failed: " + report, cause);
        this.rank = rank;
    }

    private StageFailedException(String message, Throwable cause, int rank) {
        super(message, cause);
        this.rank = rank;
    }

    /** A failure of {@code rank} with a message of its own (no "rank N failed:" prefix). */
    public static StageFailedException withMessage(int rank, String message, Throwable cause) {
        return new StageFailedException(message, cause, rank);
    }

    public int rank() {
        return rank;
    }
}
