package com.qxotic.jota.distributed.session;

/** A rank built a different model program than the driver, or received a corrupted plan. */
public class PlanMismatchException extends DistributedException {

    public PlanMismatchException(String message) {
        super(message);
    }
}
