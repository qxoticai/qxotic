package com.qxotic.jota.distributed.program;

/** Where a segment may run. */
public enum SegmentRole {
    /** Turns the request into the first activation (embedding); pinned to the driver, rank 0. */
    INPUT,
    /** A layer; the planner assigns contiguous runs of these to worker ranks. */
    LAYER,
    /** Turns the last activation into the result (final norm, head); pinned to the driver. */
    OUTPUT
}
